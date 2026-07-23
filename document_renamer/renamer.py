from __future__ import annotations

import json
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import shutil

from .dictionary_loader import load_dictionary
from .matcher import find_best_title
from .models import PageAnalysis, RenameResult
from .ocr import extract_lines_cached

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}


def safe_filename(text: str) -> str:
    text = re.sub(r'[\\/*?:"<>|]', "", text)
    text = re.sub(r"\s+", "_", text.strip())
    text = re.sub(r"_+", "_", text)
    return text[:120].strip("_") or "untitled"


def page_sort_key(path: Path):
    stem = path.stem
    digits = re.findall(r"\d+", stem)
    return (int(digits[0]) if digits else 10**9, stem.lower())


def page_label(path: Path) -> str:
    stem = path.stem
    match = re.match(r"^\d+(?:-\d+)*", stem)
    return match.group(0) if match else stem


def build_target_path(source_path: Path, title: str) -> Path:
    safe_title = safe_filename(title)
    target_name = f"{page_label(source_path)}_{safe_title}{source_path.suffix.lower()}"
    target_path = source_path.with_name(target_name)

    counter = 2
    while target_path.exists() and target_path != source_path:
        target_name = f"{page_label(source_path)}_{safe_title}_{counter}{source_path.suffix.lower()}"
        target_path = source_path.with_name(target_name)
        counter += 1

    return target_path


def build_output_target_path(source_path: Path, title: str, output_dir: Path) -> Path:
    safe_title = safe_filename(title)
    target_name = f"{page_label(source_path)}_{safe_title}{source_path.suffix.lower()}"
    return output_dir / target_name


def list_image_paths(folder: Path) -> list[Path]:
    return sorted(
        [path for path in folder.iterdir() if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS],
        key=page_sort_key,
    )


def analyze_image(
    image_path: Path,
    *,
    entries,
    lang: str,
    psm: int,
    fast_ocr: bool,
    threshold: float,
    top_ratio: float,
    max_lines: int,
    unknown_title: str,
) -> PageAnalysis:
    try:
        # Kept in the public API for compatibility; preprocessing variants stay disabled here.
        del fast_ocr
        lines = extract_lines_cached(
            image_path,
            lang=lang,
            psm=psm,
            fast_mode=True,
            auto_rotate=True,
        )
        match = find_best_title(
            lines,
            entries,
            threshold=threshold,
            top_ratio=top_ratio,
            max_lines=max_lines,
            unknown_title=unknown_title,
        )

        return PageAnalysis(
            source_path=image_path,
            page_label=page_label(image_path),
            title=match.title,
            score=match.score,
            candidate=match.candidate,
            matched_form=match.matched_form,
            lines=lines,
            error=None,
        )
    except Exception as error:  # noqa: BLE001
        return PageAnalysis(
            source_path=image_path,
            page_label=page_label(image_path),
            title=unknown_title,
            score=0.0,
            candidate="",
            matched_form="",
            lines=[],
            error=str(error),
        )


def analyze_folder(
    folder: Path,
    *,
    dictionary_path: Path,
    use_variants: bool,
    lang: str,
    psm: int,
    fast_ocr: bool,
    threshold: float,
    top_ratio: float,
    max_lines: int,
    unknown_title: str,
    show_progress: bool = False,
    workers: int = 1,
) -> list[PageAnalysis]:
    entries = load_dictionary(dictionary_path, use_variants=use_variants)
    image_paths = list_image_paths(folder)
    total = len(image_paths)

    def analyze_path(image_path: Path) -> PageAnalysis:
        return analyze_image(
            image_path,
            entries=entries,
            lang=lang,
            psm=psm,
            fast_ocr=fast_ocr,
            threshold=threshold,
            top_ratio=top_ratio,
            max_lines=max_lines,
            unknown_title=unknown_title,
        )

    worker_count = max(1, int(workers))
    if worker_count == 1 or total <= 1:
        analyses: list[PageAnalysis] = []
        for index, image_path in enumerate(image_paths, start=1):
            if show_progress:
                print(f"[{index}/{total}] analyzing {image_path.name}")
            analyses.append(analyze_path(image_path))
        return analyses

    ordered_results: list[PageAnalysis | None] = [None] * total
    with ThreadPoolExecutor(
        max_workers=min(worker_count, total),
        thread_name_prefix="document-ocr",
    ) as executor:
        futures = {executor.submit(analyze_path, path): index for index, path in enumerate(image_paths)}
        completed = 0
        for future in as_completed(futures):
            index = futures[future]
            ordered_results[index] = future.result()
            completed += 1
            if show_progress:
                print(f"[{completed}/{total}] analyzed {image_paths[index].name}")

    return [result for result in ordered_results if result is not None]


def process_folder(
    folder: Path,
    *,
    dictionary_path: Path,
    use_variants: bool,
    lang: str,
    psm: int,
    fast_ocr: bool,
    threshold: float,
    top_ratio: float,
    max_lines: int,
    dry_run: bool,
    unknown_title: str,
    rename_unknown: bool,
    output_dir: Path | None = None,
    workers: int = 1,
) -> list[RenameResult]:
    analyses = analyze_folder(
        folder,
        dictionary_path=dictionary_path,
        use_variants=use_variants,
        lang=lang,
        psm=psm,
        fast_ocr=fast_ocr,
        threshold=threshold,
        top_ratio=top_ratio,
        max_lines=max_lines,
        unknown_title=unknown_title,
        workers=workers,
    )
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)

    results: list[RenameResult] = []
    for analysis in analyses:
        if analysis.error:
            results.append(
                RenameResult(
                    source_path=analysis.source_path,
                    target_path=None,
                    title=unknown_title,
                    score=0.0,
                    candidate="",
                    status="error",
                    message=analysis.error,
                )
            )
            continue

        if analysis.title == unknown_title and not rename_unknown:
            results.append(
                RenameResult(
                    source_path=analysis.source_path,
                    target_path=None,
                    title=analysis.title,
                    score=analysis.score,
                    candidate=analysis.candidate,
                    status="skipped",
                    message="Title was not confidently identified.",
                )
            )
            continue

        if output_dir is not None:
            target_path = build_output_target_path(analysis.source_path, analysis.title, output_dir)
        else:
            target_path = build_target_path(analysis.source_path, analysis.title)

        if not dry_run and target_path != analysis.source_path:
            if output_dir is not None:
                shutil.copy2(analysis.source_path, target_path)
                status = "copied"
                message = f"File copied to {output_dir.name}."
            else:
                analysis.source_path.rename(target_path)
                status = "renamed"
                message = "File renamed."
        else:
            status = "preview"
            message = "Dry run, file not renamed."

        results.append(
            RenameResult(
                source_path=analysis.source_path,
                target_path=target_path,
                title=analysis.title,
                score=analysis.score,
                candidate=analysis.candidate,
                status=status,
                message=message,
            )
        )

    return results


def write_report(results: list[RenameResult], report_path: Path) -> None:
    report_path.parent.mkdir(parents=True, exist_ok=True)
    payload = [
        {
            "source_path": str(result.source_path),
            "target_path": str(result.target_path) if result.target_path else None,
            "title": result.title,
            "score": round(result.score, 2),
            "candidate": result.candidate,
            "status": result.status,
            "message": result.message,
        }
        for result in results
    ]
    report_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
