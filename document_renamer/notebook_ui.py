from __future__ import annotations

import base64
import csv
import html
import json
import mimetypes
import re
import shutil
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import ipywidgets as W
from IPython.display import HTML as DisplayHTML
from IPython.display import Image, Markdown, clear_output, display

from .dictionary_loader import load_dictionary
from .models import PageAnalysis, RenameResult
from .renamer import analyze_folder, analyze_image, build_output_target_path, list_image_paths, page_label, safe_filename


SEQUENCE_SUFFIX_RE = re.compile(r"^(?P<base>.*?)(?:\s+\((?P<index>\d+)\))?$")
PENDING_ANALYSIS_ERROR = "__PENDING_ANALYSIS__"
PENDING_ANALYSIS_TITLE = "ОБРАБАТЫВАЕТСЯ..."
DEFAULT_OUTPUT_DIR_NAME = "output"


def save_notebook_session(
    analyses: list[PageAnalysis],
    output_path: Path,
    *,
    dictionary_path: Path,
    use_variants: bool,
    lang: str,
    fast_ocr: bool,
    threshold: float,
    top_ratio: float,
    max_lines: int,
    unknown_title: str,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "settings": {
            "dictionary_path": str(dictionary_path),
            "use_variants": use_variants,
            "lang": lang,
            "fast_ocr": fast_ocr,
            "threshold": threshold,
            "top_ratio": top_ratio,
            "max_lines": max_lines,
            "unknown_title": unknown_title,
        },
        "pages": [
            {
                "source_path": str(analysis.source_path),
                "page_label": analysis.page_label,
                "title": analysis.title,
                "score": round(analysis.score, 2),
                "candidate": analysis.candidate,
                "matched_form": analysis.matched_form,
                "error": analysis.error,
                "lines": [
                    {
                        "text": line.text,
                        "confidence": round(line.confidence, 2),
                        "left": line.left,
                        "top": line.top,
                        "width": line.width,
                        "height": line.height,
                        "y_ratio": round(line.y_ratio, 5),
                    }
                    for line in analysis.lines
                ],
            }
            for analysis in analyses
        ],
    }
    output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def print_title_summary(analyses: list[PageAnalysis]) -> None:
    counter = Counter(analysis.title for analysis in analyses)
    print("Title summary:")
    for title, count in counter.most_common():
        print(f"{count:>3}  {title}")


def _split_sequence_title(title: str) -> tuple[str, int | None]:
    normalized = title.strip()
    match = SEQUENCE_SUFFIX_RE.match(normalized)
    if not match:
        return normalized, None

    base_title = (match.group("base") or "").strip()
    sequence_index = match.group("index")
    return base_title or normalized, int(sequence_index) if sequence_index else None


def _format_sequence_title(base_title: str, sequence_index: int) -> str:
    return f"{base_title.strip()} ({sequence_index})"


def _preview_filename(analysis: PageAnalysis, title: str) -> str:
    safe_title = safe_filename(title)
    return f"{analysis.page_label}_{safe_title}{analysis.source_path.suffix.lower()}"


def _title_exists(title_options: list[str], title: str) -> bool:
    normalized = title.strip().casefold()
    return bool(normalized) and any(option.strip().casefold() == normalized for option in title_options)


def _append_title_to_dictionary(dictionary_path: Path | None, title: str) -> bool:
    if dictionary_path is None:
        return False

    title = title.strip()
    if not title:
        return False

    dictionary_path.parent.mkdir(parents=True, exist_ok=True)
    if not dictionary_path.exists():
        dictionary_path.write_text("canonical\n", encoding="utf-8")

    with dictionary_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        fieldnames = reader.fieldnames or ["canonical"]
        if "canonical" not in fieldnames:
            fieldnames = ["canonical", *fieldnames]
        for row in reader:
            if (row.get("canonical") or "").strip().casefold() == title.casefold():
                return False

    with dictionary_path.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        row = {field: "" for field in fieldnames}
        row["canonical"] = title
        writer.writerow(row)
    return True


def _remove_existing_output_for_page(output_dir: Path, analysis: PageAnalysis, target_path: Path) -> None:
    label = analysis.page_label
    for existing_path in output_dir.glob(f"{label}_*"):
        if existing_path == target_path or not existing_path.is_file():
            continue
        existing_path.unlink()


def _image_data_uri(path: Path) -> str:
    mime_type = mimetypes.guess_type(path.name)[0] or "image/png"
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime_type};base64,{encoded}"


def _make_pending_analysis(source_path: Path) -> PageAnalysis:
    return PageAnalysis(
        source_path=source_path,
        page_label=page_label(source_path),
        title=PENDING_ANALYSIS_TITLE,
        score=0.0,
        candidate="",
        matched_form="",
        lines=[],
        error=PENDING_ANALYSIS_ERROR,
    )


def _is_pending_analysis(analysis: PageAnalysis) -> bool:
    return analysis.error == PENDING_ANALYSIS_ERROR


def _verification_decision_key(analysis: PageAnalysis) -> str:
    return str(analysis.source_path)


def load_verification_ui_state(
    session_path: Path,
    analyses: list[PageAnalysis],
) -> dict[str, object]:
    default_state: dict[str, object] = {
        "index": 0,
        "decisions": {},
    }
    if not session_path.exists():
        return default_state

    try:
        payload = json.loads(session_path.read_text(encoding="utf-8"))
    except Exception:
        return default_state

    decisions = payload.get("decisions", {})
    if not isinstance(decisions, dict):
        decisions = {}

    known_paths = {_verification_decision_key(analysis) for analysis in analyses}
    sanitized = {
        path: value
        for path, value in decisions.items()
        if path in known_paths and isinstance(value, dict)
    }

    index = payload.get("index", 0)
    if not isinstance(index, int):
        index = 0
    if analyses:
        index = min(max(index, 0), len(analyses) - 1)
    else:
        index = 0

    return {
        "index": index,
        "decisions": sanitized,
    }


def save_verification_ui_state(
    session_path: Path,
    state: dict[str, object],
    analyses: list[PageAnalysis],
) -> None:
    session_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "saved_at": datetime.now(timezone.utc).isoformat(),
        "index": state["index"],
        "decisions": state["decisions"],
        "pages": [str(analysis.source_path) for analysis in analyses],
    }
    session_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def launch_verification_ui(
    analyses: list[PageAnalysis],
    *,
    session_path: Path,
    title_options: list[str] | None = None,
    dictionary_path: Path | None = None,
    output_dir: Path | None = None,
    analysis_loader: Callable[[int], PageAnalysis] | None = None,
    on_analysis_updated: Callable[[list[PageAnalysis]], None] | None = None,
):
    if not analyses:
        raise RuntimeError("No analyses available. Run analyze_folder(...) first.")

    state = load_verification_ui_state(session_path, analyses)
    title_options = title_options or []
    output_dir = output_dir or session_path.parent.parent / DEFAULT_OUTPUT_DIR_NAME
    flash = {"message": "Интерфейс готов."}

    progress_html = W.HTML()
    meta_out = W.Output()
    image_title_html = W.HTML()
    image_out = W.Output(layout=W.Layout(width="100%"))
    neighbor_out = W.Output(layout=W.Layout(width="100%"))
    preview_html = W.HTML(layout=W.Layout(width="100%"))
    candidate_html = W.HTML(layout=W.Layout(width="100%"))
    ocr_html = W.HTML(layout=W.Layout(max_height="320px", overflow="auto"))

    title_box = W.Textarea(
        description="Заголовок:",
        layout=W.Layout(width="100%", min_height="88px", height="88px", overflow="hidden"),
        style={"description_width": "initial"},
    )
    note_box = W.Textarea(
        description="Заметка:",
        layout=W.Layout(width="100%", height="90px"),
        style={"description_width": "initial"},
    )

    btn_prev = W.Button(description="Назад")
    btn_next = W.Button(description="Вперед")
    btn_approve = W.Button(description="Подтвердить", button_style="success")
    btn_skip = W.Button(description="Пропустить", button_style="warning")
    btn_like_prev = W.Button(description="На основе предыдущего", button_style="info")
    btn_save = W.Button(description="Сохранить")

    def ensure_analysis(index: int) -> PageAnalysis:
        analysis = analyses[index]
        if not _is_pending_analysis(analysis) or analysis_loader is None:
            return analysis

        loaded = analysis_loader(index)
        analyses[index] = loaded
        if on_analysis_updated is not None:
            on_analysis_updated(analyses)
        return loaded

    def current_analysis() -> PageAnalysis:
        return ensure_analysis(state["index"])

    def decision_for(analysis: PageAnalysis) -> dict[str, object]:
        return state["decisions"].get(_verification_decision_key(analysis), {})

    def selected_title_for(analysis: PageAnalysis) -> str:
        decision = decision_for(analysis)
        return str(decision.get("title") or analysis.title).strip() or analysis.title

    def title_for_input(analysis: PageAnalysis) -> str:
        return title_box.value.strip() or selected_title_for(analysis)

    def remember_new_title(title: str) -> None:
        title = title.strip()
        if not title or _title_exists(title_options, title):
            return
        title_options.append(title)
        title_options.sort(key=str.casefold)
        if _append_title_to_dictionary(dictionary_path, title):
            flash["message"] = f"Новый заголовок добавлен в словарь: {title}"

    def resize_title_box(*_) -> None:
        value = title_box.value or ""
        visual_lines = 0
        for line in value.splitlines() or [""]:
            visual_lines += max(1, (len(line) // 55) + 1)
        height = min(max(88, visual_lines * 26 + 42), 260)
        title_box.layout.height = f"{height}px"

    def set_decision(
        analysis: PageAnalysis,
        *,
        title: str,
        status: str | None = None,
        note: str | None = None,
    ) -> None:
        current = decision_for(analysis)
        final_title = title.strip() or selected_title_for(analysis)
        remember_new_title(final_title)
        state["decisions"][_verification_decision_key(analysis)] = {
            "title": final_title,
            "status": status or str(current.get("status") or "edited"),
            "note": note if note is not None else str(current.get("note") or ""),
            "score": round(analysis.score, 2),
            "candidate": analysis.candidate,
        }

    def save_state(message: str) -> None:
        save_verification_ui_state(session_path, state, analyses)
        flash["message"] = message

    def decision_stats() -> tuple[int, int, int]:
        approved = 0
        skipped = 0
        for value in state["decisions"].values():
            status = value.get("status")
            if status == "approved":
                approved += 1
            elif status == "skipped":
                skipped += 1
        pending = max(len(analyses) - approved - skipped, 0)
        return approved, skipped, pending

    def render() -> None:
        analysis = current_analysis()
        decision = decision_for(analysis)
        title_box.value = str(decision.get("title") or analysis.title)
        resize_title_box()
        note_box.value = str(decision.get("note") or "")

        approved, skipped, pending = decision_stats()
        current_status = str(decision.get("status") or "pending")
        progress_html.value = (
            f"<div style='padding:8px 0'><b>Страница {state['index'] + 1} / {len(analyses)}</b>"
            f" | approved: <b>{approved}</b>"
            f" | skipped: <b>{skipped}</b>"
            f" | pending: <b>{pending}</b>"
            f" | current: <b>{current_status}</b></div>"
        )
        image_title_html.value = (
            "<div style='padding:10px 12px;border:1px solid #d0d7de;border-radius:8px;"
            "margin-bottom:10px;font-weight:600;white-space:normal;overflow-wrap:anywhere;'>"
            f"{html.escape(analysis.source_path.name)}"
            "</div>"
        )
        update_preview()

        with meta_out:
            clear_output(wait=True)
            markdown_text = f"""### {html.escape(analysis.source_path.name)}
<div style='padding:10px;border:1px solid #d0d7de;border-radius:8px;white-space:normal;overflow-wrap:anywhere;'>
Заголовок:<br><b>{html.escape(analysis.title)}</b>
</div>

- Баллы соответствия: `{analysis.score:.2f}`
- Лучшее соответствие: `{html.escape(analysis.candidate or '-')}`
- Шаблон: `{html.escape(analysis.matched_form or '-')}`
- Ошибки: `{html.escape(analysis.error or 'нет')}`
"""
            display(Markdown(markdown_text))


        render_image()
        render_neighbors()

        candidate_html.value = (
            "<div style='padding:10px;border:1px solid #d0d7de;border-radius:8px;"
            "white-space:normal;overflow-wrap:anywhere;'>"
            f"<b>Победивший OCR-кандидат:</b><br>{html.escape(analysis.candidate or '-')}"
            "</div>"
        )
        lines_markup = "<br>".join(
            f"y={line.y_ratio:.3f} conf={line.confidence:5.1f} text={html.escape(line.text)}"
            for line in analysis.lines[:40]
        )
        ocr_html.value = (
            "<div style='font-family:monospace;font-size:12px;line-height:1.45;"
            "padding:10px;border:1px solid #d0d7de;border-radius:8px;"
            "white-space:normal;overflow-wrap:anywhere;'>"
            f"{lines_markup or 'OCR lines are empty'}"
            "</div>"
        )

    def update_preview(*_) -> None:
        if not analyses:
            return
        analysis = analyses[state["index"]]
        current_title = title_for_input(analysis)
        preview_name = _preview_filename(analysis, current_title)
        preview_html.value = (
            "<div style='padding:10px 12px;border:1px solid #d0d7de;border-radius:8px;"
            "margin:10px 0;white-space:normal;overflow-wrap:anywhere;word-break:break-word;'>"
            "<b>Итоговое имя файла:</b><br>"
            f"{html.escape(preview_name)}"
            "</div>"
        )

    def render_image(*_) -> None:
        analysis = analyses[state["index"]]
        image_src = _image_data_uri(analysis.source_path)
        escaped_name = html.escape(analysis.source_path.name)
        with image_out:
            clear_output(wait=True)
            display(
                DisplayHTML(
                    f"""
<style>
.document-renamer-zoom-wrap {{
  width: 100%;
  max-height: 82vh;
  overflow: auto;
  border: 1px solid #d0d7de;
  border-radius: 8px;
  background: #f6f8fa;
}}
.document-renamer-zoom-wrap img {{
  display: block;
  width: 100%;
  height: auto;
  cursor: zoom-in;
  transition: width .12s ease;
}}
.document-renamer-zoom-wrap img.document-renamer-zoomed {{
  width: auto;
  max-width: none;
  min-width: 180%;
  cursor: zoom-out;
}}
</style>
<div class="document-renamer-zoom-wrap" title="Кликни по изображению, чтобы приблизить или вернуть обычный размер">
  <img src="{image_src}" alt="{escaped_name}" onclick="this.classList.toggle('document-renamer-zoomed')">
</div>
"""
                )
            )

    def render_neighbors() -> None:
        with neighbor_out:
            clear_output(wait=True)
            widgets = []
            for label, index in (
                ("Предыдущая", state["index"] - 1),
                ("Текущая", state["index"]),
                ("Следующая", state["index"] + 1),
            ):
                if index < 0 or index >= len(analyses):
                    content = W.HTML(
                        f"<div style='padding:8px;color:#6a737d;'>{label}<br>-</div>",
                        layout=W.Layout(width="180px"),
                    )
                    widgets.append(content)
                    continue
                path = analyses[index].source_path
                box_out = W.Output(layout=W.Layout(width="190px"))
                with box_out:
                    display(Markdown(f"**{label}**  \n`{path.name}`"))
                    display(Image(filename=str(path), width=170))
                widgets.append(box_out)
            display(W.HBox(widgets, layout=W.Layout(width="100%", gap="8px", align_items="flex-start")))

    def save_current_copy(analysis: PageAnalysis, title: str) -> Path | None:
        if analysis.error:
            flash["message"] = f"Не сохранено: {analysis.error}"
            return None
        output_dir.mkdir(parents=True, exist_ok=True)
        target_path = build_output_target_path(analysis.source_path, title, output_dir)
        _remove_existing_output_for_page(output_dir, analysis, target_path)
        shutil.copy2(analysis.source_path, target_path)
        flash["message"] = f"Файл сохранен: {target_path.name}"
        return target_path

    def remember(status: str | None = None) -> None:
        analysis = current_analysis()
        set_decision(
            analysis,
            title=title_for_input(analysis),
            status=status,
            note=note_box.value.strip(),
        )

    def move(step: int) -> None:
        state["index"] = min(max(state["index"] + step, 0), len(analyses) - 1)
        render()

    def on_prev(_):
        remember()
        save_state("Текущее состояние сохранено.")
        move(-1)

    def on_next(_):
        remember()
        save_state("Текущее состояние сохранено.")
        move(1)

    def on_approve(_):
        analysis = current_analysis()
        remember("approved")
        target_path = save_current_copy(analysis, title_for_input(analysis))
        if target_path is not None:
            save_state(f"Страница подтверждена и сохранена: {target_path.name}")
        else:
            save_state(flash["message"])
        if state["index"] < len(analyses) - 1:
            state["index"] += 1
        render()

    def on_skip(_):
        remember("skipped")
        save_state("Страница пропущена.")
        if state["index"] < len(analyses) - 1:
            state["index"] += 1
        render()

    def on_save(_):
        analysis = current_analysis()
        remember()
        target_path = save_current_copy(analysis, title_for_input(analysis))
        if target_path is not None:
            save_state(f"Файл сохранен: {target_path.name}")
        else:
            save_state(flash["message"])
        render()

    def on_like_prev(_):
        if state["index"] <= 0:
            flash["message"] = "Для первой страницы нет предыдущего заголовка."
            render()
            return

        previous_analysis = ensure_analysis(state["index"] - 1)
        previous_decision = decision_for(previous_analysis)
        previous_title = selected_title_for(previous_analysis)
        base_title, previous_index = _split_sequence_title(previous_title)

        previous_sequence_index = 1 if previous_index is None else previous_index
        current_sequence_index = previous_sequence_index + 1

        set_decision(
            previous_analysis,
            title=_format_sequence_title(base_title, previous_sequence_index),
            status=str(previous_decision.get("status") or "edited"),
            note=str(previous_decision.get("note") or ""),
        )

        title_box.value = _format_sequence_title(base_title, current_sequence_index)
        remember()
        save_state(
            "Цепочка продолжена от предыдущей страницы: "
            f"{base_title} ({previous_sequence_index}) -> ({current_sequence_index})."
        )
        render()

    btn_prev.on_click(on_prev)
    btn_next.on_click(on_next)
    btn_approve.on_click(on_approve)
    btn_skip.on_click(on_skip)
    btn_like_prev.on_click(on_like_prev)
    btn_save.on_click(on_save)
    title_box.observe(update_preview, names="value")
    title_box.observe(resize_title_box, names="value")

    action_controls = W.HBox(
        [btn_prev, btn_next, btn_like_prev, btn_approve, btn_skip, btn_save],
        layout=W.Layout(flex_wrap="wrap"),
    )

    left_panel = W.VBox(
        [
            progress_html,
            meta_out,
            action_controls,
            title_box,
            preview_html,
            note_box,
            candidate_html,
            ocr_html,
        ],
        layout=W.Layout(width="45%", min_width="420px"),
    )

    right_panel = W.VBox(
        [image_title_html, image_out, neighbor_out],
        layout=W.Layout(width="55%", min_width="400px"),
    )

    ui = W.HBox(
        [left_panel, right_panel],
        layout=W.Layout(width="100%", align_items="flex-start"),
    )

    render()
    display(ui)
    return ui


def export_notebook_copies(
    analyses: list[PageAnalysis],
    *,
    ui_state_path: Path,
    output_dir: Path,
    unknown_title: str,
    rename_unknown: bool = False,
    only_approved: bool = False,
    dictionary_path: Path | None = None,
    use_variants: bool = True,
    lang: str = "rus+eng",
    psm: int = 6,
    fast_ocr: bool = False,
    threshold: float = 72.0,
    top_ratio: float = 0.45,
    max_lines: int = 20,
) -> list[RenameResult]:
    state = load_verification_ui_state(ui_state_path, analyses)
    output_dir.mkdir(parents=True, exist_ok=True)
    entries = None

    def ensure_analysis(index: int, analysis: PageAnalysis) -> PageAnalysis:
        nonlocal entries
        if not _is_pending_analysis(analysis):
            return analysis
        if dictionary_path is None:
            return analysis
        if entries is None:
            entries = load_dictionary(dictionary_path, use_variants=use_variants)
        loaded = analyze_image(
            analysis.source_path,
            entries=entries,
            lang=lang,
            psm=psm,
            fast_ocr=fast_ocr,
            threshold=threshold,
            top_ratio=top_ratio,
            max_lines=max_lines,
            unknown_title=unknown_title,
        )
        analyses[index] = loaded
        return loaded

    results: list[RenameResult] = []
    for index, analysis in enumerate(analyses):
        analysis = ensure_analysis(index, analysis)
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

        decision = state["decisions"].get(_verification_decision_key(analysis), {})
        status = str(decision.get("status") or "pending")
        if status == "skipped":
            results.append(
                RenameResult(
                    source_path=analysis.source_path,
                    target_path=None,
                    title=str(decision.get("title") or analysis.title),
                    score=analysis.score,
                    candidate=analysis.candidate,
                    status="skipped",
                    message="Page was skipped in notebook verification.",
                )
            )
            continue

        if only_approved and status != "approved":
            results.append(
                RenameResult(
                    source_path=analysis.source_path,
                    target_path=None,
                    title=str(decision.get("title") or analysis.title),
                    score=analysis.score,
                    candidate=analysis.candidate,
                    status="skipped",
                    message="Page is not approved yet.",
                )
            )
            continue

        final_title = str(decision.get("title") or analysis.title).strip() or unknown_title
        if final_title == unknown_title and not rename_unknown:
            results.append(
                RenameResult(
                    source_path=analysis.source_path,
                    target_path=None,
                    title=final_title,
                    score=analysis.score,
                    candidate=analysis.candidate,
                    status="skipped",
                    message="Title was not confidently identified.",
                )
            )
            continue

        target_path = build_output_target_path(analysis.source_path, final_title, output_dir)
        _remove_existing_output_for_page(output_dir, analysis, target_path)
        shutil.copy2(analysis.source_path, target_path)
        results.append(
            RenameResult(
                source_path=analysis.source_path,
                target_path=target_path,
                title=final_title,
                score=analysis.score,
                candidate=analysis.candidate,
                status="copied",
                message=f"File copied to {output_dir.name}.",
            )
        )

    return results


def run_notebook_verification(
    *,
    pages_dir: Path,
    dictionary_path: Path,
    use_variants: bool,
    lang: str,
    psm: int,
    fast_ocr: bool,
    threshold: float,
    top_ratio: float,
    max_lines: int,
    unknown_title: str,
    session_path: Path,
    ui_state_path: Path,
    title_options: list[str] | None = None,
    output_dir: Path | None = None,
    show_progress: bool = True,
) -> tuple[list[PageAnalysis], object]:
    entries = load_dictionary(dictionary_path, use_variants=use_variants)
    image_paths = list_image_paths(pages_dir)
    analyses = [_make_pending_analysis(path) for path in image_paths]

    def persist_analyses(current_analyses: list[PageAnalysis]) -> None:
        save_notebook_session(
            current_analyses,
            session_path,
            dictionary_path=dictionary_path,
            use_variants=use_variants,
            lang=lang,
            fast_ocr=fast_ocr,
            threshold=threshold,
            top_ratio=top_ratio,
            max_lines=max_lines,
            unknown_title=unknown_title,
        )

    def load_analysis(index: int) -> PageAnalysis:
        analysis = analyses[index]
        if not _is_pending_analysis(analysis):
            return analysis
        if show_progress:
            print(f"[{index + 1}/{len(analyses)}] analyzing {analysis.source_path.name}")
        return analyze_image(
            analysis.source_path,
            entries=entries,
            lang=lang,
            psm=psm,
            fast_ocr=fast_ocr,
            threshold=threshold,
            top_ratio=top_ratio,
            max_lines=max_lines,
            unknown_title=unknown_title,
        )

    persist_analyses(analyses)
    print("Notebook verification started in lazy mode.")
    print("Pages are analyzed when you open them in the interface.")
    print(f"Notebook session saved to: {session_path}")
    ui = launch_verification_ui(
        analyses,
        session_path=ui_state_path,
        title_options=title_options,
        dictionary_path=dictionary_path,
        output_dir=output_dir or session_path.parent.parent / DEFAULT_OUTPUT_DIR_NAME,
        analysis_loader=load_analysis,
        on_analysis_updated=persist_analyses,
    )
    return analyses, ui
