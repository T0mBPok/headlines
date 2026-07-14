from __future__ import annotations

import argparse
from pathlib import Path

from .renamer import process_folder, write_report
from .verification import run_verification


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="document-renamer",
        description="Rename page images as <page_number>_<document_title> using OCR and dictionary matching.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    process_folder_parser = subparsers.add_parser("process-folder", help="Process all images in a folder.")
    process_folder_parser.add_argument("folder", type=Path, help="Folder with page images.")
    process_folder_parser.add_argument(
        "--dictionary",
        type=Path,
        required=True,
        help="CSV dictionary file with canonical titles and optional variants.",
    )
    process_folder_parser.add_argument(
        "--canonical-only",
        action="store_true",
        help="Ignore the variants column and match only by canonical titles.",
    )
    process_folder_parser.add_argument(
        "--lang",
        default="rus+eng",
        help="OCR language hint for RapidOCR. For Russian documents use ru or rus+eng.",
    )
    process_folder_parser.add_argument(
        "--psm",
        type=int,
        default=6,
        help="Legacy segmentation parameter kept for compatibility; ignored by RapidOCR.",
    )
    process_folder_parser.add_argument(
        "--fast-ocr",
        action="store_true",
        help="Skip rotation fallbacks and use only the primary OCR pass.",
    )
    process_folder_parser.add_argument("--threshold", type=float, default=72.0, help="Minimum match score.")
    process_folder_parser.add_argument("--workers", type=int, default=1, help="OCR worker threads.")
    process_folder_parser.add_argument(
        "--top-ratio",
        type=float,
        default=0.45,
        help="Upper page ratio to prioritize when searching for titles.",
    )
    process_folder_parser.add_argument(
        "--max-lines",
        type=int,
        default=20,
        help="How many initial OCR lines are prioritized.",
    )
    process_folder_parser.add_argument(
        "--unknown-title",
        default="НЕ_ОПРЕДЕЛЕНО",
        help="Fallback title when no confident match is found.",
    )
    process_folder_parser.add_argument(
        "--rename-unknown",
        action="store_true",
        help="Rename even when the title was not confidently identified.",
    )
    process_folder_parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Preview results without renaming files.",
    )
    process_folder_parser.add_argument(
        "--report",
        type=Path,
        help="Optional JSON report path.",
    )

    verify_parser = subparsers.add_parser(
        "verify-folder",
        help="Run OCR analysis and open a local web UI for manual verification.",
    )
    verify_parser.add_argument("folder", type=Path, help="Folder with page images.")
    verify_parser.add_argument(
        "--dictionary",
        type=Path,
        required=True,
        help="CSV dictionary file with canonical titles and optional variants.",
    )
    verify_parser.add_argument(
        "--canonical-only",
        action="store_true",
        help="Ignore the variants column and match only by canonical titles.",
    )
    verify_parser.add_argument(
        "--lang",
        default="rus+eng",
        help="OCR language hint for RapidOCR. For Russian documents use ru or rus+eng.",
    )
    verify_parser.add_argument(
        "--psm",
        type=int,
        default=6,
        help="Legacy segmentation parameter kept for compatibility; ignored by RapidOCR.",
    )
    verify_parser.add_argument(
        "--fast-ocr",
        action="store_true",
        help="Skip rotation fallbacks and use only the primary OCR pass.",
    )
    verify_parser.add_argument("--threshold", type=float, default=72.0, help="Minimum match score.")
    verify_parser.add_argument("--workers", type=int, default=1, help="OCR worker threads.")
    verify_parser.add_argument(
        "--top-ratio",
        type=float,
        default=0.45,
        help="Upper page ratio to prioritize when searching for titles.",
    )
    verify_parser.add_argument(
        "--max-lines",
        type=int,
        default=20,
        help="How many initial OCR lines are prioritized.",
    )
    verify_parser.add_argument(
        "--unknown-title",
        default="НЕ_ОПРЕДЕЛЕНО",
        help="Fallback title when no confident match is found.",
    )
    verify_parser.add_argument(
        "--session",
        type=Path,
        default=Path("./reports/verification_session.json"),
        help="Path to the JSON session file.",
    )
    verify_parser.add_argument("--host", default="127.0.0.1", help="Host for the local verification server.")
    verify_parser.add_argument("--port", type=int, default=8787, help="Port for the local verification server.")
    verify_parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume an existing verification session instead of rebuilding OCR results.",
    )
    return parser


def print_results(results) -> None:
    for result in results:
        target = str(result.target_path) if result.target_path else "-"
        print(
            f"[{result.status}] {result.source_path.name} -> {target} | "
            f"title={result.title} | score={result.score:.1f}"
        )
        if result.candidate:
            print(f"  candidate: {result.candidate}")
        if result.message:
            print(f"  note: {result.message}")


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    if args.command == "process-folder":
        results = process_folder(
            args.folder,
            dictionary_path=args.dictionary,
            use_variants=not args.canonical_only,
            lang=args.lang,
            psm=args.psm,
            fast_ocr=args.fast_ocr,
            threshold=args.threshold,
            top_ratio=args.top_ratio,
            max_lines=args.max_lines,
            dry_run=args.dry_run,
            unknown_title=args.unknown_title,
            rename_unknown=args.rename_unknown,
            workers=args.workers,
        )
        print_results(results)
        if args.report:
            write_report(results, args.report)
            print(f"Report written to: {args.report}")
        return 0

    if args.command == "verify-folder":
        run_verification(
            args.folder,
            dictionary_path=args.dictionary,
            use_variants=not args.canonical_only,
            lang=args.lang,
            psm=args.psm,
            fast_ocr=args.fast_ocr,
            threshold=args.threshold,
            top_ratio=args.top_ratio,
            max_lines=args.max_lines,
            unknown_title=args.unknown_title,
            session_path=args.session,
            host=args.host,
            port=args.port,
            resume=args.resume,
            workers=args.workers,
        )
        return 0

    parser.print_help()
    return 1
