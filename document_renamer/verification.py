from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from flask import Flask, redirect, render_template_string, request, url_for

from .models import OCRLine, PageAnalysis, RenameResult
from .renamer import analyze_folder, build_output_target_path, write_report


DEFAULT_OUTPUT_DIR = Path("output")


def _line_to_dict(line: OCRLine) -> dict[str, object]:
    return {
        "text": line.text,
        "confidence": line.confidence,
        "left": line.left,
        "top": line.top,
        "width": line.width,
        "height": line.height,
        "y_ratio": line.y_ratio,
    }


def _line_from_dict(payload: dict[str, object]) -> OCRLine:
    return OCRLine(
        text=str(payload.get("text") or ""),
        confidence=float(payload.get("confidence") or 0.0),
        left=int(payload.get("left") or 0),
        top=int(payload.get("top") or 0),
        width=int(payload.get("width") or 0),
        height=int(payload.get("height") or 0),
        y_ratio=float(payload.get("y_ratio") or 0.0),
    )


def _analysis_to_dict(analysis: PageAnalysis) -> dict[str, object]:
    return {
        "source_path": str(analysis.source_path),
        "page_label": analysis.page_label,
        "title": analysis.title,
        "score": analysis.score,
        "candidate": analysis.candidate,
        "matched_form": analysis.matched_form,
        "error": analysis.error,
        "lines": [_line_to_dict(line) for line in analysis.lines],
    }


def _analysis_from_dict(payload: dict[str, object]) -> PageAnalysis:
    return PageAnalysis(
        source_path=Path(str(payload["source_path"])),
        page_label=str(payload.get("page_label") or ""),
        title=str(payload.get("title") or ""),
        score=float(payload.get("score") or 0.0),
        candidate=str(payload.get("candidate") or ""),
        matched_form=str(payload.get("matched_form") or ""),
        error=str(payload["error"]) if payload.get("error") else None,
        lines=[_line_from_dict(line) for line in payload.get("lines", []) if isinstance(line, dict)],
    )


def save_session(session: dict[str, object], session_path: Path) -> None:
    session_path.parent.mkdir(parents=True, exist_ok=True)
    session["saved_at"] = datetime.now(timezone.utc).isoformat()
    session_path.write_text(json.dumps(session, ensure_ascii=False, indent=2), encoding="utf-8")


def load_session(session_path: Path) -> dict[str, object]:
    payload = json.loads(session_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Invalid verification session: {session_path}")
    payload.setdefault("decisions", {})
    return payload


def build_session(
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
    workers: int = 1,
) -> dict[str, object]:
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
        show_progress=True,
        workers=workers,
    )
    return {
        "folder": str(folder),
        "dictionary_path": str(dictionary_path),
        "unknown_title": unknown_title,
        "decisions": {},
        "pages": [_analysis_to_dict(analysis) for analysis in analyses],
    }


def _session_pages(session: dict[str, object]) -> list[PageAnalysis]:
    return [
        _analysis_from_dict(page)
        for page in session.get("pages", [])
        if isinstance(page, dict) and page.get("source_path")
    ]


def _decision_key(analysis: PageAnalysis) -> str:
    return str(analysis.source_path)


def _export_results(session: dict[str, object], output_dir: Path, only_approved: bool) -> list[RenameResult]:
    output_dir.mkdir(parents=True, exist_ok=True)
    unknown_title = str(session.get("unknown_title") or "НЕ_ОПРЕДЕЛЕНО")
    decisions = session.setdefault("decisions", {})
    results: list[RenameResult] = []

    for analysis in _session_pages(session):
        decision = decisions.get(_decision_key(analysis), {})
        if not isinstance(decision, dict):
            decision = {}
        status = str(decision.get("status") or "pending")
        final_title = str(decision.get("title") or analysis.title).strip() or unknown_title

        if analysis.error:
            results.append(
                RenameResult(analysis.source_path, None, final_title, 0.0, "", "error", analysis.error)
            )
            continue
        if status == "skipped" or (only_approved and status != "approved"):
            results.append(
                RenameResult(analysis.source_path, None, final_title, analysis.score, analysis.candidate, "skipped", "")
            )
            continue
        if final_title == unknown_title:
            results.append(
                RenameResult(
                    analysis.source_path,
                    None,
                    final_title,
                    analysis.score,
                    analysis.candidate,
                    "skipped",
                    "Title was not confidently identified.",
                )
            )
            continue

        target_path = build_output_target_path(analysis.source_path, final_title, output_dir)
        target_path.write_bytes(analysis.source_path.read_bytes())
        results.append(
            RenameResult(
                analysis.source_path,
                target_path,
                final_title,
                analysis.score,
                analysis.candidate,
                "copied",
                f"File copied to {output_dir}.",
            )
        )

    return results


PAGE_TEMPLATE = """
<!doctype html>
<html lang="ru">
<head>
  <meta charset="utf-8">
  <title>DocumentRenamer verification</title>
  <style>
    body { font-family: system-ui, sans-serif; margin: 24px; color: #202124; }
    table { border-collapse: collapse; width: 100%; }
    th, td { border-bottom: 1px solid #ddd; padding: 8px; vertical-align: top; }
    input[type=text] { width: 100%; box-sizing: border-box; padding: 6px; }
    button { padding: 7px 10px; margin-right: 4px; cursor: pointer; }
    .muted { color: #666; font-size: 13px; }
    .err { color: #9b1c1c; }
    .ok { color: #0f6b2f; }
  </style>
</head>
<body>
  <h1>DocumentRenamer</h1>
  <p class="muted">Проверь названия, нажми «ОК» для нужных страниц и потом «Экспортировать».</p>
  {% if message %}<p class="ok">{{ message }}</p>{% endif %}
  <form method="post" action="{{ url_for('export') }}">
    <button name="only_approved" value="1">Экспортировать подтвержденные</button>
    <button name="only_approved" value="0">Экспортировать все уверенные</button>
  </form>
  <table>
    <thead><tr><th>Файл</th><th>Название</th><th>OCR</th><th>Действие</th></tr></thead>
    <tbody>
    {% for page in pages %}
      {% set key = page.source_path|string %}
      {% set decision = decisions.get(key, {}) %}
      <tr>
        <td>
          <b>{{ page.source_path.name }}</b><br>
          <span class="muted">score={{ "%.1f"|format(page.score) }} status={{ decision.get("status", "pending") }}</span>
          {% if page.error %}<div class="err">{{ page.error }}</div>{% endif %}
        </td>
        <td>
          <form method="post" action="{{ url_for('decide', index=loop.index0) }}">
            <input type="text" name="title" value="{{ decision.get('title', page.title) }}">
            <button name="status" value="approved">ОК</button>
            <button name="status" value="skipped">Пропустить</button>
          </form>
        </td>
        <td>
          <div>{{ page.candidate }}</div>
          <div class="muted">
          {% for line in page.lines[:6] %}
            {{ line.text }}{% if not loop.last %}<br>{% endif %}
          {% endfor %}
          </div>
        </td>
        <td><span class="muted">{{ page.source_path }}</span></td>
      </tr>
    {% endfor %}
    </tbody>
  </table>
</body>
</html>
"""


def create_app(session_path: Path, *, output_dir: Path = DEFAULT_OUTPUT_DIR) -> Flask:
    app = Flask(__name__)

    @app.get("/")
    def index():
        session = load_session(session_path)
        return render_template_string(
            PAGE_TEMPLATE,
            pages=_session_pages(session),
            decisions=session.setdefault("decisions", {}),
            message=request.args.get("message", ""),
        )

    @app.post("/decide/<int:index>")
    def decide(index: int):
        session = load_session(session_path)
        pages = _session_pages(session)
        if index < 0 or index >= len(pages):
            return redirect(url_for("index", message="Страница не найдена"))
        analysis = pages[index]
        session.setdefault("decisions", {})[_decision_key(analysis)] = {
            "status": request.form.get("status") or "approved",
            "title": request.form.get("title") or analysis.title,
        }
        save_session(session, session_path)
        return redirect(url_for("index", message="Сохранено"))

    @app.post("/export")
    def export():
        session = load_session(session_path)
        only_approved = request.form.get("only_approved") == "1"
        results = _export_results(session, output_dir, only_approved=only_approved)
        report_path = output_dir / "report.json"
        write_report(results, report_path)
        return redirect(url_for("index", message=f"Экспорт готов: {output_dir}"))

    return app


def run_verification(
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
    session_path: Path,
    host: str,
    port: int,
    resume: bool,
    workers: int = 1,
) -> None:
    if resume and session_path.exists():
        print(f"Resuming verification session: {session_path}")
    else:
        session = build_session(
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
        save_session(session, session_path)
        print(f"Verification session saved to: {session_path}")

    app = create_app(session_path, output_dir=Path("output"))
    print(f"Open http://{host}:{port}")
    app.run(host=host, port=port, debug=False)
