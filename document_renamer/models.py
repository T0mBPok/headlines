from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(slots=True)
class OCRLine:
    text: str
    confidence: float
    left: int
    top: int
    width: int
    height: int
    y_ratio: float


@dataclass(slots=True)
class TitleEntry:
    canonical: str
    forms: set[str]
    keywords: set[str]
    strong_keywords: set[str]
    lead_tokens: tuple[str, ...]
    usage_count: int = 0


@dataclass(slots=True)
class MatchResult:
    title: str
    score: float
    candidate: str
    matched_form: str
    coverage: float = 0.0


@dataclass(slots=True)
class PageAnalysis:
    source_path: Path
    page_label: str
    title: str
    score: float
    candidate: str
    matched_form: str
    lines: list[OCRLine]
    error: str | None


@dataclass(slots=True)
class RenameResult:
    source_path: Path
    target_path: Path | None
    title: str
    score: float
    candidate: str
    status: str
    message: str
