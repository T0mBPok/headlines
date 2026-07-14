from __future__ import annotations

from collections import Counter
import csv
from functools import lru_cache
from pathlib import Path

from .models import TitleEntry
from .normalization import build_text_variants, normalize_text


USAGE_COUNT_COLUMN = "usage_count"


def _keywords_from_text(text: str) -> set[str]:
    normalized = normalize_text(text)
    return {token for token in normalized.split() if len(token) >= 3}


def _lead_tokens(text: str) -> tuple[str, ...]:
    normalized = normalize_text(text)
    tokens = [token for token in normalized.split() if len(token) >= 3]
    return tuple(tokens[:2])


def load_dictionary(path: Path, *, use_variants: bool = True) -> list[TitleEntry]:
    resolved_path = path.resolve()
    mtime_ns = resolved_path.stat().st_mtime_ns
    return _load_dictionary_cached(resolved_path, mtime_ns, use_variants)


@lru_cache(maxsize=8)
def _load_dictionary_cached(path: Path, mtime_ns: int, use_variants: bool) -> list[TitleEntry]:
    del mtime_ns
    raw_entries: list[dict[str, object]] = []

    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            canonical = (row.get("canonical") or "").strip()
            if not canonical:
                continue

            forms: set[str] = set()
            forms.update(build_text_variants(canonical))
            keywords = _keywords_from_text(canonical)

            if use_variants:
                variants = (row.get("variants") or "").split(";")
                for variant in variants:
                    forms.update(build_text_variants(variant))
                    keywords.update(_keywords_from_text(variant))

            raw_entries.append(
                {
                    "canonical": canonical,
                    "forms": forms,
                    "keywords": keywords,
                    "lead_tokens": _lead_tokens(canonical),
                    "usage_count": max(int((row.get(USAGE_COUNT_COLUMN) or "0").strip() or 0), 0),
                }
            )

    if not raw_entries:
        raise ValueError(f"Dictionary is empty: {path}")

    keyword_frequency: Counter[str] = Counter()
    for entry in raw_entries:
        for keyword in set(entry["keywords"]):
            keyword_frequency[keyword] += 1

    strong_keyword_threshold = max(8, len(raw_entries) // 8)
    entries: list[TitleEntry] = []
    for entry in raw_entries:
        keywords = set(entry["keywords"])
        strong_keywords = {
            keyword
            for keyword in keywords
            if keyword_frequency[keyword] <= strong_keyword_threshold and len(keyword) >= 4
        }
        if not strong_keywords:
            strong_keywords = {
                keyword
                for keyword in keywords
                if len(keyword) >= 5
            } or set(keywords)

        entries.append(
            TitleEntry(
                canonical=str(entry["canonical"]),
                forms=set(entry["forms"]),
                keywords=keywords,
                strong_keywords=strong_keywords,
                lead_tokens=tuple(entry["lead_tokens"]),
                usage_count=int(entry["usage_count"]),
            )
        )

    return entries


def increment_usage_counts(path: Path, title_counts: Counter[str]) -> None:
    """Persist confirmed title usage without changing existing dictionary fields."""
    normalized_counts = {
        title.strip().casefold(): int(count)
        for title, count in title_counts.items()
        if title.strip() and int(count) > 0
    }
    if not normalized_counts or not path.exists():
        return

    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        fieldnames = list(reader.fieldnames or ["canonical"])
        rows = list(reader)

    if USAGE_COUNT_COLUMN not in fieldnames:
        fieldnames.append(USAGE_COUNT_COLUMN)

    for row in rows:
        key = (row.get("canonical") or "").strip().casefold()
        current = max(int((row.get(USAGE_COUNT_COLUMN) or "0").strip() or 0), 0)
        row[USAGE_COUNT_COLUMN] = str(current + normalized_counts.get(key, 0))

    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    _load_dictionary_cached.cache_clear()
