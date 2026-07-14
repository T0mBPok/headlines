from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import math
from statistics import median

from rapidfuzz import fuzz

from .models import MatchResult, OCRLine, TitleEntry
from .normalization import build_text_variants, compact_text, normalize_text


@dataclass(slots=True)
class CandidateWindow:
    text: str
    confidence: float
    y_ratio: float
    line_count: int
    first_line_text: str
    size_ratio: float
    line_indexes: tuple[int, ...]


HEADER_TOKENS = {
    "министерство",
    "главспецпромстрой",
    "главк",
    "глав",
    "трест",
    "управление",
    "объединение",
    "ссср",
    "рсфср",
    "республика",
}


def _candidate_tokens(text: str) -> set[str]:
    return {token for token in text.split() if len(token) >= 3}


def _sorted_token_key(text: str) -> str:
    tokens = [token for token in text.split() if token]
    return " ".join(sorted(tokens))


@lru_cache(maxsize=4096)
def _form_features(forms: tuple[str, ...]) -> tuple[tuple[str, str, str], ...]:
    return tuple((form, compact_text(form), _sorted_token_key(form)) for form in forms)


def _join_candidate_text(parts: list[str]) -> str:
    assembled = ""
    for part in parts:
        chunk = part.strip()
        if not chunk:
            continue
        if not assembled:
            assembled = chunk
            continue
        if assembled.endswith("-"):
            assembled = f"{assembled[:-1]}{chunk}"
        else:
            assembled = f"{assembled} {chunk}"
    return assembled


def _letter_count(text: str) -> int:
    return sum(1 for char in text if char.isalpha())


def _digit_count(text: str) -> int:
    return sum(1 for char in text if char.isdigit())


def _is_artifact_line(line: OCRLine, *, typical_height: float) -> bool:
    normalized = normalize_text(line.text)
    if not normalized:
        return True

    compact = compact_text(normalized)
    if not compact:
        return True

    letters = _letter_count(compact)
    digits = _digit_count(compact)
    tokens = normalized.split()
    unique_chars = len(set(compact))
    has_alpha = letters > 0

    if not has_alpha:
        return True
    if letters <= 1 and digits <= 2:
        return True
    if len(compact) <= 2 and line.confidence < 90.0:
        return True
    if len(tokens) == 1 and letters <= 3 and line.confidence < 72.0 and line.height < typical_height:
        return True
    if unique_chars == 1 and len(compact) >= 3:
        return True
    if letters / max(len(compact), 1) < 0.45 and line.confidence < 78.0:
        return True

    return False


def _lines_are_neighbors(first: OCRLine, second: OCRLine, *, typical_height: float) -> bool:
    vertical_gap = second.top - (first.top + first.height)
    max_gap = max(typical_height * 2.4, max(first.height, second.height) * 2.2, 36.0)
    return vertical_gap <= max_gap


def _window_rank(candidate: CandidateWindow) -> tuple[float, float, float, int]:
    return (
        candidate.confidence,
        candidate.size_ratio,
        -candidate.y_ratio,
        len(candidate.text),
    )


def _windows_overlap(left: CandidateWindow, right: CandidateWindow) -> bool:
    return bool(set(left.line_indexes) & set(right.line_indexes))


def _append_candidate(
    candidates: list[CandidateWindow],
    seen_windows: dict[tuple[str, int], list[int]],
    candidate: CandidateWindow,
) -> None:
    normalized = normalize_text(candidate.text)
    if not normalized:
        return

    key = (normalized, candidate.line_count)
    for existing_index in seen_windows.get(key, []):
        existing = candidates[existing_index]
        if not _windows_overlap(existing, candidate):
            continue
        if _window_rank(candidate) > _window_rank(existing):
            candidates[existing_index] = candidate
        return

    seen_windows.setdefault(key, []).append(len(candidates))
    candidates.append(candidate)


def _build_candidates(
    lines: list[OCRLine],
    *,
    max_lines: int,
    top_ratio: float,
) -> list[CandidateWindow]:
    filtered: list[tuple[int, OCRLine]] = []
    for index, line in enumerate(lines):
        if index < max_lines or line.y_ratio <= top_ratio:
            filtered.append((index, line))

    baseline_height = median(line.height for _, line in filtered) if filtered else 1.0
    meaningful = [
        (source_index, line)
        for source_index, line in filtered
        if not _is_artifact_line(line, typical_height=baseline_height)
    ]
    working_lines = meaningful or filtered
    typical_height = median(line.height for _, line in working_lines) if working_lines else 1.0
    candidates: list[CandidateWindow] = []
    seen_windows: dict[tuple[str, int], list[int]] = {}
    for index, (source_index, line) in enumerate(working_lines):
        _append_candidate(
            candidates,
            seen_windows,
            CandidateWindow(
                text=line.text,
                confidence=line.confidence,
                y_ratio=line.y_ratio,
                line_count=1,
                first_line_text=line.text,
                size_ratio=line.height / max(typical_height, 1.0),
                line_indexes=(source_index,),
            )
        )

        collected_lines = [line]
        collected_indexes = [source_index]
        for next_index in range(index + 1, min(index + 4, len(working_lines))):
            _, previous_line = working_lines[next_index - 1]
            next_source_index, next_line = working_lines[next_index]
            if not _lines_are_neighbors(previous_line, next_line, typical_height=typical_height):
                break

            collected_lines.append(next_line)
            collected_indexes.append(next_source_index)

            _append_candidate(
                candidates,
                seen_windows,
                CandidateWindow(
                    text=_join_candidate_text([current_line.text for current_line in collected_lines]),
                    confidence=sum(current_line.confidence for current_line in collected_lines)
                    / len(collected_lines),
                    y_ratio=min(current_line.y_ratio for current_line in collected_lines),
                    line_count=len(collected_lines),
                    first_line_text=line.text,
                    size_ratio=max(current_line.height for current_line in collected_lines)
                    / max(typical_height, 1.0),
                    line_indexes=tuple(collected_indexes),
                ),
            )

    return candidates


def _select_entries(entries: list[TitleEntry], normalized_candidate: str) -> list[TitleEntry]:
    candidate_tokens = _candidate_tokens(normalized_candidate)
    if not candidate_tokens:
        return entries

    ranked_entries: list[tuple[int, TitleEntry]] = []
    for entry in entries:
        overlap = len(candidate_tokens & entry.strong_keywords)
        if overlap:
            ranked_entries.append((overlap * 10 + len(candidate_tokens & entry.keywords), entry))

    if ranked_entries:
        ranked_entries.sort(key=lambda item: item[0], reverse=True)
        return [entry for _, entry in ranked_entries[:12]]

    # Fallback: keep only entries that share at least one substring hint.
    hinted_entries = [
        entry
        for entry in entries
        if any(keyword in normalized_candidate for keyword in entry.keywords)
    ]
    return hinted_entries[:12] or entries


def _score_candidate(
    candidate: CandidateWindow,
    entry: TitleEntry,
    *,
    candidate_variants: set[str],
    normalized_candidate: str,
) -> tuple[float, str, float]:
    text_score = 0.0
    best_form = ""
    candidate_tokens = _candidate_tokens(normalized_candidate)
    strong_overlap = candidate_tokens & entry.strong_keywords
    keyword_overlap = candidate_tokens & entry.keywords
    compact_candidate = compact_text(normalized_candidate)
    sorted_candidate = _sorted_token_key(normalized_candidate)
    lead_match = any(
        lead_token and (
            normalized_candidate.startswith(lead_token)
            or lead_token in normalize_text(candidate.first_line_text)
        )
        for lead_token in entry.lead_tokens
    )
    entry_tokens = [token for token in normalize_text(entry.canonical).split() if len(token) >= 2]
    candidate_token_list = [token for token in normalized_candidate.split() if len(token) >= 2]
    covered_title_tokens = sum(
        1
        for title_token in entry_tokens
        if any(fuzz.ratio(title_token, candidate_token) >= 82 for candidate_token in candidate_token_list)
    )
    title_coverage = covered_title_tokens / max(len(entry_tokens), 1)
    covered_candidate_tokens = sum(
        1
        for candidate_token in candidate_token_list
        if any(fuzz.ratio(candidate_token, title_token) >= 82 for title_token in entry_tokens)
    )
    candidate_coverage = covered_candidate_tokens / max(len(candidate_token_list), 1)
    balanced_coverage = min(title_coverage, candidate_coverage)
    overflow_ratio = max(len(entry_tokens) - len(candidate_token_list), 0) / max(len(entry_tokens), 1)

    form_features = _form_features(tuple(sorted(entry.forms)))
    for variant in candidate_variants:
        for form, compact_form, sorted_form in form_features:
            if compact_candidate and compact_candidate == compact_form:
                score = 100.0
            else:
                score = max(
                    float(fuzz.WRatio(variant, form)),
                    float(fuzz.token_sort_ratio(variant, form)) * 0.985,
                    float(fuzz.partial_ratio(variant, form)) * 0.94,
                    float(fuzz.ratio(compact_candidate, compact_form)) * 0.97,
                    float(fuzz.ratio(sorted_candidate, sorted_form)) * 0.96,
                )
            if score > text_score:
                text_score = score
                best_form = form

    keyword_bonus = min(16.0, len(strong_overlap) * 8.0 + len(keyword_overlap) * 2.0)
    lead_bonus = 10.0 if lead_match else 0.0
    multiline_bonus = 0.0
    first_line_norm = normalize_text(candidate.first_line_text)
    first_line_tokens = first_line_norm.split()
    if candidate.line_count >= 2 and lead_match and len(first_line_tokens) <= 3:
        multiline_bonus += 9.0
    if candidate.line_count >= 3 and (strong_overlap or keyword_overlap):
        multiline_bonus += 4.0
    # if candidate.line_count >= 2 and any(token in {"акт", "паспорт"} for token in first_line_tokens):
    #     multiline_bonus += 6.0

    position_bonus = max(0.0, (1.0 - min(candidate.y_ratio / 0.40, 1.0)) * 10.0)
    confidence_bonus = min(max(candidate.confidence, 0.0), 100.0) / 100.0 * 8.0
    size_bonus = min(10.0, max(candidate.size_ratio - 1.0, 0.0) * 6.0)
    compact_bonus = 5.0 if compact_candidate and compact_candidate == compact_text(best_form) else 0.0
    coverage_bonus = balanced_coverage * 22.0
    overflow_penalty = overflow_ratio * (20.0 if title_coverage < 0.85 else 6.0)
    frequency_bonus = min(4.0, math.log2(entry.usage_count + 1) * 0.75)

    header_penalty = 0.0
    header_hits = len(candidate_tokens & HEADER_TOKENS)
    if header_hits and not strong_overlap and not lead_match:
        header_penalty += min(26.0, header_hits * 8.0)
    if len(candidate_tokens) >= 8 and not strong_overlap and not lead_match:
        header_penalty += 12.0

    final_score = (
        text_score * 0.68
        + keyword_bonus
        + lead_bonus
        + multiline_bonus
        + position_bonus
        + confidence_bonus
        + size_bonus
        + compact_bonus
        + coverage_bonus
        + frequency_bonus
        - header_penalty
        - overflow_penalty
    )

    final_score = min(100.0, max(0.0, final_score))
    return final_score, best_form, balanced_coverage


def find_best_title(
    lines: list[OCRLine],
    entries: list[TitleEntry],
    *,
    threshold: float = 72.0,
    top_ratio: float = 0.45,
    max_lines: int = 20,
    unknown_title: str = "НЕ_ОПРЕДЕЛЕНО",
) -> MatchResult:
    if not lines:
        return MatchResult(
            title=unknown_title,
            score=0.0,
            candidate="",
            matched_form="",
        )

    best_result = MatchResult(
        title=unknown_title,
        score=0.0,
        candidate="",
        matched_form="",
    )
    best_usage_count = 0

    for candidate in _build_candidates(lines, max_lines=max_lines, top_ratio=top_ratio):
        normalized_candidate = normalize_text(candidate.text)
        candidate_variants = build_text_variants(candidate.text)
        relevant_entries = _select_entries(entries, normalized_candidate)

        for entry in relevant_entries:
            score, matched_form, coverage = _score_candidate(
                candidate,
                entry,
                candidate_variants=candidate_variants,
                normalized_candidate=normalized_candidate,
            )
            is_better = score > best_result.score + 0.75
            if abs(score - best_result.score) <= 0.75:
                is_better = coverage > best_result.coverage + 0.02 or (
                    abs(coverage - best_result.coverage) <= 0.02
                    and entry.usage_count > best_usage_count
                )
            if is_better:
                best_result = MatchResult(
                    title=entry.canonical,
                    score=score,
                    candidate=candidate.text,
                    matched_form=matched_form,
                    coverage=coverage,
                )
                best_usage_count = entry.usage_count

    if best_result.score < threshold:
        return MatchResult(
            title=unknown_title,
            score=best_result.score,
            candidate=best_result.candidate,
            matched_form=best_result.matched_form,
            coverage=best_result.coverage,
        )

    return best_result
