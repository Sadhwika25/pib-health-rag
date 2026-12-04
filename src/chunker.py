"""Structure-aware semantic chunking enforcing 200-500 words per chunk."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

from src.config import CHUNKS_PATH, Settings
from src.ingest import DocumentBlock


@dataclass
class SectionUnit:
    """A coherent section or subsection containing ordered text blocks."""

    major_section: str
    section_title: str
    blocks: list[str] = field(default_factory=list)

    @property
    def word_count(self) -> int:
        return sum(len(b.split()) for b in self.blocks)


@dataclass
class Chunk:
    """A retrieval chunk with metadata and bounded word count."""

    chunk_id: str
    major_section: str
    section_title: str
    subsections: list[str]
    text: str
    embedding_text: str
    word_count: int


def count_words(text: str) -> int:
    """Count whitespace-delimited words, ignoring bare bullet markers and dashes."""
    return sum(1 for token in text.split() if any(ch.isalnum() for ch in token))


def _split_sentences(text: str) -> list[str]:
    """Split a long paragraph into sentences as a last-resort fallback."""
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])", text.strip())
    return [p.strip() for p in parts if p.strip()]


def _group_into_sections(blocks: list[DocumentBlock]) -> list[SectionUnit]:
    """Group parsed blocks into hierarchical SectionUnit objects."""
    units: list[SectionUnit] = []
    current_major = "Overview: India's Health Transformation"
    current = SectionUnit(major_section=current_major, section_title=current_major)

    for block in blocks:
        if block.kind == "heading":
            if current.blocks:
                units.append(current)
            if block.is_major_heading:
                current_major = block.text
            current = SectionUnit(
                major_section=current_major,
                section_title=block.text,
            )
        else:
            current.blocks.append(block.text)

    if current.blocks:
        units.append(current)
    return units


def _split_large_unit(
    unit: SectionUnit,
    min_words: int,
    target_words: int,
    max_words: int,
) -> list[tuple[str, str, list[str], str]]:
    """Split an oversized SectionUnit on paragraph/list boundaries into balanced chunks."""
    expanded_blocks: list[str] = []
    for block in unit.blocks:
        if count_words(block) <= max_words:
            expanded_blocks.append(block)
        else:
            expanded_blocks.extend(_split_sentences(block))

    groups: list[list[str]] = []
    current_group: list[str] = []
    current_words = 0

    for block in expanded_blocks:
        bw = count_words(block)
        if current_group and (current_words + bw > max_words or current_words >= target_words):
            groups.append(current_group)
            current_group = [block]
            current_words = bw
        else:
            current_group.append(block)
            current_words += bw

    if current_group:
        groups.append(current_group)

    # Rebalance trailing short group if < min_words
    if len(groups) >= 2 and count_words("\n\n".join(groups[-1])) < min_words:
        while len(groups[-2]) > 1 and count_words("\n\n".join(groups[-1])) < min_words:
            moved = groups[-2].pop()
            groups[-1].insert(0, moved)
        last_words = count_words("\n\n".join(groups[-1]))
        prev_words = count_words("\n\n".join(groups[-2]))
        if last_words < min_words and prev_words + last_words <= max_words:
            groups[-2].extend(groups[-1])
            groups.pop()

    results: list[tuple[str, str, list[str], str]] = []
    total = len(groups)
    for idx, grp in enumerate(groups, start=1):
        title = unit.section_title if total == 1 else f"{unit.section_title} (Part {idx}/{total})"
        body = f"{title}\n\n" + "\n\n".join(grp)
        results.append((unit.major_section, title, [unit.section_title], body))
    return results


def _merge_small_units(
    units: list[SectionUnit],
    min_words: int,
    target_words: int,
    max_words: int,
) -> list[tuple[str, str, list[str], str]]:
    """Merge adjacent small subsections and split large ones to keep all chunks in [min_words, max_words]."""
    raw_items: list[tuple[str, str, list[str], str]] = []

    pending_units: list[SectionUnit] = []
    pending_words = 0

    def flush_pending() -> None:
        nonlocal pending_units, pending_words
        if not pending_units:
            return
        major = " / ".join(dict.fromkeys(u.major_section for u in pending_units))
        titles = [u.section_title for u in pending_units]
        title = titles[0] if len(titles) == 1 else f"{titles[0]} & {titles[-1]}"
        if len(titles) > 2:
            if titles[0] == major:
                title = f"{major} ({titles[1]} – {titles[-1]})"
            else:
                title = f"{major}: {titles[0]} – {titles[-1]}"
        parts = [f"{u.section_title}\n\n" + "\n\n".join(u.blocks) for u in pending_units]
        raw_items.append((major, title, titles, "\n\n".join(parts)))
        pending_units = []
        pending_words = 0

    for unit in units:
        heading_words = count_words(unit.section_title)
        unit_words = unit.word_count + heading_words

        if unit_words > max_words:
            flush_pending()
            raw_items.extend(_split_large_unit(unit, min_words, target_words, max_words))
            continue

        # Start a fresh chunk if switching major sections once we already meet min_words
        if pending_units and unit.major_section != pending_units[0].major_section and pending_words >= min_words:
            flush_pending()

        if pending_units and (pending_words + unit_words > max_words or (pending_words >= min_words and unit_words >= min_words)):
            flush_pending()

        pending_units.append(unit)
        pending_words += unit_words

    flush_pending()

    # Final pass: merge any remaining short item (< min_words) with neighbor within max_words
    merged: list[tuple[str, str, list[str], str]] = []
    for item in raw_items:
        major, title, subs, body = item
        if merged and count_words(body) < min_words:
            prev_major, prev_title, prev_subs, prev_body = merged[-1]
            combined = f"{prev_body}\n\n{body}"
            if count_words(combined) <= max_words:
                combined_subs = prev_subs + [s for s in subs if s not in prev_subs]
                new_title = prev_title if len(combined_subs) == 1 else f"{combined_subs[0]} – {combined_subs[-1]}"
                merged[-1] = (prev_major, new_title, combined_subs, combined)
                continue
        if merged and count_words(merged[-1][3]) < min_words:
            prev_major, prev_title, prev_subs, prev_body = merged[-1]
            combined = f"{prev_body}\n\n{body}"
            if count_words(combined) <= max_words:
                combined_subs = prev_subs + [s for s in subs if s not in prev_subs]
                new_title = title if len(combined_subs) == 1 else f"{combined_subs[0]} – {combined_subs[-1]}"
                merged[-1] = (major, new_title, combined_subs, combined)
                continue
        merged.append(item)

    return merged


def chunk_blocks(
    blocks: list[DocumentBlock],
    min_words: int = 200,
    target_words: int = 340,
    max_words: int = 500,
) -> list[Chunk]:
    """Convert parsed DocumentBlocks into semantically coherent 200-500 word Chunks."""
    units = _group_into_sections(blocks)
    items = _merge_small_units(units, min_words=min_words, target_words=target_words, max_words=max_words)

    chunks: list[Chunk] = []
    for idx, (major, title, subs, body) in enumerate(items, start=1):
        wc = count_words(body)
        chunk_id = f"chunk_{idx:02d}"
        embedding_text = (
            f"Document: India's Health Transformation (PIB)\n"
            f"Major Section: {major}\n"
            f"Section: {title}\n\n{body}"
        )
        chunks.append(
            Chunk(
                chunk_id=chunk_id,
                major_section=major,
                section_title=title,
                subsections=subs,
                text=body,
                embedding_text=embedding_text,
                word_count=wc,
            )
        )
    return chunks


def save_chunks(chunks: list[Chunk], path: Path = CHUNKS_PATH) -> None:
    """Persist chunks as formatted JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = [asdict(c) for c in chunks]
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def load_chunks(path: Path = CHUNKS_PATH) -> list[Chunk]:
    """Load persisted chunks from JSON."""
    data = json.loads(path.read_text(encoding="utf-8"))
    return [Chunk(**item) for item in data]


def build_chunks_from_blocks(
    blocks: list[DocumentBlock],
    settings: Settings | None = None,
) -> list[Chunk]:
    """Chunk blocks using configured bounds and persist to CHUNKS_PATH."""
    cfg = settings or Settings()
    chunks = chunk_blocks(
        blocks,
        min_words=cfg.min_chunk_words,
        target_words=cfg.target_chunk_words,
        max_words=cfg.max_chunk_words,
    )
    save_chunks(chunks)
    return chunks
