"""Download and extract structured text from the PIB India's Health Transformation page."""

from __future__ import annotations

import copy
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import requests
from bs4 import BeautifulSoup, NavigableString, Tag

from src.config import CLEAN_TEXT_PATH, PIB_URL, RAW_HTML_PATH

BlockKind = Literal["heading", "para", "list"]

MAJOR_HEADINGS = {
    "Towards Universal Health Coverage",
    "Ayushman Bharat: Universal Health Coverage for Every Citizen",
    "National Health Mission: Targeting Myriad Ailments and Diseases",
    "Reaching People Where They Are: Digital and Last-Mile Health Services",
    "Transforming Healthcare Delivery Through Artificial Intelligence",
    "Medical Education and Workforce",
    "Alternative Healthcare",
    "Towards a Viksit Bharat 2047",
}

STOP_HEADINGS = {
    "References",
    "PIB Research",
    "Click here to see PDF",
}


@dataclass(frozen=True)
class DocumentBlock:
    """A normalized content block extracted from the PIB HTML."""

    kind: BlockKind
    text: str
    is_major_heading: bool = False


def normalize_whitespace(text: str) -> str:
    """Collapse irregular HTML whitespace and normalize punctuation spacing."""
    text = text.replace("\xa0", " ")
    text = re.sub(r"[ \t\r\n]+", " ", text)
    return text.strip()


def element_text(tag: Tag) -> str:
    """Text of an element without inserting spaces between inline <span>/<strong> runs."""
    parts: list[str] = []
    for node in tag.descendants:
        if isinstance(node, Tag):
            if node.name == "br":
                parts.append(" ")
        elif type(node) is NavigableString:
            parts.append(str(node))
    return normalize_whitespace("".join(parts))


def render_list(tag: Tag, depth: int = 0) -> list[str]:
    """Render a <ul>/<ol> as bullet lines, keeping nested items indented under their parent."""
    lines: list[str] = []
    for li in tag.find_all("li", recursive=False):
        clone = copy.copy(li)
        for nested in clone.find_all(["ul", "ol"]):
            nested.decompose()
        own = element_text(clone)
        if own:
            lines.append(f"{'  ' * depth}- {own}")
        child_depth = depth + 1 if own else depth
        for nested in li.find_all(["ul", "ol"]):
            if nested.find_parent("li") is li:
                lines.extend(render_list(nested, child_depth))
    return lines


def fetch_pib_html(
    url: str = PIB_URL,
    output_path: Path = RAW_HTML_PATH,
    use_cache: bool = False,
    timeout: int = 25,
) -> Path:
    """Fetch the PIB press release HTML and persist it locally."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if use_cache and output_path.exists():
        return output_path

    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/130.0.0.0 Safari/537.36"
        ),
        "Accept-Language": "en-US,en;q=0.9",
    }
    response = requests.get(url, headers=headers, timeout=timeout)
    response.raise_for_status()
    response.encoding = response.apparent_encoding or "utf-8"
    output_path.write_text(response.text, encoding="utf-8")
    return output_path


def _is_heading_paragraph(tag: Tag, text: str) -> bool:
    """Identify PIB section/subsection headings styled as bold <p> or <h*> tags."""
    if tag.name in {"h1", "h2", "h3", "h4"}:
        return True
    words = text.split()
    if not words or len(words) > 20 or text.endswith("."):
        return False
    bold_parts = [
        element_text(b)
        for b in tag.find_all(["strong", "b"])
    ]
    bold_text = " ".join(part for part in bold_parts if part)
    if not bold_text:
        return False
    return (len(bold_text) / max(len(text), 1)) >= 0.85


def parse_pib_html(html: str) -> tuple[dict[str, str], list[DocumentBlock]]:
    """Extract document metadata and clean ordered blocks from PIB HTML."""
    soup = BeautifulSoup(html, "lxml")
    container = soup.select_one("#PdfDiv") or soup.select_one(
        ".innner-page-main-about-us-content-right-part"
    )
    if container is None:
        raise ValueError("Could not locate PIB content container (#PdfDiv) in HTML.")

    raw_header_text = normalize_whitespace(container.get_text(" ", strip=True))
    posted_match = re.search(
        r"Posted On:\s*([0-9]{2}\s+[A-Z]{3}\s+[0-9]{4}\s+[0-9]{1,2}:[0-9]{2}[AP]M\s+by\s+PIB\s+\w+)",
        raw_header_text,
    )
    release_match = re.search(r"Release ID:\s*(\d+)", raw_header_text)
    metadata = {
        "title": "India's Health Transformation",
        "source": "Press Information Bureau (PIB)",
        "url": PIB_URL,
        "posted_on": posted_match.group(1) if posted_match else "06 JUN 2026 12:29PM by PIB Delhi",
        "release_id": release_match.group(1) if release_match else "2269699",
    }

    blocks: list[DocumentBlock] = []
    for tag in container.find_all(["h1", "h2", "h3", "h4", "p", "ul", "ol"]):
        if tag.find_parent(["p", "ul", "ol"]):
            continue

        if tag.name in {"ul", "ol"}:
            lines = render_list(tag)
            if not lines:
                continue
            list_text = "\n".join(lines)
            blocks.append(DocumentBlock(kind="list", text=list_text))
            continue

        text = element_text(tag)
        if not text:
            continue

        if text in STOP_HEADINGS or text.startswith("(Release ID:"):
            break

        if _is_heading_paragraph(tag, text):
            blocks.append(
                DocumentBlock(
                    kind="heading",
                    text=text,
                    is_major_heading=(text in MAJOR_HEADINGS),
                )
            )
        else:
            blocks.append(DocumentBlock(kind="para", text=text))

    if not blocks:
        raise ValueError("Parsed 0 content blocks from PIB HTML.")
    return metadata, blocks


def blocks_to_clean_text(metadata: dict[str, str], blocks: list[DocumentBlock]) -> str:
    """Render structured blocks into clean readable Markdown-like text."""
    lines = [
        f"# {metadata['title']}",
        f"Source: {metadata['source']} | {metadata['posted_on']} | Release ID: {metadata['release_id']}",
        f"URL: {metadata['url']}",
        "",
    ]
    for block in blocks:
        if block.kind == "heading":
            prefix = "##" if block.is_major_heading else "###"
            lines.append(f"\n{prefix} {block.text}\n")
        else:
            lines.append(block.text)
            lines.append("")
    return "\n".join(lines).strip() + "\n"


def run_ingest(use_cache: bool = False) -> tuple[dict[str, str], list[DocumentBlock]]:
    """Fetch, parse, and save clean PIB document text."""
    html_path = fetch_pib_html(use_cache=use_cache)
    html = html_path.read_text(encoding="utf-8")
    metadata, blocks = parse_pib_html(html)

    CLEAN_TEXT_PATH.parent.mkdir(parents=True, exist_ok=True)
    CLEAN_TEXT_PATH.write_text(blocks_to_clean_text(metadata, blocks), encoding="utf-8")
    return metadata, blocks
