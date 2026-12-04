"""Unit tests for PIB ingestion and structure-aware 200-500 word chunking."""

from pathlib import Path

from src.chunker import chunk_blocks, count_words
from src.ingest import DocumentBlock, parse_pib_html


def test_chunk_blocks_enforces_word_bounds() -> None:
    blocks = [
        DocumentBlock(kind="heading", text="Major Topic A", is_major_heading=True),
        DocumentBlock(kind="heading", text="Short Sub A1", is_major_heading=False),
        DocumentBlock(kind="para", text=" ".join(["alpha"] * 90) + "."),
        DocumentBlock(kind="heading", text="Short Sub A2", is_major_heading=False),
        DocumentBlock(kind="para", text=" ".join(["beta"] * 130) + "."),
        DocumentBlock(kind="heading", text="Major Topic B", is_major_heading=True),
        DocumentBlock(kind="para", text=" ".join(["gamma"] * 320) + "."),
        DocumentBlock(kind="para", text=" ".join(["delta"] * 320) + "."),
        DocumentBlock(kind="heading", text="Short Tail C", is_major_heading=True),
        DocumentBlock(kind="para", text=" ".join(["omega"] * 80) + "."),
    ]

    chunks = chunk_blocks(blocks, min_words=200, target_words=340, max_words=500)
    assert len(chunks) >= 3
    for chunk in chunks:
        assert 200 <= chunk.word_count <= 500, (
            f"{chunk.chunk_id} out of bounds: {chunk.word_count} words"
        )
        assert chunk.word_count == count_words(chunk.text)
        assert chunk.section_title in chunk.embedding_text


def test_parse_pib_html_strips_references_footer() -> None:
    sample_html = """
    <html><body>
      <div id="PdfDiv">
        <p><strong>Towards Universal Health Coverage</strong></p>
        <p>India strengthened primary healthcare across rural and urban centres.</p>
        <p><strong>References</strong></p>
        <ul><li>https://example.com/should-be-excluded</li></ul>
        <p>(Release ID: 2269699)</p>
      </div>
    </body></html>
    """
    meta, blocks = parse_pib_html(sample_html)
    assert meta["release_id"] == "2269699"
    texts = [b.text for b in blocks]
    assert "Towards Universal Health Coverage" in texts
    assert not any("should-be-excluded" in t for t in texts)


def test_real_cached_pib_chunks_if_present() -> None:
    chunks_file = Path(__file__).resolve().parent.parent / "data" / "processed" / "chunks.json"
    if not chunks_file.exists():
        return
    import json

    data = json.loads(chunks_file.read_text(encoding="utf-8"))
    assert len(data) >= 10
    for item in data:
        assert 200 <= item["word_count"] <= 500, (
            f"{item['chunk_id']} ({item['section_title']}) has {item['word_count']} words"
        )
