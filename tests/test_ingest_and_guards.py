"""Regression tests for text extraction and abstention detection."""

from src.ingest import parse_pib_html
from src.rag import ABSTENTION_MESSAGE, is_abstention


def test_inline_spans_do_not_split_words() -> None:
    html = '<div id="PdfDiv"><p>Fewer than 10 stillbirths <span>p</span><span>er</span> 1,000 births (<strong>JSSK</strong>).</p></div>'
    _, blocks = parse_pib_html(html)
    assert blocks[0].text == "Fewer than 10 stillbirths per 1,000 births (JSSK)."


def test_nested_lists_keep_hierarchy() -> None:
    html = '<div id="PdfDiv"><ul><li>Nursing seats:<ul><li>B.Sc. up 53%</li><li>M.Sc. up 39%</li></ul></li></ul></div>'
    _, blocks = parse_pib_html(html)
    assert blocks[0].text == "- Nursing seats:\n  - B.Sc. up 53%\n  - M.Sc. up 39%"


def test_partial_answer_is_not_an_abstention() -> None:
    assert is_abstention(ABSTENTION_MESSAGE)
    assert is_abstention("")
    assert not is_abstention("Covers Rs. 5 lakh [chunk_02]. " + ABSTENTION_MESSAGE)
