"""Routing regressions for successfully parsed PDFs with no text layer."""
import sys
from unittest.mock import Mock

import pytest
from PyPDF2 import PdfWriter

from contextprime.processing.document_parser import PDFParser, ParsedDocument


@pytest.fixture
def empty_pdf(tmp_path, monkeypatch):
    # Exercise the supported PyPDF2 text-parser path without an optional
    # pdfplumber installation affecting which extractor is selected.
    monkeypatch.setitem(sys.modules, "pdfplumber", None)
    path = tmp_path / "no-text.pdf"
    writer = PdfWriter()
    writer.add_blank_page(width=100, height=100)
    with path.open("wb") as file:
        writer.write(file)
    return path


def test_empty_text_uses_ocr_once(empty_pdf, monkeypatch):
    parser = PDFParser(ocr_engine=object())
    result = ParsedDocument("Recovered text", [], {}, {})
    fallback = Mock(return_value=result)
    monkeypatch.setattr(parser, "_parse_with_ocr", fallback)
    assert parser.parse(empty_pdf) is result
    fallback.assert_called_once_with(empty_pdf)


def test_empty_text_when_ocr_disabled_does_not_run_ocr(empty_pdf, monkeypatch):
    parser = PDFParser(ocr_engine=None)
    fallback = Mock()
    monkeypatch.setattr(parser, "_parse_with_ocr", fallback)
    assert parser.parse(empty_pdf).text == ""
    fallback.assert_not_called()


def test_nonempty_text_is_preserved(empty_pdf, monkeypatch):
    parser = PDFParser(ocr_engine=object())
    parsed = ParsedDocument("Extracted text", [], {}, {})
    monkeypatch.setattr(parser, "_parse_with_pypdf2", Mock(return_value=parsed))
    fallback = Mock()
    monkeypatch.setattr(parser, "_parse_with_ocr", fallback)
    assert parser.parse(empty_pdf) is parsed
    fallback.assert_not_called()


def test_ocr_failure_is_not_retried_as_text_parser_failure(empty_pdf, monkeypatch):
    parser = PDFParser(ocr_engine=object())
    fallback = Mock(side_effect=RuntimeError("OCR failed"))
    monkeypatch.setattr(parser, "_parse_with_ocr", fallback)
    with pytest.raises(RuntimeError, match="OCR failed"):
        parser.parse(empty_pdf)
    fallback.assert_called_once_with(empty_pdf)
