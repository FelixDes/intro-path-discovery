"""Tests for PDF/text profile reading and board extraction."""

import pytest

from intropath.enrich.profile_extract import (
    ExtractedBoard,
    ExtractedProfile,
    extract_profile,
    read_profile_bytes,
)


def _minimal_pdf(text: str) -> bytes:
    """Build a valid single-page PDF containing plain ASCII text."""
    stream = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET".encode("ascii")
    objects = [
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
        b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n",
        b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
        b"/Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>\nendobj\n",
        b"4 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n",
        f"5 0 obj\n<< /Length {len(stream)} >>\nstream\n".encode("ascii")
        + stream
        + b"\nendstream\nendobj\n",
    ]
    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for obj in objects:
        offsets.append(len(out))
        out.extend(obj)
    xref_pos = len(out)
    out.extend(f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode("ascii"))
    for off in offsets:
        out.extend(f"{off:010d} 00000 n \n".encode("ascii"))
    out.extend(
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode(
            "ascii"
        )
    )
    return bytes(out)


def test_read_profile_bytes_pdf_and_txt():
    pdf_bytes = _minimal_pdf("Jane Doe CTO at Acme")
    assert "Jane Doe CTO at Acme" in read_profile_bytes("profile.pdf", pdf_bytes)
    assert read_profile_bytes("cv.txt", b"\xef\xbb\xbfHello CV") == "Hello CV"

    with pytest.raises(ValueError):
        read_profile_bytes("broken.pdf", b"not-a-pdf")
    with pytest.raises(ValueError):
        read_profile_bytes("empty.txt", b"   ")


def test_extract_profile_maps_boards():
    class FakeLLM:
        def structured(self, system, user, schema, *, task):
            return ExtractedProfile(
                name="Elena Vance",
                positions=[],
                education=[],
                boards=[ExtractedBoard(org="VectorCloud", start="2022-01", end=None)],
            )

    person = extract_profile(FakeLLM(), "Board at VectorCloud", "elena-vance")
    assert len(person.boards) == 1
    assert person.boards[0].org == "VectorCloud"
    assert person.boards[0].start.isoformat() == "2022-01-01"
    assert person.boards[0].end is None


def test_read_profile_bytes_enforces_size_page_and_char_limits():
    pdf_bytes = _minimal_pdf("Jane Doe CTO at Acme")
    with pytest.raises(ValueError, match="слишком большой"):
        read_profile_bytes("big.txt", b"x" * 100, max_bytes=10)
    with pytest.raises(ValueError, match="слишком много страниц"):
        read_profile_bytes("many.pdf", pdf_bytes, max_pages=0)
    with pytest.raises(ValueError, match="слишком длинный"):
        read_profile_bytes("long.txt", b"abcdef", max_chars=3)


def test_parse_month_accepts_full_iso_date():
    from datetime import date

    from intropath.enrich.profile_extract import parse_month

    assert parse_month("2021-05-01") == date(2021, 5, 1)
    assert parse_month("2021-05") == date(2021, 5, 1)
    assert parse_month("2021") == date(2021, 1, 1)
    assert parse_month("not-a-date") is None


def test_read_profile_bytes_handles_pypdf_dependency_error(monkeypatch):
    from pypdf.errors import DependencyError

    from intropath.enrich import profile_extract

    def raise_dep(_stream):
        raise DependencyError("cryptography is required")

    monkeypatch.setattr(profile_extract, "PdfReader", raise_dep)
    with pytest.raises(ValueError, match="PDF"):
        read_profile_bytes("encrypted.pdf", b"%PDF-1.4 dummy")
