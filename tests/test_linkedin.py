from datetime import date

import pytest

from intropath.ingest.linkedin import (
    ExportFormatError,
    parse_connections,
    parse_messages,
    profile_id,
)
from intropath.models import ME, SignalType

CONNECTIONS = """Notes:
"When exporting your connection data, you may notice that some of the email addresses are missing."

First Name,Last Name,URL,Email Address,Company,Position,Connected On
Jane,Doe,https://www.linkedin.com/in/Jane-Doe-1a2b/,,Acme,CTO,05 Nov 2024
No,Url,,,Acme,CEO,05 Nov 2024
Sam,Lee,https://www.linkedin.com/in/sam-lee,,,,
"""

MESSAGES = """CONVERSATION ID,CONVERSATION TITLE,FROM,SENDER PROFILE URL,TO,RECIPIENT PROFILE URLS,DATE,SUBJECT,CONTENT,FOLDER
c1,,Me,https://www.linkedin.com/in/me,Jane,https://www.linkedin.com/in/jane-doe-1a2b,2026-01-10 10:00:00 UTC,,hi,INBOX
c1,,Jane,https://www.linkedin.com/in/jane-doe-1a2b,Me,https://www.linkedin.com/in/me,2026-03-02 09:00:00 UTC,,hello,INBOX
c2,,Me,https://www.linkedin.com/in/me,Sam,https://www.linkedin.com/in/sam-lee,2025-05-01 12:00:00 UTC,,ping,INBOX
"""


def test_profile_id_normalizes_url():
    assert profile_id("https://www.linkedin.com/in/") == ""
    assert profile_id("not a URL") == ""
    assert profile_id("foo") == ""
    assert profile_id("evil.com/in/foo") == ""
    assert profile_id("https://www.linkedin.com/in/Jane-Doe-1a2b/") == "jane-doe-1a2b"
    assert profile_id("https://www.linkedin.com/in/jane-doe/en") == "jane-doe"
    assert profile_id("www.linkedin.com/in/jane-doe/ru/") == "jane-doe"
    assert profile_id("https://www.linkedin.com/in/%D0%B8%D0%B2%D0%B0%D0%BD/") == "иван"


def test_parse_connections_skips_notes_and_bad_rows():
    people, edges = parse_connections(CONNECTIONS)

    assert [p.id for p in people] == ["jane-doe-1a2b", "sam-lee"]
    jane = people[0]
    assert jane.positions[0].org == "Acme" and jane.positions[0].is_current
    assert people[1].positions == []
    assert all(e.a == ME and e.signal.type == SignalType.CONNECTION for e in edges)
    assert "2024-11" in edges[0].signal.evidence


def test_parse_connections_rejects_other_files():
    with pytest.raises(ExportFormatError):
        parse_connections("Name,Value\nfoo,bar\n")


def test_parse_messages_counts_per_counterpart_and_skips_owner():
    edges = {e.b: e.signal for e in parse_messages(MESSAGES, as_of=date(2026, 4, 1))}

    assert set(edges) == {"jane-doe-1a2b", "sam-lee"}
    assert edges["jane-doe-1a2b"].evidence.startswith("2 LinkedIn messages, last one 2026-03")
    # More and fresher messages give a stronger signal.
    assert edges["jane-doe-1a2b"].weight > edges["sam-lee"].weight


def test_minimal_csv_first_valid_row_wins_and_adds_one_signal():
    data = (
        "\ufeffURL,Last Name,First Name,Connected On\n"
        "https://www.linkedin.com/in/A/?trk=export, One , Demo ,\n"
        "https://www.linkedin.com/in/a,Two,Other,01 Nov 2024\n"
    )
    people, edges = parse_connections(data)
    assert [(p.id, p.name, p.positions, p.headline) for p in people] == [
        ("a", "Demo One", [], None)
    ]
    assert len(edges) == 1
    assert edges[0].signal.weight == 0.3


@pytest.mark.parametrize(
    "data, message",
    [
        ("First Name,Last Name\nDemo,One\n", "URL"),
        ('First Name,Last Name,URL\n"unclosed', "кавычки"),
        ("First Name,Last Name,URL\nDemo,One,\n", "нет контактов"),
    ],
)
def test_bad_csv_has_actionable_error(data, message):
    with pytest.raises(ExportFormatError, match=message):
        parse_connections(data)


def test_empty_csv_with_valid_header():
    assert parse_connections("First Name,Last Name,URL\n") == ([], [])


def test_one_conversation_uses_contacts_to_disambiguate_owner():
    pair = "\n".join(MESSAGES.splitlines()[:3])
    assert parse_messages(pair, date(2026, 12, 7)) == []
    result = parse_messages(pair, date(2026, 12, 7), {"jane-doe-1a2b"})
    assert [edge.b for edge in result] == ["jane-doe-1a2b"]


def test_parse_connections_handles_multiline_quoted_preamble():
    data = (
        '"Notes:\nFirst line\nSecond line"\n\n'
        "First Name,Last Name,URL\n"
        "Jane,Doe,https://www.linkedin.com/in/jane-doe\n"
    )
    people, _ = parse_connections(data)
    assert [p.id for p in people] == ["jane-doe"]


def test_parse_messages_skips_reserved_counterpart_ids():
    data = (
        "CONVERSATION ID,SENDER PROFILE URL,RECIPIENT PROFILE URLS,DATE\n"
        "c1,https://www.linkedin.com/in/owner,https://www.linkedin.com/in/me,2026-01-01\n"
        "c2,https://www.linkedin.com/in/owner,https://www.linkedin.com/in/target:company,2026-01-01\n"
        "c3,https://www.linkedin.com/in/owner,https://www.linkedin.com/in/alice,2026-01-01\n"
    )
    edges = parse_messages(data, date(2026, 12, 7), {"alice"})
    assert [e.b for e in edges] == ["alice"]
