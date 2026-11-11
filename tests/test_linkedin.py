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
    assert profile_id("https://www.linkedin.com/in/Jane-Doe-1a2b/") == "jane-doe-1a2b"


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
