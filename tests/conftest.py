from datetime import date
from pathlib import Path

import pytest

from intropath.service import Network

SAMPLE_DIR = Path(__file__).resolve().parents[1] / "data" / "sample"
AS_OF = date(2026, 11, 1)


@pytest.fixture(scope="session")
def sample_network() -> Network:
    return Network.from_export(SAMPLE_DIR, SAMPLE_DIR / "profiles.json", as_of=AS_OF)
