"""Organization name normalization.

Rule-based baseline. "Yandex", "ООО Яндекс" and "Yandex Cloud" still end up as different
keys: the planned LLM resolver (see report/checkpoint-1.md) maps such variants to one
canonical organization and is evaluated against this baseline.
"""

from __future__ import annotations

import re

_LEGAL_FORMS = re.compile(
    r"\b(llc|inc|ltd|gmbh|corp|corporation|co|plc|ооо|оао|зао|пао|ао)\b\.?", re.IGNORECASE
)
_NON_WORD = re.compile(r"[^\w]+")


def normalize_org(name: str) -> str:
    key = _LEGAL_FORMS.sub(" ", name.casefold())
    return _NON_WORD.sub(" ", key).strip()
