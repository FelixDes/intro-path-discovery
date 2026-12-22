"""Turn a ranked path into a short rationale, draft intro request, and groundedness check."""

from __future__ import annotations

import re
from collections.abc import Mapping

from pydantic import BaseModel, Field

from intropath.llm.client import StructuredLLM
from intropath.models import IntroPath

SYSTEM = """You help a user ask for a warm introduction. You get one introduction path: \
the chain of people from the user to the target and, for every hop, the evidence that the \
two people know each other. Rely only on that evidence and never add facts about people \
that it does not contain. Write in {language}."""

JUDGE_SYSTEM = """You evaluate the quality of an AI-generated introduction explanation and \
draft message against the observed graph evidence. Score from 1 to 5:
- grounding: 5 if every fact, person, company, date, and count is strictly supported by \
the path evidence; 1 if it invents facts.
- helpfulness: 5 if the summary and draft give actionable, realistic context to send.
- tone: 5 if polite, concise, and natural."""

_CYRILLIC_TO_LATIN = str.maketrans(
    {
        "а": "a",
        "б": "b",
        "в": "v",
        "г": "g",
        "д": "d",
        "е": "e",
        "ё": "e",
        "ж": "zh",
        "з": "z",
        "и": "i",
        "й": "y",
        "к": "k",
        "л": "l",
        "м": "m",
        "н": "n",
        "о": "o",
        "п": "p",
        "р": "r",
        "с": "s",
        "т": "t",
        "у": "u",
        "ф": "f",
        "х": "kh",
        "ц": "ts",
        "ч": "ch",
        "ш": "sh",
        "щ": "shch",
        "ъ": "",
        "ы": "y",
        "ь": "",
        "э": "e",
        "ю": "yu",
        "я": "ya",
    }
)

_IGNORE_PROPER_WORDS = {
    "linkedin",
    "you",
    "your",
    "hi",
    "hello",
    "dear",
    "thanks",
    "thank",
    "please",
    "could",
    "would",
    "this",
    "that",
    "the",
    "both",
    "they",
    "she",
    "he",
    "here",
    "based",
    "since",
    "also",
    "because",
    "after",
    "from",
    "with",
    "for",
    "привет",
    "здравствуйте",
    "здравствуй",
    "добрый",
    "уважаемый",
    "уважаемая",
    "коллега",
    "вы",
    "вам",
    "вас",
    "ваш",
    "ваша",
    "ваше",
    "ваши",
    "спасибо",
    "заранее",
    "буду",
    "пожалуйста",
    "подскажите",
    "могли",
    "если",
}

_NUMBER_RE = re.compile(r"\b\d+(?:[.,]\d+)?\b")
_SENTENCE_SPLIT_RE = re.compile(r"(?:^|(?:[.!?]\s+|\n\s*))([^\W\d_][\w]*)", re.UNICODE)
_ACRONYM_RE = re.compile(r"\b[A-ZА-ЯЁ]{2,}\b")
_CAP_WORD_RE = re.compile(r"\b[A-ZА-ЯЁ][a-zа-яёA-ZА-ЯЁ0-9]{2,}\b")


class PathExplanation(BaseModel):
    summary: str = Field(description="One or two sentences: why this chain is likely to work")
    intro_request: str = Field(
        description="A short message the user can send to the first person in the chain"
    )


class GroundednessReport(BaseModel):
    supported_claims: list[str] = Field(default_factory=list)
    unsupported_claims: list[str] = Field(default_factory=list)
    grounded_ratio: float = 1.0
    is_grounded: bool = True


class ExplanationJudgeScore(BaseModel):
    grounding: int = Field(ge=1, le=5)
    helpfulness: int = Field(ge=1, le=5)
    tone: int = Field(ge=1, le=5)
    comment: str = Field(default="")


def describe_path(path: IntroPath, labels: Mapping[str, str]) -> str:
    """Plain-text rendering of a path; the explainer's input and the CLI output."""
    lines = [" -> ".join(labels.get(n, n) for n in path.nodes)]
    for i, hop in enumerate(path.hops, 1):
        evidence = "; ".join(s.evidence for s in hop.signals)
        src, dst = labels.get(hop.src, hop.src), labels.get(hop.dst, hop.dst)
        lines.append(f"{i}. {src} -> {dst} (strength {hop.strength:.2f}): {evidence}")
    lines.append(f"Overall strength: {path.strength:.2f}")
    return "\n".join(lines)


def path_rationale(path: IntroPath, labels: Mapping[str, str]) -> str:
    """Explain the limiting hop using only evidence already attached to the path."""
    weakest = min(path.hops, key=lambda hop: hop.strength)
    evidence = "; ".join(signal.evidence for signal in weakest.signals)
    src, dst = (labels.get(node, node) for node in (weakest.src, weakest.dst))
    return (
        f"Силу пути ограничивает звено {src} → {dst} ({weakest.strength:.2f}). "
        f"Основание — {evidence}."
    )


def explain_path(
    llm: StructuredLLM, path: IntroPath, labels: Mapping[str, str], language: str = "Russian"
) -> PathExplanation:
    return llm.structured(
        SYSTEM.format(language=language),
        describe_path(path, labels),
        PathExplanation,
        task="explain_path",
    )


def _translit(word: str) -> str:
    return word.casefold().translate(_CYRILLIC_TO_LATIN)


_RU_CASE_SUFFIXES = frozenset(
    {
        "ом",
        "ем",
        "ой",
        "ей",
        "ам",
        "ям",
        "ах",
        "ях",
        "ами",
        "ya",
        "yu",
        "om",
        "em",
        "oy",
        "ey",
        "am",
        "yam",
        "ah",
        "yah",
        "ami",
    }
)


def _tokens_match(claim_tok: str, evidence_tokens: set[str]) -> bool:
    c_fold = claim_tok.casefold()
    c_lat = _translit(c_fold)
    if c_fold in evidence_tokens or c_lat in evidence_tokens:
        return True
    is_cyrillic = bool(re.search(r"[а-яё]", c_fold))
    for ev in evidence_tokens:
        ev_lat = _translit(ev)
        for c_var, e_var in ((c_fold, ev), (c_lat, ev_lat)):
            if not is_cyrillic:
                if c_var == e_var or c_var == f"{e_var}s" or f"{c_var}s" == e_var:
                    return True
                continue
            min_len = min(len(c_var), len(e_var))
            len_diff = abs(len(c_var) - len(e_var))
            if min_len == 4 and c_var[:4] == e_var[:4]:
                longer = c_var if len(c_var) > len(e_var) else e_var
                if longer[4:] in _RU_CASE_SUFFIXES:
                    return True
            if min_len == 4 and len_diff <= 1 and c_var[:3] == e_var[:3]:
                return True
            if min_len >= 5 and len_diff <= 2:
                prefix_len = min_len - 1 if min_len == 5 else min_len - 2
                if c_var[:prefix_len] == e_var[:prefix_len]:
                    return True
    return False


def _evidence_corpus(path: IntroPath, labels: Mapping[str, str]) -> tuple[set[str], set[float]]:
    parts = [labels.get(n, n) for n in path.nodes]
    strengths = [path.strength, *(hop.strength for hop in path.hops)]
    for hop in path.hops:
        parts.extend(signal.evidence for signal in hop.signals)
    for val in strengths:
        parts.append(f"{val:.2f}")
        parts.append(f"{round(val * 100)}")
    parts.append(str(len(path.hops)))

    corpus = " ".join(parts)
    words = {tok.casefold() for tok in re.findall(r"[^\W_]+", corpus, re.UNICODE)}
    numbers: set[float] = set()
    for num in _NUMBER_RE.findall(corpus):
        try:
            numbers.add(round(float(num.replace(",", ".")), 6))
        except ValueError:
            continue
    return words, numbers


def verify_explanation(
    explanation: PathExplanation,
    path: IntroPath,
    labels: Mapping[str, str],
) -> GroundednessReport:
    """Lightweight heuristic check of numbers, acronyms, and capitalized entities against evidence.

    Checks sentence-initial Latin proper nouns and all mid-sentence capitalized tokens;
    sentence-initial Cyrillic words are skipped to avoid false positives without morphology.
    """
    evidence_words, evidence_numbers = _evidence_corpus(path, labels)
    text = f"{explanation.summary}\n{explanation.intro_request}"

    sentence_starters: set[tuple[int, str]] = set()
    for m in _SENTENCE_SPLIT_RE.finditer(text):
        sentence_starters.add((m.start(1), m.group(1)))

    claims: list[tuple[str, bool]] = []
    seen_claims: set[str] = set()

    for m in _NUMBER_RE.finditer(text):
        raw = m.group(0)
        try:
            val = round(float(raw.replace(",", ".")), 6)
        except ValueError:
            continue
        if val == 1.0:
            continue
        key = f"num:{val}"
        if key in seen_claims:
            continue
        seen_claims.add(key)
        claims.append((raw, val in evidence_numbers))

    for m in _ACRONYM_RE.finditer(text):
        token = m.group(0)
        if token.casefold() in _IGNORE_PROPER_WORDS:
            continue
        key = f"word:{token.casefold()}"
        if key in seen_claims:
            continue
        seen_claims.add(key)
        claims.append((token, _tokens_match(token, evidence_words)))

    for m in _CAP_WORD_RE.finditer(text):
        token = m.group(0)
        is_starter = (m.start(), token) in sentence_starters
        is_latin = bool(re.fullmatch(r"[A-Za-z0-9]+", token))
        if is_starter and not is_latin:
            continue
        if token.casefold() in _IGNORE_PROPER_WORDS:
            continue
        key = f"word:{token.casefold()}"
        if key in seen_claims:
            continue
        seen_claims.add(key)
        claims.append((token, _tokens_match(token, evidence_words)))

    supported = [c for c, ok in claims if ok]
    unsupported = [c for c, ok in claims if not ok]
    total = len(claims)
    ratio = round(len(supported) / total, 4) if total else 1.0
    return GroundednessReport(
        supported_claims=supported,
        unsupported_claims=unsupported,
        grounded_ratio=ratio,
        is_grounded=not unsupported,
    )


def judge_explanation(
    llm: StructuredLLM,
    explanation: PathExplanation,
    path: IntroPath,
    labels: Mapping[str, str],
) -> ExplanationJudgeScore:
    """Rate explanation grounding, helpfulness, and tone with an LLM judge."""
    payload = (
        f"Path evidence:\n{describe_path(path, labels)}\n\n"
        f"Summary:\n{explanation.summary}\n\n"
        f"Intro request:\n{explanation.intro_request}"
    )
    return llm.structured(JUDGE_SYSTEM, payload, ExplanationJudgeScore, task="judge_explanation")
