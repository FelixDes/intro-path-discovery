"""Turn a ranked path into a short rationale and a draft introduction request."""

from __future__ import annotations

from collections.abc import Mapping

from pydantic import BaseModel, Field

from intropath.llm.client import StructuredLLM
from intropath.models import IntroPath

SYSTEM = """You help a user ask for a warm introduction. You get one introduction path: \
the chain of people from the user to the target and, for every hop, the evidence that the \
two people know each other. Rely only on that evidence and never add facts about people \
that it does not contain. Write in {language}."""


class PathExplanation(BaseModel):
    summary: str = Field(description="One or two sentences: why this chain is likely to work")
    intro_request: str = Field(
        description="A short message the user can send to the first person in the chain"
    )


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
