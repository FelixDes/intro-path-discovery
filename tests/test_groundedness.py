"""Tests for automated groundedness verification of LLM explanations."""

from datetime import date

from intropath.explain import PathExplanation, verify_explanation
from intropath.graph.scoring import connection, messages, shared_employer, works_at
from intropath.models import ME, Hop, IntroPath


def _sample_path():
    as_of = date(2026, 12, 7)
    h1 = Hop(
        src=ME,
        dst="anna",
        strength=0.88,
        signals=[connection(date(2022, 5, 1)), messages(26, date(2026, 11, 1), as_of)],
    )
    h2 = Hop(
        src="anna",
        dst="ivan",
        strength=0.60,
        signals=[shared_employer("Acme", 34)],
    )
    h3 = Hop(
        src="ivan",
        dst="target:company",
        strength=0.90,
        signals=[works_at("Acme", "Staff ML Engineer", True)],
    )
    path = IntroPath(hops=[h1, h2, h3], strength=0.48)
    labels = {ME: "You", "anna": "Anna Smirnova", "ivan": "Ivan Petrov", "target:company": "Acme"}
    return path, labels


def test_verify_explanation_passes_grounded_russian_text():
    path, labels = _sample_path()
    expl = PathExplanation(
        summary="Анна и Иван работали в Acme 34 месяца (общая сила 0.48), вы общались с Анной (26 сообщений).",
        intro_request="Привет, Анна! Не могла бы ты познакомить меня с Иваном из Acme?",
    )
    report = verify_explanation(expl, path, labels)
    assert report.is_grounded is True
    assert report.unsupported_claims == []
    assert report.grounded_ratio == 1.0


def test_verify_explanation_catches_hallucinated_org_and_numbers():
    path, labels = _sample_path()
    expl = PathExplanation(
        summary="Анна и Иван учились в Stanford в 2015 году и обменялись 50 сообщениями.",
        intro_request="Привет, Анна! Спроси у Сергея в Google про вакансию.",
    )
    report = verify_explanation(expl, path, labels)
    assert report.is_grounded is False
    assert "Stanford" in report.unsupported_claims
    assert "Google" in report.unsupported_claims
    assert "2015" in report.unsupported_claims
    assert "50" in report.unsupported_claims


def test_verify_explanation_hyphen_translation_and_sentence_start():
    path, labels = _sample_path()
    # Hyphenated "ML-инженером" is grounded by "Staff ML Engineer".
    ok_expl = PathExplanation(
        summary="Иван работает ML-инженером в Acme.",
        intro_request="Анна, передай запрос Ивану.",
    )
    ok_report = verify_explanation(ok_expl, path, labels)
    assert ok_report.is_grounded is True

    # Sentence-initial hallucinated org ("Google ..." / "Stanford ...") is still caught.
    bad_expl = PathExplanation(
        summary="Google был их прошлым местом работы. Maria подтвердила это.",
        intro_request="Привет!",
    )
    bad_report = verify_explanation(bad_expl, path, labels)
    assert bad_report.is_grounded is False
    assert "Google" in bad_report.unsupported_claims
    assert "Maria" in bad_report.unsupported_claims


def test_verify_explanation_newline_float_and_cyrillic_sentence_start():
    path, labels = _sample_path()
    ok_expl = PathExplanation(
        summary="Путь занимает 3 шага, сила звена 0.6.",
        intro_request="Привет, Анна,\nХотел спросить про Ивана в Acme.",
    )
    ok_report = verify_explanation(ok_expl, path, labels)
    assert ok_report.is_grounded is True

    bad_expl = PathExplanation(
        summary="Их общим местом был Сбербанк, а Иванов подтвердил это.",
        intro_request="Привет, Scaled!",
    )
    bad_report = verify_explanation(bad_expl, path, labels)
    assert bad_report.is_grounded is False
    assert "Сбербанк" in bad_report.unsupported_claims
    assert "Иванов" in bad_report.unsupported_claims
    assert "Scaled" in bad_report.unsupported_claims
