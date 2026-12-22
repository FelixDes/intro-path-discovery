"""Smoke and security-gate tests of the Streamlit app on the demo data."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from intropath import ratelimit

APP = Path(__file__).resolve().parents[1] / "src" / "intropath" / "ui" / "app.py"


@pytest.fixture(autouse=True)
def _reset_rate_limiters():
    ratelimit.reset_all()
    yield
    ratelimit.reset_all()


def test_app_shows_paths_for_demo_company():
    app = AppTest.from_file(str(APP), default_timeout=30).run()
    assert not app.exception

    app.sidebar.selectbox[0].select("Acme").run()

    assert not app.exception
    assert any("Ivan Petrov" in md.value for md in app.markdown)


def test_minimal_upload_and_person_query(monkeypatch):
    monkeypatch.setenv("INTROPATH_LLM_ACCESS_CODE", "")
    app = AppTest.from_file(str(APP)).run()
    app.sidebar.radio[0].set_value("Мой экспорт LinkedIn").run()
    uploader = app.sidebar.file_uploader[0]
    uploader.upload(
        "Connections.csv",
        b"First Name,Last Name,URL\nDemo,One,https://www.linkedin.com/in/demo-one",
        "text/csv",
    ).run()
    app.sidebar.radio[1].set_value("Человек").run()
    app.sidebar.selectbox[0].set_value("demo-one").run()
    assert not app.exception
    assert any("You → Demo One" in md.value for md in app.markdown)
    assert any("LinkedIn connection" in md.value for md in app.markdown)
    assert any("Силу пути" in c.value and "LinkedIn connection" in c.value for c in app.caption)


def test_invalid_upload_shows_encoding_error(monkeypatch):
    monkeypatch.setenv("INTROPATH_LLM_ACCESS_CODE", "")
    app = AppTest.from_file(str(APP)).run()
    app.sidebar.radio[0].set_value("Мой экспорт LinkedIn").run()
    app.sidebar.file_uploader[0].upload("Connections.csv", bytes([255]), "text/csv").run()
    assert not app.exception
    assert any("UTF-8" in error.value for error in app.error)


def test_upload_size_limit_rejects_large_file(monkeypatch):
    monkeypatch.setenv("INTROPATH_LLM_ACCESS_CODE", "")
    monkeypatch.setenv("INTROPATH_MAX_UPLOAD_MB", "1")
    app = AppTest.from_file(str(APP)).run()
    app.sidebar.radio[0].set_value("Мой экспорт LinkedIn").run()
    oversized = b"First Name,Last Name,URL\n" + b"a" * (1024 * 1024 + 10)
    app.sidebar.file_uploader[0].upload("Connections.csv", oversized, "text/csv").run()
    assert not app.exception
    assert any("превышает лимит" in error.value for error in app.error)


def test_company_former_filter_and_freeform_mode_without_llm(monkeypatch):
    monkeypatch.setenv("INTROPATH_LLM_MODEL", "")
    monkeypatch.setenv("INTROPATH_LLM_ACCESS_CODE", "")
    app = AppTest.from_file(str(APP), default_timeout=30).run()
    app.sidebar.selectbox[0].select("Acme").run()
    assert any("Anna Smirnova" in md.value for md in app.markdown)

    # Uncheck "Включать бывших сотрудников" -> Anna (former at Acme) should drop out.
    app.sidebar.checkbox[0].uncheck().run()
    assert not app.exception
    assert any("Ivan Petrov" in md.value for md in app.markdown)
    assert not any("Anna Smirnova → Acme" in md.value for md in app.markdown)

    # Switch to free-form query mode without LLM configured -> friendly info message.
    app.sidebar.radio[1].set_value("Свободный запрос (LLM)").run()
    assert not app.exception
    assert any("INTROPATH_LLM_MODEL" in info.value for info in app.info)


def test_access_code_gates_uploads_external_apis_and_llm_without_byok(monkeypatch):
    monkeypatch.setenv("INTROPATH_LLM_MODEL", "demo-model")
    monkeypatch.setenv("INTROPATH_LLM_ACCESS_CODE", "secret123")
    monkeypatch.setenv("INTROPATH_LLM_SESSION_LIMIT", "20")

    app = AppTest.from_file(str(APP), default_timeout=30).run()
    assert not app.exception
    # BYOK must be completely removed.
    assert not any(w.key == "user_llm_api_key" for w in app.sidebar.text_input)

    # Demo graph search works immediately without entering any access code.
    app.sidebar.selectbox[0].select("Acme").run()
    assert any("Ivan Petrov" in md.value for md in app.markdown)

    # OpenAlex and Wikidata lookups are gated behind the access code.
    assert not app.sidebar.file_uploader
    assert any(
        "OpenAlex" in info.value and "код доступа" in info.value for info in app.sidebar.info
    )
    assert any(
        "Wikidata" in info.value and "код доступа" in info.value for info in app.sidebar.info
    )

    # Custom LinkedIn CSV upload is gated behind the access code.
    app.sidebar.radio[0].set_value("Мой экспорт LinkedIn").run()
    assert not app.sidebar.file_uploader
    assert any(
        "экспорта LinkedIn" in info.value and "код доступа" in info.value for info in app.info
    )

    # Free-form LLM mode is gated too.
    app.sidebar.radio[0].set_value("Демо-данные").run()
    app.sidebar.radio[1].set_value("Свободный запрос (LLM)").run()
    assert any("код доступа" in info.value for info in app.info)

    code_input = next(w for w in app.sidebar.text_input if w.key == "llm_code_input")
    unlock_btn = next(b for b in app.sidebar.button if b.key == "llm_unlock_btn")
    code_input.set_value("wrong").run()
    unlock_btn.click().run()
    assert any("Неверный код доступа" in err.value for err in app.sidebar.error)

    code_input = next(w for w in app.sidebar.text_input if w.key == "llm_code_input")
    unlock_btn = next(b for b in app.sidebar.button if b.key == "llm_unlock_btn")
    code_input.set_value("secret123").run()
    unlock_btn.click().run()
    assert not app.exception
    assert any("Доступ открыт" in c.value for c in app.sidebar.caption)
    assert any("Найти (LLM)" in info.value for info in app.info)
    assert any(b.key == "free_query_btn" for b in app.sidebar.button)


def test_access_code_bruteforce_rate_limit(monkeypatch):
    monkeypatch.setenv("INTROPATH_LLM_MODEL", "demo-model")
    monkeypatch.setenv("INTROPATH_LLM_ACCESS_CODE", "secret123")
    monkeypatch.setenv("INTROPATH_AUTH_FAIL_LIMIT", "2")
    monkeypatch.setenv("INTROPATH_AUTH_FAIL_WINDOW_S", "300")

    app = AppTest.from_file(str(APP), default_timeout=30).run()
    for _ in range(2):
        next(w for w in app.sidebar.text_input if w.key == "llm_code_input").set_value("bad").run()
        next(b for b in app.sidebar.button if b.key == "llm_unlock_btn").click().run()

    # Even the valid code is temporarily blocked after exceeding failed attempts in this session.
    next(w for w in app.sidebar.text_input if w.key == "llm_code_input").set_value(
        "secret123"
    ).run()
    next(b for b in app.sidebar.button if b.key == "llm_unlock_btn").click().run()
    assert any("Слишком много неудачных попыток" in err.value for err in app.sidebar.error)
    assert not any("Доступ открыт" in c.value for c in app.sidebar.caption)

    # A different browser session can still unlock normally.
    fresh = AppTest.from_file(str(APP), default_timeout=30).run()
    next(w for w in fresh.sidebar.text_input if w.key == "llm_code_input").set_value(
        "secret123"
    ).run()
    next(b for b in fresh.sidebar.button if b.key == "llm_unlock_btn").click().run()
    assert any("Доступ открыт" in c.value for c in fresh.sidebar.caption)


def test_llm_session_limit_blocks_when_exhausted(monkeypatch):
    monkeypatch.setenv("INTROPATH_LLM_MODEL", "demo-model")
    monkeypatch.setenv("INTROPATH_LLM_ACCESS_CODE", "")
    monkeypatch.setenv("INTROPATH_LLM_SESSION_LIMIT", "1")

    app = AppTest.from_file(str(APP), default_timeout=30).run()
    app.session_state["llm_calls_used"] = 1
    app.sidebar.radio[1].set_value("Свободный запрос (LLM)").run()
    assert not app.exception
    assert any("лимит" in info.value for info in app.info)


def test_global_llm_rate_limit_blocks_across_sessions(monkeypatch):
    monkeypatch.setenv("INTROPATH_LLM_MODEL", "demo-model")
    monkeypatch.setenv("INTROPATH_LLM_ACCESS_CODE", "")
    monkeypatch.setenv("INTROPATH_LLM_RATE_LIMIT_PER_MIN", "1")
    ratelimit.get_limiter("llm_min", 1, 60.0).record()

    # A brand-new session (simulating F5) is still blocked by the process-wide limiter.
    app = AppTest.from_file(str(APP), default_timeout=30).run()
    app.sidebar.radio[1].set_value("Свободный запрос (LLM)").run()
    assert not app.exception
    assert any("общий лимит LLM-запросов" in info.value for info in app.info)


def test_custom_upload_empty_state_shows_file_spec(monkeypatch):
    monkeypatch.setenv("INTROPATH_LLM_ACCESS_CODE", "")
    app = AppTest.from_file(str(APP), default_timeout=30).run()
    app.sidebar.radio[0].set_value("Мой экспорт LinkedIn").run()
    assert not app.exception
    assert any("Connections.csv" in info.value for info in app.info)
    assert any("Формат файлов для загрузки" in sh.value for sh in app.subheader)
    md_text = "\n".join(md.value for md in app.markdown)
    assert "First Name" in md_text
    assert "CONVERSATION ID" in md_text
    assert "positions" in md_text
    assert len(app.code) == 3


def test_cached_llm_results_and_reset_remain_visible_after_limit(monkeypatch):
    import hashlib
    import json

    from intropath.query import ParsedQuery

    monkeypatch.setenv("INTROPATH_LLM_MODEL", "demo-model")
    monkeypatch.setenv("INTROPATH_LLM_ACCESS_CODE", "")
    monkeypatch.setenv("INTROPATH_LLM_SESSION_LIMIT", "1")

    app = AppTest.from_file(str(APP), default_timeout=30).run()
    app.session_state["llm_calls_used"] = 1

    # Seed dataset-scoped preview and aliases before exhausting UI state.
    app.sidebar.radio[1].set_value("Свободный запрос (LLM)").run()
    sample_dir = Path(__file__).resolve().parents[1] / "data" / "sample"
    texts = [
        (sample_dir / name).read_text("utf-8")
        for name in ("Connections.csv", "messages.csv", "profiles.json")
    ]
    dataset_id = hashlib.sha256(json.dumps(texts, ensure_ascii=False).encode("utf-8")).hexdigest()[
        :16
    ]
    updates_key = f"profile_updates:{dataset_id}"
    aliases_key = f"org_aliases:{dataset_id}"

    # Pre-populate cached free-form query result (simulating the final 1/1 LLM call).
    from intropath.service import Network

    net = Network.from_export(sample_dir, sample_dir / "profiles.json")
    submitted = "только текущие ML инженеры в Acme"
    qkey = (
        "parsed_query:"
        + hashlib.sha256(
            json.dumps(
                [submitted, net.companies(), [p.id for p in net.people()]],
                ensure_ascii=False,
            ).encode("utf-8")
        ).hexdigest()
    )
    app.session_state["submitted_free_query"] = submitted
    app.session_state[qkey] = ParsedQuery(
        kind="company", target="Acme", role_filter="ML", include_former=False
    )
    app.session_state["profile_extract_preview"] = {
        "dataset": updates_key,
        "target_id": "qa-last",
        "person": {"id": "qa-last", "name": "Last User", "positions": []},
    }
    app.session_state[aliases_key] = {"acme inc": "acme"}

    app.run()
    assert not app.exception
    assert any("Распознано:" in c.value for c in app.caption)
    assert any("Ivan Petrov" in md.value for md in app.markdown)
    assert any(b.key == "extract_profile_apply" for b in app.sidebar.button)
    assert any(b.key == "reset_orgs_btn" for b in app.sidebar.button)


def test_reserved_id_in_profiles_json_shows_error(monkeypatch):
    monkeypatch.setenv("INTROPATH_LLM_ACCESS_CODE", "")
    app = AppTest.from_file(str(APP), default_timeout=30).run()
    app.sidebar.radio[0].set_value("Мой экспорт LinkedIn").run()
    app.sidebar.file_uploader[0].upload(
        "Connections.csv",
        b"First Name,Last Name,URL\nDemo,One,https://www.linkedin.com/in/demo-one\n",
        "text/csv",
    ).run()
    app.sidebar.file_uploader[2].upload(
        "profiles.json",
        b'[{"id": "target:company", "name": "Evil"}]',
        "application/json",
    ).run()
    assert not app.exception
    assert any("id и name" in err.value or "JSON" in err.value for err in app.error)
