"""Streamlit UI: `uv run streamlit run src/intropath/ui/app.py`."""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
import secrets
from datetime import date
from pathlib import Path

import streamlit as st
from pydantic import ValidationError

from intropath.config import Settings
from intropath.enrich.openalex import OpenAlexError, fetch_author_works
from intropath.enrich.profile_extract import MAX_PROFILE_CHARS, extract_profile, read_profile_bytes
from intropath.enrich.wikidata import WikidataError, fetch_board_memberships
from intropath.explain import explain_path, path_rationale, verify_explanation
from intropath.graph.build import publication_key
from intropath.ingest.linkedin import (
    ExportFormatError,
    is_valid_person_id,
    parse_connections,
    parse_messages,
)
from intropath.llm.client import LLMClient, LLMError
from intropath.log import setup_logging
from intropath.models import ME, IntroPath
from intropath.query import parse_query
from intropath.ratelimit import allow_all, get_limiter
from intropath.resolve.orgs import normalize_org, resolve_orgs_with_llm
from intropath.service import Network, parse_profiles

SAMPLE_DIR = Path(__file__).resolve().parents[3] / "data" / "sample"

MAX_UI_CONTACTS = 2_000
MAX_UI_MESSAGE_ROWS = 20_000
MAX_UI_PROFILES = 2_000
MAX_UI_ORGS_FOR_LLM = 200

log = logging.getLogger(__name__)


class _UploadLimitError(ValueError):
    """Uploaded file or dataset exceeds safety limits."""


def _is_access_unlocked(settings: Settings) -> bool:
    return not settings.llm_requires_code or bool(st.session_state.get("llm_unlocked", False))


def _sidebar_access_gate(settings: Settings) -> None:
    """Render access-code gate at the top of the sidebar when configured."""
    if not settings.llm_requires_code:
        return
    if st.session_state.get("llm_unlocked", False):
        st.sidebar.caption("✓ Доступ открыт")
        if st.sidebar.button("Выйти", key="llm_lock_btn", use_container_width=True):
            st.session_state["llm_unlocked"] = False
            st.rerun()
    else:
        entered = st.sidebar.text_input(
            "Код доступа",
            type="password",
            key="llm_code_input",
        )
        if st.sidebar.button("Разблокировать", key="llm_unlock_btn", use_container_width=True):
            sid = st.session_state.setdefault("_auth_sid", secrets.token_hex(8))
            session_limiter = get_limiter(
                f"auth_fail:{sid}", settings.auth_fail_limit, settings.auth_fail_window_s
            )
            global_limit = (
                max(settings.auth_fail_limit * 5, 50) if settings.auth_fail_limit > 0 else 0
            )
            global_limiter = get_limiter(
                "auth_fail_global",
                global_limit,
                settings.auth_fail_window_s,
            )
            if session_limiter.is_limited():
                st.sidebar.error(
                    f"Слишком много неудачных попыток. Повторите через "
                    f"{session_limiter.retry_after_s()} с."
                )
            elif global_limiter.is_limited():
                st.sidebar.error(
                    f"Слишком много неудачных попыток. Повторите через "
                    f"{global_limiter.retry_after_s()} с."
                )
            else:
                expected = (settings.llm_access_code or "").strip()
                if hmac.compare_digest(entered.strip(), expected):
                    st.session_state["llm_unlocked"] = True
                    st.rerun()
                else:
                    session_limiter.record()
                    global_limiter.record()
                    st.sidebar.error("Неверный код доступа.")
    st.sidebar.divider()


@st.cache_resource(scope="session", max_entries=4, show_spinner="Строю граф связей")
def load_network(
    connections: str,
    messages: str | None,
    profiles: str | None,
    extra_profiles: str | None,
    org_aliases_json: str | None = None,
) -> Network:
    today = date.today()

    people, edges = parse_connections(connections)
    if len(people) > MAX_UI_CONTACTS:
        raise _UploadLimitError(
            f"Слишком много контактов: {len(people)} (максимум {MAX_UI_CONTACTS})."
        )

    if messages:
        msg_lines = messages.count("\n") + 1
        if msg_lines > MAX_UI_MESSAGE_ROWS:
            raise _UploadLimitError(
                f"Слишком много строк в messages.csv (максимум {MAX_UI_MESSAGE_ROWS})."
            )
        edges += parse_messages(messages, today, {p.id for p in people})

    enriched = parse_profiles(profiles) if profiles else []
    if len(enriched) > MAX_UI_PROFILES:
        raise _UploadLimitError(
            f"Слишком много профилей: {len(enriched)} (максимум {MAX_UI_PROFILES})."
        )
    if extra_profiles:
        enriched += parse_profiles(extra_profiles)

    org_aliases = json.loads(org_aliases_json) if org_aliases_json else None
    return Network.build(people, edges, enriched, today, org_aliases=org_aliases)


def read_upload(file, max_bytes: int) -> str | None:
    if file is None:
        return None
    raw = file.getvalue()
    if len(raw) > max_bytes:
        limit_mb = max_bytes // (1024 * 1024) or 1
        raise _UploadLimitError(f"Файл «{file.name}» превышает лимит {limit_mb} МБ.")
    return raw.decode("utf-8-sig")


def _render_upload_spec(settings: Settings) -> None:
    """Show format specification, examples, and sample downloads for custom uploads."""
    st.subheader("Формат файлов для загрузки")
    st.markdown(
        f"- Кодировка: `UTF-8` (поддерживается UTF-8 BOM).\n"
        f"- Лимиты: до **{settings.max_upload_mb} МБ** на файл, "
        f"до **{MAX_UI_CONTACTS}** контактов, "
        f"**{MAX_UI_MESSAGE_ROWS}** строк переписки и **{MAX_UI_PROFILES}** профилей.\n"
        "- Экспорт из LinkedIn: `Settings -> Data privacy -> Get a copy of your data`."
    )

    tab_conn, tab_msg, tab_prof = st.tabs(
        [
            "Connections.csv (обязательно)",
            "messages.csv (по желанию)",
            "profiles.json (по желанию)",
        ]
    )

    with tab_conn:
        st.markdown(
            "- Обязательные столбцы: `First Name`, `Last Name`, `URL` "
            "(достаточно одного компонента имени; `URL` должен указывать на "
            "`linkedin.com/in/<slug>` или `/pub/<slug>`, из него извлекается ID контакта).\n"
            "- Необязательные столбцы: `Company`, `Position`, `Connected On` "
            "(формат `DD Mon YYYY`, например `14 Mar 2021`), `Email Address` "
            "и прочие (игнорируются).\n"
            "- Преамбула LinkedIn (`Notes:`) пропускается автоматически; дубликаты по ID, "
            "строки без имени или валидного URL и зарезервированные ID "
            "(`me`, `target:company`) пропускаются."
        )
        st.code(
            "Notes:\n"
            '"Optional LinkedIn export notes."\n\n'
            "First Name,Last Name,URL,Email Address,Company,Position,Connected On\n"
            "Anna,Smirnova,https://www.linkedin.com/in/anna-smirnova-demo,,"
            "Globex,ML Engineer,14 Mar 2021\n"
            "Boris,Ivanov,https://www.linkedin.com/in/boris-ivanov-demo,,"
            "Initech,Backend Developer,02 Sep 2019",
            language="csv",
        )
        st.download_button(
            "Скачать пример Connections.csv",
            data=(SAMPLE_DIR / "Connections.csv").read_bytes(),
            file_name="Connections.csv",
            mime="text/csv",
            key="dl_sample_connections",
        )

    with tab_msg:
        st.markdown(
            "- Обязательные столбцы: `CONVERSATION ID`, `SENDER PROFILE URL`, "
            "`RECIPIENT PROFILE URLS`, `DATE` (префикс `YYYY-MM-DD`, например "
            "`2026-03-17 00:00:00 UTC`).\n"
            "- Используются только количество сообщений и дата последнего контакта; "
            "текст писем (`CONTENT`, `SUBJECT`) не анализируется и не передаётся в LLM.\n"
            "- Владелец определяется автоматически как самый частый участник переписки, "
            "отсутствующий в `Connections.csv`."
        )
        st.code(
            "CONVERSATION ID,CONVERSATION TITLE,FROM,SENDER PROFILE URL,"
            "TO,RECIPIENT PROFILE URLS,DATE,SUBJECT,CONTENT,FOLDER\n"
            "conv-0,,Demo User,https://www.linkedin.com/in/demo-user,"
            "anna-smirnova-demo,https://www.linkedin.com/in/anna-smirnova-demo,"
            "2026-03-17 00:00:00 UTC,,demo message,INBOX\n"
            "conv-0,,anna-smirnova-demo,https://www.linkedin.com/in/anna-smirnova-demo,"
            "Demo User,https://www.linkedin.com/in/demo-user,"
            "2026-03-26 00:00:00 UTC,,demo message,INBOX",
            language="csv",
        )
        st.download_button(
            "Скачать пример messages.csv",
            data=(SAMPLE_DIR / "messages.csv").read_bytes(),
            file_name="messages.csv",
            mime="text/csv",
            key="dl_sample_messages",
        )

    with tab_prof:
        st.markdown(
            "- JSON-массив объектов `Person` (или вывод `intropath extract`). "
            'Обязательные поля каждой записи: `id` (slug профиля LinkedIn или `"me"` '
            "для владельца) и `name`.\n"
            "- Необязательные поля: `linkedin_url`, `headline`, "
            "`positions` (`org`, `title`, `start`, `end` в формате `YYYY-MM-DD` или `null`), "
            "`education` (`school`, `degree`, `start_year`, `end_year`), "
            "`boards` (`org`, `start`, `end`), "
            "`publications` (`work_id`, `title`, `year`, `doi`)."
        )
        st.code(
            "[\n"
            "  {\n"
            '    "id": "anna-smirnova-demo",\n'
            '    "name": "Anna Smirnova",\n'
            '    "headline": "ML Engineer at Globex",\n'
            '    "positions": [\n'
            '      {"org": "Globex", "title": "ML Engineer", "start": "2021-03-01", "end": null}\n'
            "    ],\n"
            '    "education": [\n'
            '      {"school": "ITMO University", "degree": "MSc", '
            '"start_year": 2016, "end_year": 2018}\n'
            "    ],\n"
            '    "boards": [\n'
            '      {"org": "Demo Research Council", "start": "2021-01-01", "end": "2023-06-30"}\n'
            "    ],\n"
            '    "publications": [\n'
            '      {"work_id": "10.5555/demo-graph-2024", '
            '"title": "Graph-Based Research Collaboration", "year": 2024}\n'
            "    ]\n"
            "  }\n"
            "]",
            language="json",
        )
        st.download_button(
            "Скачать пример profiles.json",
            data=(SAMPLE_DIR / "profiles.json").read_bytes(),
            file_name="profiles.json",
            mime="application/json",
            key="dl_sample_profiles",
        )


def sidebar_network(settings: Settings) -> tuple[Network, str, str] | None:
    """Step 1: choose demo data or import a LinkedIn export."""
    st.sidebar.header("1. Контакты")
    source = st.sidebar.radio(
        "Источник",
        ["Демо-данные", "Мой экспорт LinkedIn"],
    )

    if source == "Демо-данные":
        texts = [
            (SAMPLE_DIR / name).read_text("utf-8")
            for name in ("Connections.csv", "messages.csv", "profiles.json")
        ]
    else:
        if not _is_access_unlocked(settings):
            st.info(
                "Для загрузки своего экспорта LinkedIn введите код доступа вверху сайдбара "
                "или выберите демо-данные."
            )
            return None
        st.sidebar.caption(
            "LinkedIn: Settings → Data privacy → Get a copy of your data. "
            f"Лимит: до {settings.max_upload_mb} МБ на файл."
        )
        connections = st.sidebar.file_uploader("Connections.csv (обязательно)", type="csv")
        messages = st.sidebar.file_uploader("messages.csv (по желанию)", type="csv")
        profiles = st.sidebar.file_uploader("Обогащённые профили, JSON (по желанию)", type="json")

        if connections is None:
            st.info("Загрузите Connections.csv из экспорта LinkedIn или выберите демо-данные.")
            _render_upload_spec(settings)
            return None

        max_bytes = max(1, settings.max_upload_mb) * 1024 * 1024
        try:
            texts = [read_upload(f, max_bytes) for f in (connections, messages, profiles)]
        except _UploadLimitError as err:
            st.error(str(err))
            return None
        except UnicodeDecodeError:
            st.error("Сохраните файлы в кодировке UTF-8 и повторите загрузку.")
            return None

    # Keep imports separate for each dataset.
    dataset_id = hashlib.sha256(json.dumps(texts, ensure_ascii=False).encode("utf-8")).hexdigest()[
        :16
    ]
    updates_key = f"profile_updates:{dataset_id}"
    aliases_key = f"org_aliases:{dataset_id}"
    updates = st.session_state.get(updates_key, {})
    aliases = st.session_state.get(aliases_key, {})

    extra = (
        json.dumps(list(updates.values()), ensure_ascii=False, sort_keys=True) if updates else None
    )
    aliases_json = json.dumps(aliases, ensure_ascii=False, sort_keys=True) if aliases else None

    try:
        return load_network(*texts, extra, aliases_json), updates_key, aliases_key
    except (ExportFormatError, _UploadLimitError) as err:
        st.error(str(err))
    except (ValidationError, ValueError):
        st.error("Проверьте JSON профилей, обязательные поля id и name и формат дат.")

    return None


def _merge_profile_update(
    updates_key: str,
    person_id: str,
    fallback_name: str,
    patch: dict,
) -> None:
    """Merge partial enrichment fields without wiping non-empty fields from other stages."""
    store = st.session_state.setdefault(updates_key, {})
    existing = store.get(person_id, {"id": person_id, "name": fallback_name})
    merged = {**existing, **patch}
    for list_field in ("positions", "education", "boards", "publications"):
        if existing.get(list_field) and not patch.get(list_field):
            merged[list_field] = existing[list_field]
    if existing.get("headline") and not patch.get("headline"):
        merged["headline"] = existing["headline"]
    store[person_id] = merged


def sidebar_openalex(net: Network, updates_key: str, settings: Settings) -> None:
    """Step 3: optionally enrich contacts with OpenAlex publications."""
    st.sidebar.divider()
    st.sidebar.header("3. Публикации")

    with st.sidebar.expander("Импорт из OpenAlex", expanded=False):
        if not _is_access_unlocked(settings):
            st.info("Для импорта из OpenAlex введите код доступа вверху сайдбара.")
            return
        st.caption(
            "Найдите научные статьи автора и добавьте подтверждённые совместные публикации в граф."
        )

        people = {p.id: p for p in net.people() if p.id != ME}
        if not people:
            st.info("Сначала загрузите контакты.")
            return

        person_id = st.selectbox(
            "Контакт",
            list(people),
            format_func=lambda key: people[key].name,
            key="openalex_person",
        )

        author_id = st.text_input(
            "OpenAlex Author ID",
            placeholder="Например, A5023888391",
            key="openalex_author_id",
        )
        st.caption("ID автора можно скопировать со страницы его профиля на openalex.org.")

        if st.button(
            "Найти публикации",
            key="openalex_lookup",
            use_container_width=True,
            disabled=not author_id.strip(),
        ):
            # Prevent showing an outdated preview after a failed request.
            st.session_state.pop("openalex_preview", None)
            if limit_err := _consume_external_quota(settings):
                st.error(limit_err)
                return
            try:
                with st.spinner("Ищу публикации в OpenAlex..."):
                    found = fetch_author_works(
                        author_id,
                        settings.openalex_api_key,
                    )

                st.session_state["openalex_preview"] = {
                    "dataset": updates_key,
                    "person": person_id,
                    "input_id": author_id.strip(),
                    "author_id": found.author_id,
                    "author_name": found.author_name,
                    "total": found.total_works,
                    "works": [p.model_dump(mode="json") for p in found.publications],
                }
            except OpenAlexError as exc:
                st.error(str(exc))

        preview = st.session_state.get("openalex_preview")
        if not preview or (
            preview["dataset"] != updates_key
            or preview["person"] != person_id
            or preview["input_id"] != author_id.strip()
        ):
            return

        st.divider()
        st.markdown(f"**Найден автор:** {preview['author_name']}")
        st.caption(f"OpenAlex ID: {preview['author_id']}")
        st.caption(f"Всего публикаций: {preview['total']} · загружено: {len(preview['works'])}")

        for paper in preview["works"][:5]:
            st.write(f"• {paper['title']} ({paper['year'] or 'год неизвестен'})")

        st.warning(
            "Проверьте, что найденный автор — действительно выбранный контакт, а не однофамилец."
        )

        if st.button(
            "Подтвердить и добавить в граф",
            key="openalex_apply",
            type="primary",
            use_container_width=True,
            disabled=not preview["works"],
        ):
            current = people[person_id]

            merged = {
                publication_key(p.doi or p.work_id): p.model_dump(mode="json")
                for p in current.publications
            }
            merged.update(
                {publication_key(p.get("doi") or p["work_id"]): p for p in preview["works"]}
            )

            _merge_profile_update(
                updates_key,
                person_id,
                current.name,
                {"publications": list(merged.values())},
            )
            st.session_state.pop("openalex_preview", None)
            st.rerun()


def sidebar_wikidata(net: Network, updates_key: str, settings: Settings) -> None:
    """Step 4: optional board-membership import, with human confirmation."""
    st.sidebar.divider()
    st.sidebar.header("4. Советы директоров")

    with st.sidebar.expander("Импорт из Wikidata", expanded=False):
        if not _is_access_unlocked(settings):
            st.info("Для импорта из Wikidata введите код доступа вверху сайдбара.")
            return
        st.caption(
            "Найдите сведения об участии контакта в советах директоров. "
            "В граф добавляются только записи с известными датами начала и окончания."
        )

        people = {p.id: p for p in net.people() if p.id != ME}
        if not people:
            st.info("Сначала загрузите контакты.")
            return

        person_id = st.selectbox(
            "Контакт",
            list(people),
            format_func=lambda key: people[key].name,
            key="wikidata_person",
        )
        qid = st.text_input(
            "Wikidata ID человека",
            placeholder="Например, Q42",
            key="wikidata_id",
        )
        st.caption("ID можно найти в профиле человека на wikidata.org.")

        if st.button(
            "Найти советы директоров",
            key="wikidata_lookup",
            use_container_width=True,
            disabled=not qid.strip(),
        ):
            st.session_state.pop("wikidata_preview", None)
            if limit_err := _consume_external_quota(settings):
                st.error(limit_err)
                return
            try:
                with st.spinner("Ищу данные в Wikidata..."):
                    result = fetch_board_memberships(qid)
                st.session_state["wikidata_preview"] = {
                    "dataset": updates_key,
                    "person": person_id,
                    "input_id": qid.strip(),
                    "wikidata_id": result.person_id,
                    "person_name": result.person_name,
                    "boards": [
                        {
                            "org": b.org_name,
                            "org_id": b.org_id,
                            "start": b.start.isoformat() if b.start else None,
                            "end": b.end.isoformat() if b.end else None,
                            "usable": b.has_verified_interval,
                        }
                        for b in result.memberships
                    ],
                }
            except WikidataError as exc:
                st.error(str(exc))

        preview = st.session_state.get("wikidata_preview")
        if not preview or (
            preview["dataset"] != updates_key
            or preview["person"] != person_id
            or preview["input_id"] != qid.strip()
        ):
            return

        st.divider()
        st.markdown(f"**Найден человек:** {preview['person_name']}")
        st.caption(f"Wikidata ID: {preview['wikidata_id']}")

        boards = preview["boards"]
        usable = [b for b in boards if b["usable"]]
        st.caption(f"Записей о членстве: {len(boards)} · с обеими датами: {len(usable)}")

        if not boards:
            st.info("В Wikidata не нашлось записей со свойством board member (P3320).")
            return

        for b in boards[:10]:
            start = b["start"] or "дата неизвестна"
            end = b["end"] or "дата неизвестна"
            mark = "✅" if b["usable"] else "⚠️"
            st.markdown(
                f"{mark} [{b['org']}](https://www.wikidata.org/wiki/{b['org_id']})"
                f" · {start} — {end}"
            )
        if len(boards) > 10:
            st.caption("Показаны первые 10 организаций.")

        st.warning(
            "Проверьте, что карточка Wikidata принадлежит выбранному контакту. "
            "Неполные даты не позволяют надёжно подтвердить пересечение сроков."
        )
        if not usable:
            st.info("Нет записей с полным периодом для добавления в граф.")
            return

        if st.button(
            "Подтвердить и добавить в граф",
            key="wikidata_apply",
            type="primary",
            use_container_width=True,
        ):
            current = people[person_id]
            merged = {
                (
                    normalize_org(b.org),
                    b.start.isoformat() if b.start else None,
                    b.end.isoformat() if b.end else None,
                ): b.model_dump(mode="json")
                for b in current.boards
            }
            for b in usable:
                key = (normalize_org(b["org"]), b["start"], b["end"])
                merged[key] = {
                    "org": b["org"],
                    "start": b["start"],
                    "end": b["end"],
                }

            _merge_profile_update(
                updates_key,
                person_id,
                current.name,
                {"boards": list(merged.values())},
            )
            st.session_state.pop("wikidata_preview", None)
            st.rerun()


def _llm_lock_reason(settings: Settings) -> str | None:
    """Return a lock/limit explanation, or None when LLM calls are allowed."""
    if not settings.llm_enabled:
        return "Задайте INTROPATH_LLM_MODEL в .env для работы LLM-функций."
    if not _is_access_unlocked(settings):
        return "Введите код доступа вверху сайдбара."
    used = int(st.session_state.get("llm_calls_used", 0))
    if settings.llm_session_limit > 0 and used >= settings.llm_session_limit:
        return f"Достигнут лимит LLM-запросов для этой сессии ({settings.llm_session_limit})."
    for name, limit, window, label in (
        ("llm_min", settings.llm_rate_limit_per_min, 60.0, "в минуту"),
        ("llm_hour", settings.llm_rate_limit_per_hour, 3600.0, "в час"),
    ):
        limiter = get_limiter(name, limit, window)
        if limiter.is_limited():
            return (
                f"Превышен общий лимит LLM-запросов {label}. "
                f"Повторите через {limiter.retry_after_s()} с."
            )
    return None


def _reserve_llm_call(settings: Settings) -> str | None:
    """Atomically reserve one process-wide and per-session LLM slot before calling the API."""
    min_lim = get_limiter("llm_min", settings.llm_rate_limit_per_min, 60.0)
    hour_lim = get_limiter("llm_hour", settings.llm_rate_limit_per_hour, 3600.0)
    blocked = allow_all((min_lim, hour_lim))
    if blocked is not None:
        label = "в минуту" if blocked is min_lim else "в час"
        return (
            f"Превышен общий лимит LLM-запросов {label}. "
            f"Повторите через {blocked.retry_after_s()} с."
        )
    st.session_state["llm_calls_used"] = int(st.session_state.get("llm_calls_used", 0)) + 1
    return None


def _consume_external_quota(settings: Settings) -> str | None:
    limiter = get_limiter("external_api", settings.external_rate_limit_per_min, 60.0)
    if not limiter.allow():
        return (
            f"Превышен лимит запросов к внешним API. Повторите через {limiter.retry_after_s()} с."
        )
    return None


def render_path(rank: int, path: IntroPath, labels: dict[str, str], settings: Settings) -> None:
    with st.container(border=True):
        chain = " → ".join(labels.get(n, n) for n in path.nodes)
        st.markdown(f"**#{rank}** · сила **{path.strength:.2f}**  \n{chain}")
        st.progress(min(path.strength, 1.0))

        for hop in path.hops:
            src = labels.get(hop.src, hop.src)
            dst = labels.get(hop.dst, hop.dst)
            signals = "; ".join(s.evidence for s in hop.signals)
            st.markdown(f"- {src} → {dst} ({hop.strength:.2f}): {signals}")

        st.caption(path_rationale(path, labels))
        if not settings.llm_enabled:
            return

        lock_reason = _llm_lock_reason(settings)

        # Keep the explanation across reruns.
        key = (
            "explain:"
            + hashlib.sha256(
                (path.model_dump_json() + json.dumps([labels.get(n) for n in path.nodes])).encode()
            ).hexdigest()
        )
        if lock_reason:
            st.caption(lock_reason)
        else:
            st.caption("Кнопка отправит имена и сигналы этого пути настроенной модели.")
            if st.button("Объяснить и написать запрос", key=f"btn-{key}"):
                if limit_err := _reserve_llm_call(settings):
                    st.error(limit_err)
                else:
                    try:
                        with st.spinner("Спрашиваю LLM"):
                            st.session_state[key] = explain_path(LLMClient(settings), path, labels)
                        st.rerun()
                    except LLMError as err:
                        log.warning("LLM explanation failed")
                        st.error(f"LLM недоступна: {err}")

        if result := st.session_state.get(key):
            st.write(result.summary)
            st.text_area(
                "Черновик сообщения",
                result.intro_request,
                key=f"draft-{key}",
            )
            report = verify_explanation(result, path, labels)
            if report.is_grounded:
                st.caption("✓ Факты и числа проверены по сигналам пути")
            else:
                st.warning(
                    "Неподтверждённые детали в тексте: " + ", ".join(report.unsupported_claims)
                )


def sidebar_llm_tools(
    net: Network,
    updates_key: str,
    aliases_key: str,
    settings: Settings,
) -> None:
    """Step 5: extract profiles from PDF/text and resolve organization aliases via LLM."""
    st.sidebar.divider()
    st.sidebar.header("5. Профили и алиасы (LLM)")
    lock_reason = _llm_lock_reason(settings)
    used = int(st.session_state.get("llm_calls_used", 0))
    if settings.llm_enabled and _is_access_unlocked(settings) and settings.llm_session_limit > 0:
        st.sidebar.caption(f"LLM-запросов в сессии: {used}/{settings.llm_session_limit}")

    with st.sidebar.expander("Извлечь профиль (текст / PDF → LLM)", expanded=False):
        target_id = ""
        if lock_reason:
            st.info(lock_reason)
        else:
            st.caption(
                "Загрузите PDF профиля LinkedIn, резюме или вставьте текст, чтобы добавить опыт "
                "работы, образование и советы директоров."
            )
            people = {p.id: p for p in net.people() if p.id != ME}
            target_choices = ["(новый контакт)", *list(people)]
            selected = st.selectbox(
                "Контакт в графе",
                target_choices,
                format_func=lambda key: key if key == "(новый контакт)" else people[key].name,
                key="extract_target_choice",
            )
            custom_id = ""
            if selected == "(новый контакт)":
                custom_id = st.text_input(
                    "ID контакта (slug)",
                    placeholder="Например, jane-doe",
                    key="extract_custom_id",
                )
            target_id = custom_id.strip() if selected == "(новый контакт)" else selected
            invalid_id = (
                selected == "(новый контакт)"
                and bool(custom_id.strip())
                and not (is_valid_person_id(target_id))
            )
            if invalid_id:
                st.error(
                    "Некорректный ID контакта "
                    "(нельзя использовать 'me', 'target:company' или пробелы)."
                )

            uploaded_profile = st.file_uploader(
                "Файл профиля (PDF, TXT, MD)",
                type=["pdf", "txt", "md"],
                key="extract_profile_file",
            )
            pasted_text = st.text_area(
                "Или вставьте текст профиля",
                height=120,
                key="extract_profile_text",
            )

            if st.button(
                "Извлечь профиль",
                key="extract_profile_btn",
                use_container_width=True,
                disabled=(not target_id or invalid_id),
            ):
                st.session_state.pop("profile_extract_preview", None)
                if uploaded_profile is None and not pasted_text.strip():
                    st.warning("Загрузите файл профиля или вставьте текст.")
                else:
                    try:
                        max_bytes = max(1, settings.max_upload_mb) * 1024 * 1024
                        if uploaded_profile is not None:
                            raw_text = read_profile_bytes(
                                uploaded_profile.name,
                                uploaded_profile.getvalue(),
                                max_bytes=max_bytes,
                            )
                        else:
                            raw_text = pasted_text.strip()
                            if len(raw_text) > MAX_PROFILE_CHARS:
                                raise ValueError(
                                    f"Текст профиля слишком длинный "
                                    f"(максимум {MAX_PROFILE_CHARS} символов)."
                                )
                        if limit_err := _reserve_llm_call(settings):
                            st.error(limit_err)
                        else:
                            with st.spinner("Извлекаю структуру профиля..."):
                                extracted = extract_profile(
                                    LLMClient(settings), raw_text, target_id
                                )
                            st.session_state["profile_extract_preview"] = {
                                "dataset": updates_key,
                                "target_id": target_id,
                                "person": extracted.model_dump(mode="json"),
                            }
                            st.rerun()
                    except (UnicodeDecodeError, ValueError, LLMError) as err:
                        st.error(str(err))

        preview = st.session_state.get("profile_extract_preview")
        if (
            _is_access_unlocked(settings)
            and preview
            and preview["dataset"] == updates_key
            and (lock_reason or preview.get("target_id") == target_id)
        ):
            person_data = preview["person"]
            st.divider()
            st.markdown(f"**{person_data['name']}** (`{person_data['id']}`)")
            st.caption(
                f"Мест работы: {len(person_data.get('positions', []))} · "
                f"вузов: {len(person_data.get('education', []))} · "
                f"советов: {len(person_data.get('boards', []))}"
            )
            if st.button(
                "Добавить профиль в граф",
                key="extract_profile_apply",
                type="primary",
                use_container_width=True,
            ):
                _merge_profile_update(
                    updates_key,
                    person_data["id"],
                    person_data["name"],
                    person_data,
                )
                st.session_state.pop("profile_extract_preview", None)
                st.rerun()

    with st.sidebar.expander("Склейка алиасов организаций (LLM)", expanded=False):
        raw_orgs = net.unique_orgs()
        active_aliases = st.session_state.get(aliases_key, {})
        orgs_for_llm = raw_orgs[:MAX_UI_ORGS_FOR_LLM]
        st.caption(
            f"Найдено уникальных названий: {len(raw_orgs)}. "
            f"Склеенных алиасов: {len(active_aliases)}."
        )
        if len(raw_orgs) > MAX_UI_ORGS_FOR_LLM:
            st.caption(f"За один запуск обрабатываются первые {MAX_UI_ORGS_FOR_LLM} названий.")
        if lock_reason:
            st.info(lock_reason)
        else:
            if st.button(
                "Склеить алиасы организаций (LLM)",
                key="resolve_orgs_btn",
                use_container_width=True,
                disabled=len(orgs_for_llm) < 2,
            ):
                if limit_err := _reserve_llm_call(settings):
                    st.error(limit_err)
                else:
                    try:
                        with st.spinner("Сопоставляю названия организаций..."):
                            resolved = resolve_orgs_with_llm(
                                LLMClient(settings), orgs_for_llm, chunk_size=MAX_UI_ORGS_FOR_LLM
                            )
                        st.session_state[aliases_key] = resolved
                        st.rerun()
                    except LLMError as err:
                        st.error(str(err))
        if (
            active_aliases
            and _is_access_unlocked(settings)
            and st.button(
                "Сбросить алиасы",
                key="reset_orgs_btn",
                use_container_width=True,
            )
        ):
            st.session_state.pop(aliases_key, None)
            st.rerun()


def main() -> None:
    settings = Settings()
    setup_logging(settings.log_level)
    st.set_page_config(
        page_title="Intro-Path Discovery",
        layout="wide",
    )
    st.title("Intro-Path Discovery")
    st.caption("Через кого из ваших контактов познакомиться с нужным человеком или компанией.")

    # Access gate at the top of the sidebar when configured.
    _sidebar_access_gate(settings)

    # 1. Contacts
    loaded = sidebar_network(settings)
    if loaded is None:
        return
    net, updates_key, aliases_key = loaded

    # 2. Target: all target controls stay together.
    st.sidebar.divider()
    st.sidebar.header("2. Цель знакомства")
    kind = st.sidebar.radio("Кого ищем", ["Компания", "Человек", "Свободный запрос (LLM)"])
    k = st.sidebar.slider("Сколько путей показать", 1, 10, 5)

    company: str | None = None
    person_id: str | None = None
    include_former = True
    role_filter: str | None = None
    free_query = ""

    if kind == "Компания":
        company = st.sidebar.selectbox(
            "Компания",
            net.companies(),
            index=None,
            accept_new_options=True,
            placeholder="Выберите или введите название",
        )
        include_former = st.sidebar.checkbox("Включать бывших сотрудников", value=True)
        role_filter = (
            st.sidebar.text_input(
                "Фильтр по роли/команде (необязательно)",
                placeholder="Например, ML или CTO",
            ).strip()
            or None
        )
    elif kind == "Человек":
        people = {p.id: p for p in net.people() if p.id != ME}
        person_id = st.sidebar.selectbox(
            "Человек",
            list(people),
            index=None,
            format_func=lambda pid: f"{people[pid].name} ({people[pid].headline or '-'})",
            placeholder="Выберите человека",
        )
    else:
        free_query = st.sidebar.text_input(
            "Запрос в свободной форме",
            placeholder="Например: бэкенд-разработчик из Globex",
            key="free_query_input",
        )
        st.sidebar.caption("Кнопка отправит запрос, список компаний и имена контактов в LLM.")
        if st.sidebar.button(
            "Найти (LLM)",
            key="free_query_btn",
            use_container_width=True,
            disabled=(not free_query.strip() or not _is_access_unlocked(settings)),
        ):
            st.session_state["submitted_free_query"] = free_query.strip()

    # 3. Publications: outside the target branches, rendered exactly once.
    sidebar_openalex(net, updates_key, settings)

    # 4. Board memberships: separate from the target settings.
    sidebar_wikidata(net, updates_key, settings)

    # 5. LLM profile extraction & org resolution.
    sidebar_llm_tools(net, updates_key, aliases_key, settings)

    # Search and results
    if kind == "Компания":
        if not company:
            st.info("Укажите целевую компанию слева.")
            return
        paths = net.paths_to_company(
            company, k=k, include_former=include_former, role_filter=role_filter
        )
        labels = net.labels(company=company)
    elif kind == "Человек":
        if not person_id:
            st.info("Выберите человека слева.")
            return
        paths = net.paths_to_person(person_id, k=k)
        labels = net.labels()
    else:
        submitted_query = str(st.session_state.get("submitted_free_query", "")).strip()
        query_cache_key = (
            "parsed_query:"
            + hashlib.sha256(
                json.dumps(
                    [submitted_query, net.companies(), [p.id for p in net.people()]],
                    ensure_ascii=False,
                ).encode("utf-8")
            ).hexdigest()
            if submitted_query
            else ""
        )
        has_cached = (
            _is_access_unlocked(settings)
            and bool(query_cache_key)
            and query_cache_key in st.session_state
        )
        if not has_cached:
            lock_reason = _llm_lock_reason(settings)
            if lock_reason:
                st.info(lock_reason)
                return
            if not submitted_query:
                st.info('Введите запрос в свободной форме слева и нажмите "Найти (LLM)".')
                return
            if limit_err := _reserve_llm_call(settings):
                st.error(limit_err)
                return
            try:
                known_people = [(p.id, p.name) for p in net.people() if p.id != ME]
                with st.spinner("Разбираю запрос через LLM..."):
                    st.session_state[query_cache_key] = parse_query(
                        LLMClient(settings), submitted_query, net.companies(), known_people
                    )
                st.rerun()
            except LLMError as err:
                st.error(f"LLM недоступна: {err}")
                return

        parsed = st.session_state[query_cache_key]
        st.caption(
            f"Распознано: тип={parsed.kind}, цель={parsed.target or '—'}, "
            f"роль={parsed.role_filter or '—'}, бывшие={'да' if parsed.include_former else 'нет'}"
        )
        if parsed.kind == "company" and parsed.target:
            paths = net.paths_to_company(
                parsed.target,
                k=k,
                include_former=parsed.include_former,
                role_filter=parsed.role_filter,
            )
            labels = net.labels(company=parsed.target)
        elif parsed.kind == "person" and parsed.target:
            paths = net.paths_to_person(parsed.target, k=k)
            labels = net.labels()
        else:
            st.warning("Не удалось определить целевого человека или компанию из запроса.")
            return

    if not paths:
        st.warning(
            "Путей не найдено. Добавьте обогащённые профили: "
            "без истории мест работы и учёбы граф знает "
            "только ваши прямые контакты."
        )

    for rank, path in enumerate(paths, 1):
        render_path(rank, path, labels, settings)


if __name__ == "__main__":
    main()
