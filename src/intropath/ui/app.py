"""Streamlit UI: `uv run streamlit run src/intropath/ui/app.py`."""

from __future__ import annotations

import hashlib
import json
import logging
from datetime import date
from pathlib import Path

import streamlit as st
from pydantic import ValidationError

from intropath.config import Settings
from intropath.enrich.openalex import OpenAlexError, fetch_author_works
from intropath.enrich.wikidata import WikidataError, fetch_board_memberships
from intropath.explain import explain_path
from intropath.graph.build import publication_key
from intropath.ingest.linkedin import ExportFormatError, parse_connections, parse_messages
from intropath.llm.client import LLMClient, LLMError
from intropath.log import setup_logging
from intropath.models import ME, IntroPath
from intropath.resolve.orgs import normalize_org
from intropath.service import Network, parse_profiles


SAMPLE_DIR = Path(__file__).resolve().parents[3] / "data" / "sample"

log = logging.getLogger(__name__)
settings = Settings()
setup_logging(settings.log_level)


@st.cache_resource(show_spinner="Строю граф связей")
def load_network(
    connections: str,
    messages: str | None,
    profiles: str | None,
    openalex_profiles: str | None,
) -> Network:
    today = date.today()

    people, edges = parse_connections(connections)

    if messages:
        edges += parse_messages(messages, today)

    enriched = parse_profiles(profiles) if profiles else []
    if openalex_profiles:
        enriched += parse_profiles(openalex_profiles)

    return Network.build(people, edges, enriched, today)


def read_upload(file) -> str | None:
    return file.getvalue().decode("utf-8-sig") if file is not None else None


def sidebar_network() -> tuple[Network, str] | None:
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
        st.sidebar.caption(
            "LinkedIn: Settings → Data privacy → Get a copy of your data. "
            "Файлы лежат в скачанном архиве."
        )
        connections = st.sidebar.file_uploader(
            "Connections.csv (обязательно)", type="csv"
        )
        messages = st.sidebar.file_uploader(
            "messages.csv (по желанию)", type="csv"
        )
        profiles = st.sidebar.file_uploader(
            "Обогащённые профили, JSON (по желанию)", type="json"
        )

        if connections is None:
            st.info(
                "Загрузите Connections.csv из экспорта LinkedIn "
                "или выберите демо-данные."
            )
            return None

        texts = [
            read_upload(connections),
            read_upload(messages),
            read_upload(profiles),
        ]

    # Keep imports separate for each dataset.
    dataset_id = hashlib.sha256(
        json.dumps(texts, ensure_ascii=False).encode("utf-8")
    ).hexdigest()[:16]
    updates_key = f"openalex_updates:{dataset_id}"
    updates = st.session_state.get(updates_key, {})

    extra = (
        json.dumps(list(updates.values()), ensure_ascii=False, sort_keys=True)
        if updates
        else None
    )

    try:
        return load_network(*texts, extra), updates_key
    except ExportFormatError:
        st.error(
            "Файл не похож на Connections.csv или messages.csv "
            "из экспорта LinkedIn."
        )
    except (ValidationError, ValueError) as err:
        log.exception("failed to load network")
        st.error(f"Не удалось прочитать файлы: {err}")

    return None


def sidebar_openalex(net: Network, updates_key: str) -> None:
    """Step 3: optionally enrich contacts with OpenAlex publications."""
    st.sidebar.divider()
    st.sidebar.header("3. Публикации")

    with st.sidebar.expander("Импорт из OpenAlex", expanded=False):
        st.caption(
            "Найдите научные статьи автора и добавьте "
            "подтверждённые совместные публикации в граф."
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
        st.caption(
            "ID автора можно скопировать со страницы его профиля "
            "на openalex.org."
        )

        if st.button(
            "Найти публикации",
            key="openalex_lookup",
            use_container_width=True,
            disabled=not author_id.strip(),
        ):
            # Prevent showing an outdated preview after a failed request.
            st.session_state.pop("openalex_preview", None)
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
                    "works": [
                        p.model_dump(mode="json")
                        for p in found.publications
                    ],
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
        st.caption(
            f"Всего публикаций: {preview['total']} · "
            f"загружено: {len(preview['works'])}"
        )

        for paper in preview["works"][:5]:
            st.write(
                f"• {paper['title']} "
                f"({paper['year'] or 'год неизвестен'})"
            )

        st.warning(
            "Проверьте, что найденный автор — действительно "
            "выбранный контакт, а не однофамилец."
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
                {
                    publication_key(p.get("doi") or p["work_id"]): p
                    for p in preview["works"]
                }
            )

            # Preserve earlier Wikidata imports for this contact.
            entry = st.session_state.setdefault(updates_key, {}).setdefault(
                person_id, {"id": current.id, "name": current.name}
            )
            entry["publications"] = list(merged.values())
            st.session_state.pop("openalex_preview", None)
            st.rerun()


def sidebar_wikidata(net: Network, updates_key: str) -> None:
    """Step 4: optional board-membership import, with human confirmation."""
    st.sidebar.divider()
    st.sidebar.header("4. Советы директоров")

    with st.sidebar.expander("Импорт из Wikidata", expanded=False):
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
        st.caption(
            f"Записей о членстве: {len(boards)} · "
            f"с обеими датами: {len(usable)}"
        )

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
                (normalize_org(b.org), b.start.isoformat() if b.start else None,
                 b.end.isoformat() if b.end else None): b.model_dump(mode="json")
                for b in current.boards
            }
            for b in usable:
                key = (normalize_org(b["org"]), b["start"], b["end"])
                merged[key] = {
                    "org": b["org"],
                    "start": b["start"],
                    "end": b["end"],
                }

            # Do not overwrite existing OpenAlex publications for this person.
            entry = st.session_state.setdefault(updates_key, {}).setdefault(
                person_id, {"id": current.id, "name": current.name}
            )
            entry["boards"] = list(merged.values())
            st.session_state.pop("wikidata_preview", None)
            st.rerun()


def render_path(rank: int, path: IntroPath, labels: dict[str, str]) -> None:
    with st.container(border=True):
        chain = " → ".join(labels.get(n, n) for n in path.nodes)
        st.markdown(f"**#{rank}** · сила **{path.strength:.2f}**  \n{chain}")
        st.progress(min(path.strength, 1.0))

        for hop in path.hops:
            src = labels.get(hop.src, hop.src)
            dst = labels.get(hop.dst, hop.dst)
            signals = "; ".join(s.evidence for s in hop.signals)
            st.markdown(f"- {src} → {dst} ({hop.strength:.2f}): {signals}")

        if not settings.llm_enabled:
            return

        # Keep the explanation across reruns.
        key = "explain:" + "/".join(path.nodes)
        if st.button("Объяснить и написать запрос", key=f"btn-{key}"):
            try:
                with st.spinner("Спрашиваю LLM"):
                    st.session_state[key] = explain_path(
                        LLMClient(settings), path, labels
                    )
            except LLMError as err:
                log.exception("explain failed")
                st.error(f"LLM недоступна: {err}")

        if result := st.session_state.get(key):
            st.write(result.summary)
            st.text_area(
                "Черновик сообщения",
                result.intro_request,
                key=f"draft-{key}",
            )


def main() -> None:
    st.set_page_config(
        page_title="Intro-Path Discovery",
        layout="wide",
    )
    st.title("Intro-Path Discovery")
    st.caption(
        "Через кого из ваших контактов познакомиться "
        "с нужным человеком или компанией."
    )

    # 1. Contacts
    loaded = sidebar_network()
    if loaded is None:
        return
    net, updates_key = loaded

    # 2. Target: all target controls stay together.
    st.sidebar.divider()
    st.sidebar.header("2. Цель знакомства")
    kind = st.sidebar.radio("Кого ищем", ["Компания", "Человек"])
    k = st.sidebar.slider("Сколько путей показать", 1, 10, 5)

    company: str | None = None
    person_id: str | None = None

    if kind == "Компания":
        company = st.sidebar.selectbox(
            "Компания",
            net.companies(),
            index=None,
            accept_new_options=True,
            placeholder="Выберите или введите название",
        )
    else:
        people = {p.id: p for p in net.people() if p.id != ME}
        person_id = st.sidebar.selectbox(
            "Человек",
            list(people),
            index=None,
            format_func=lambda pid: (
                f"{people[pid].name} ({people[pid].headline or '-'})"
            ),
            placeholder="Выберите человека",
        )

    # 3. Publications: outside the target branches, rendered exactly once.
    sidebar_openalex(net, updates_key)

    # 4. Board memberships: separate from the target settings.
    sidebar_wikidata(net, updates_key)

    # Search and results
    if kind == "Компания":
        if not company:
            st.info("Укажите целевую компанию слева.")
            return
        paths = net.paths_to_company(company, k=k)
        labels = net.labels(company=company)
    else:
        if not person_id:
            st.info("Выберите человека слева.")
            return
        paths = net.paths_to_person(person_id, k=k)
        labels = net.labels()

    if not paths:
        st.warning(
            "Путей не найдено. Добавьте обогащённые профили: "
            "без истории мест работы и учёбы граф знает "
            "только ваши прямые контакты."
        )

    for rank, path in enumerate(paths, 1):
        render_path(rank, path, labels)


if __name__ == "__main__":
    main()
