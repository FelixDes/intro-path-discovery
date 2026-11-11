"""Streamlit UI: `uv run streamlit run src/intropath/ui/app.py`."""

from __future__ import annotations

import logging
from datetime import date
from pathlib import Path

import streamlit as st
from pydantic import ValidationError

from intropath.config import Settings
from intropath.explain import explain_path
from intropath.ingest.linkedin import ExportFormatError, parse_connections, parse_messages
from intropath.llm.client import LLMClient, LLMError
from intropath.log import setup_logging
from intropath.models import ME, IntroPath
from intropath.service import Network, parse_profiles

SAMPLE_DIR = Path(__file__).resolve().parents[3] / "data" / "sample"

log = logging.getLogger(__name__)
settings = Settings()
setup_logging(settings.log_level)


@st.cache_resource(show_spinner="Строю граф связей")
def load_network(connections: str, messages: str | None, profiles: str | None) -> Network:
    today = date.today()
    people, edges = parse_connections(connections)
    if messages:
        edges += parse_messages(messages, today)
    return Network.build(people, edges, parse_profiles(profiles) if profiles else [], today)


def read_upload(file) -> str | None:
    return file.getvalue().decode("utf-8-sig") if file is not None else None


def sidebar_network() -> Network | None:
    st.sidebar.header("1. Контакты")
    source = st.sidebar.radio("Источник", ["Демо-данные", "Мой экспорт LinkedIn"])
    if source == "Демо-данные":
        texts = [
            (SAMPLE_DIR / name).read_text("utf-8")
            for name in ("Connections.csv", "messages.csv", "profiles.json")
        ]
    else:
        st.sidebar.caption(
            "LinkedIn: Settings -> Data privacy -> Get a copy of your data. "
            "Файлы лежат в скачанном архиве."
        )
        connections = st.sidebar.file_uploader("Connections.csv (обязательно)", type="csv")
        messages = st.sidebar.file_uploader("messages.csv (по желанию)", type="csv")
        profiles = st.sidebar.file_uploader("Обогащённые профили, JSON (по желанию)", type="json")
        if connections is None:
            st.info("Загрузите Connections.csv из экспорта LinkedIn или выберите демо-данные.")
            return None
        texts = [read_upload(connections), read_upload(messages), read_upload(profiles)]
    try:
        return load_network(*texts)
    except ExportFormatError:
        st.error("Файл не похож на Connections.csv или messages.csv из экспорта LinkedIn.")
    except (ValidationError, ValueError) as err:
        log.exception("failed to load network")
        st.error(f"Не удалось прочитать файлы: {err}")
    return None


def render_path(rank: int, path: IntroPath, labels: dict[str, str]) -> None:
    with st.container(border=True):
        chain = " → ".join(labels.get(n, n) for n in path.nodes)
        st.markdown(f"**#{rank}** · сила **{path.strength:.2f}**  \n{chain}")
        st.progress(min(path.strength, 1.0))
        for hop in path.hops:
            src, dst = labels.get(hop.src, hop.src), labels.get(hop.dst, hop.dst)
            signals = "; ".join(s.evidence for s in hop.signals)
            st.markdown(f"- {src} → {dst} ({hop.strength:.2f}): {signals}")
        if not settings.llm_enabled:
            return
        # Keep the answer across reruns (editing the draft reruns the script).
        key = "explain:" + "/".join(path.nodes)
        if st.button("Объяснить и написать запрос", key=f"btn-{key}"):
            try:
                with st.spinner("Спрашиваю LLM"):
                    st.session_state[key] = explain_path(LLMClient(settings), path, labels)
            except LLMError as err:
                log.exception("explain failed")
                st.error(f"LLM недоступна: {err}")
        if result := st.session_state.get(key):
            st.write(result.summary)
            st.text_area("Черновик сообщения", result.intro_request, key=f"draft-{key}")


def main() -> None:
    st.set_page_config(page_title="Intro-Path Discovery", layout="wide")
    st.title("Intro-Path Discovery")
    st.caption("Через кого из ваших контактов познакомиться с нужным человеком или компанией.")

    net = sidebar_network()
    if net is None:
        return

    st.sidebar.header("2. Цель")
    kind = st.sidebar.radio("Кого ищем", ["Компания", "Человек"])
    k = st.sidebar.slider("Сколько путей показать", 1, 10, 5)

    if kind == "Компания":
        company = st.sidebar.selectbox(
            "Компания",
            net.companies(),
            index=None,
            accept_new_options=True,
            placeholder="Выберите или введите название",
        )
        if not company:
            st.info("Укажите целевую компанию слева.")
            return
        paths, labels = net.paths_to_company(company, k=k), net.labels(company=company)
    else:
        people = {p.id: p for p in net.people() if p.id != ME}
        person_id = st.sidebar.selectbox(
            "Человек",
            list(people),
            index=None,
            format_func=lambda pid: f"{people[pid].name} ({people[pid].headline or '-'})",
        )
        if not person_id:
            st.info("Выберите человека слева.")
            return
        paths, labels = net.paths_to_person(person_id, k=k), net.labels()

    if not paths:
        st.warning(
            "Путей не найдено. Добавьте обогащённые профили: без истории мест работы и учёбы "
            "граф знает только ваши прямые контакты."
        )
    for rank, path in enumerate(paths, 1):
        render_path(rank, path, labels)


main()
