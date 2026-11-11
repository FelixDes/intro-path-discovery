"""Smoke test of the Streamlit app on the demo data."""

from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parents[1] / "src" / "intropath" / "ui" / "app.py"


def test_app_shows_paths_for_demo_company():
    app = AppTest.from_file(str(APP), default_timeout=30).run()
    assert not app.exception

    app.sidebar.selectbox[0].select("Acme").run()

    assert not app.exception
    assert any("Ivan Petrov" in md.value for md in app.markdown)
