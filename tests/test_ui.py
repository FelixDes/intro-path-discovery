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


def test_minimal_upload_and_person_query():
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


def test_invalid_upload_shows_encoding_error():
    app = AppTest.from_file(str(APP)).run()
    app.sidebar.radio[0].set_value("Мой экспорт LinkedIn").run()
    app.sidebar.file_uploader[0].upload("Connections.csv", bytes([255]), "text/csv").run()
    assert not app.exception
    assert any("UTF-8" in error.value for error in app.error)
