from pathlib import Path

from streamlit.testing.v1 import AppTest


def test_demo_opens_without_errors():
    app = AppTest.from_file(str(Path(__file__).resolve().parent.parent / "app.py"), default_timeout=60).run()
    assert not app.exception
    assert app.title
