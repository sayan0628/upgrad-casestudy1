from pathlib import Path

from streamlit.testing.v1 import AppTest

from src.config import MODEL_CHOICES

APP = str(Path(__file__).resolve().parent.parent / "app.py")


def test_app_starts_and_model_dropdown_is_exact():
    at = AppTest.from_file(APP, default_timeout=120).run()
    assert not at.exception, at.exception
    model = [s for s in at.sidebar.selectbox if s.label == "Model"][0]
    assert list(model.options) == MODEL_CHOICES


def test_missing_key_shows_prompt_not_crash():
    at = AppTest.from_file(APP, default_timeout=120).run()
    assert not at.exception
    assert any("No API key" in (i.value or "") for i in at.sidebar.info)


def test_chat_answers_with_citation_marker():
    at = AppTest.from_file(APP, default_timeout=180).run()
    at.chat_input[0].set_value("what does E-4021 mean").run()
    assert not at.exception
    rendered = " ".join(m.value for m in at.markdown)
    assert "[MAN-T01]" in rendered or "[S1]" in rendered
