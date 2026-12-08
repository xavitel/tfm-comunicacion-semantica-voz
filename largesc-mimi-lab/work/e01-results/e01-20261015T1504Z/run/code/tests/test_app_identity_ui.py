from pathlib import Path


def test_streamlit_identity_ui_exposes_engine_selector_without_running_conversion():
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file(str(Path(__file__).parents[1] / "app.py")).run(timeout=30)
    assert len(app.exception) == 0
    labels = [widget.label for widget in app.selectbox]
    assert "Motor de conversión" in labels
    assert "MeanVC2 (experimental · español pendiente de validación)" in app.selectbox[-1].options
