from pathlib import Path

from streamlit.testing.v1 import AppTest


def test_identity_ui_exposes_seedvc_default_and_meanvc2_experimental() -> None:
    app = Path(__file__).parents[1] / "app.py"
    at = AppTest.from_file(str(app)).run(timeout=30)
    assert not at.exception
    engine = next(widget for widget in at.selectbox if widget.label == "Motor de conversión")
    assert engine.value == "Seed-VC V2 (baseline)"
    assert engine.options == [
        "Seed-VC V2 (baseline)",
        "MeanVC2 (experimental · español pendiente de validación)",
    ]
