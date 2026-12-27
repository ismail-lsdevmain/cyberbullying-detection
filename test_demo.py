"""Smoke test the Streamlit demo after installing requirements."""
from pathlib import Path
from streamlit.testing.v1 import AppTest
root = Path(__file__).resolve().parent
at = AppTest.from_file(str(root / "app.py"), default_timeout=30).run()
assert not at.exception, at.exception
assert any("Held-out accuracy:" in element.value for element in at.markdown)
at.text_area[0].set_value("Great job on your presentation today!").run()
for button in at.button:
    if "Analyze Text" in button.label:
        button.click().run()
        break
assert not at.exception, at.exception
assert any("Model probability:" in element.value for element in at.markdown)
print("Demo smoke test passed.")
