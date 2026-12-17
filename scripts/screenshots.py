"""Capture README screenshots of the running Streamlit app.

    streamlit run app/streamlit_app.py &
    python scripts/screenshots.py [--chrome /path/to/chrome]
"""

import argparse
from pathlib import Path

from playwright.sync_api import sync_playwright

OUT = Path(__file__).resolve().parents[1] / "docs" / "screenshots"
TABS = {"Prep plan": "prep_plan", "Waste insights": "waste_insights",
        "Policy simulator": "policy_simulator", "Model performance": "model_performance"}


def main(url: str, chrome: str | None) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path=chrome) if chrome else p.chromium.launch()
        page = browser.new_page(viewport={"width": 1440, "height": 1000}, device_scale_factor=1.5)
        page.goto(url)
        page.get_by_role("tab", name="Prep plan").wait_for(timeout=120_000)
        page.wait_for_timeout(4000)
        for label, name in TABS.items():
            page.get_by_role("tab", name=label).click()
            page.wait_for_timeout(6000)
            page.screenshot(path=OUT / f"{name}.png", full_page=True)
            print("saved", name)
        browser.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8501")
    ap.add_argument("--chrome", default=None)
    a = ap.parse_args()
    main(a.url, a.chrome)
