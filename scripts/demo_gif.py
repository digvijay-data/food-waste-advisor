"""Record docs/demo.gif: a short walkthrough of the running Streamlit app.

    streamlit run app/streamlit_app.py &
    python scripts/demo_gif.py [--chrome /path/to/chrome]
"""

import argparse
import io
from pathlib import Path

from PIL import Image
from playwright.sync_api import sync_playwright

OUT = Path(__file__).resolve().parents[1] / "docs" / "demo.gif"
WIDTH = 1100


def main(url: str, chrome: str | None) -> None:
    frames: list[tuple[Image.Image, int]] = []
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path=chrome) if chrome else p.chromium.launch()
        page = browser.new_page(viewport={"width": 1366, "height": 820})

        def snap(ms: int) -> None:
            page.wait_for_timeout(600)
            img = Image.open(io.BytesIO(page.screenshot())).convert("RGB")
            img = img.resize((WIDTH, int(img.height * WIDTH / img.width)), Image.LANCZOS)
            frames.append((img, ms))

        page.goto(url)
        page.get_by_role("tab", name="Prep plan").wait_for(timeout=120_000)
        page.wait_for_timeout(4000)
        snap(2500)
        page.locator("summary", has_text="What-if").click()
        snap(1200)
        page.get_by_text("Run a promotion on all dishes").click()
        page.wait_for_timeout(3000)
        snap(2500)
        page.get_by_role("tab", name="Waste insights").click()
        page.wait_for_timeout(3000)
        snap(2200)
        page.locator("summary:visible", has_text="wasted").first.click()
        page.locator("text=Action plan for the biggest waste items").scroll_into_view_if_needed()
        snap(2800)
        page.get_by_role("tab", name="Policy simulator").click()
        page.wait_for_timeout(5000)
        snap(3000)
        page.get_by_role("tab", name="Model performance").click()
        page.wait_for_timeout(3000)
        snap(2500)
        browser.close()

    palette = [f[0].quantize(colors=128, method=Image.Quantize.MEDIANCUT) for f in frames]
    palette[0].save(OUT, save_all=True, append_images=palette[1:], duration=[f[1] for f in frames],
                    loop=0, optimize=True)
    print(f"saved {OUT} ({OUT.stat().st_size / 1e6:.1f} MB, {len(frames)} frames)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8501")
    ap.add_argument("--chrome", default=None)
    a = ap.parse_args()
    main(a.url, a.chrome)
