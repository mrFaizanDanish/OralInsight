"""Pictures of every state of the page, for the report and for looking at the design.

Usage: python tests/make_screenshots.py OUT_FOLDER [http://localhost:8000/]   (the app must be running)
"""
import shutil
import sys
import tempfile
from pathlib import Path

from PIL import Image
from playwright.sync_api import sync_playwright

PHOTOS = Path(__file__).resolve().parents[2] / "sample_photos"


def main(out, url):
    out.mkdir(parents=True, exist_ok=True)
    browser = next(filter(None, map(shutil.which, ("chromium", "google-chrome", "chrome", "msedge"))), None)
    with sync_playwright() as tool, tempfile.TemporaryDirectory() as folder:
        chromium = tool.chromium.launch(**({"executable_path": browser} if browser else {}))
        blank, text = Path(folder) / "blank.jpg", Path(folder) / "notes.jpg"
        Image.new("RGB", (900, 600), (150, 95, 90)).save(blank)
        text.write_text("not a photo")

        def page_of(width=1360, height=900):
            page = chromium.new_context(viewport={"width": width, "height": height}, reduced_motion="reduce").new_page()
            page.goto(url)
            return page

        def upload(page, photo, where="#start"):
            page.set_input_files(f"{where} .file-input", str(photo))
            page.wait_for_selector("#busy", state="hidden", timeout=180000)

        save = lambda page, name, full=True: page.screenshot(path=str(out / f"{name}.png"), full_page=full)
        page = page_of()
        save(page, "start")
        upload(page, PHOTOS / "01_crown.jpg")
        save(page, "result")
        page.get_by_role("button", name="Tooth 37", exact=True).first.click()
        save(page, "tooth")
        page.get_by_role("button", name="Gap 36", exact=True).first.click()
        page.click("#estimate")
        page.click("#create-plan")
        page.wait_for_selector("#plan-card")
        save(page, "plan")
        page = page_of()
        upload(page, PHOTOS / "06_left_side.jpg")
        save(page, "uncertain")
        page = page_of()
        upload(page, blank)
        save(page, "no_teeth")
        page = page_of()
        upload(page, text)
        save(page, "error")
        page = page_of(390, 844)
        upload(page, PHOTOS / "01_crown.jpg")
        save(page, "phone", full=False)
        save(page, "phone_whole_page")
        page = page_of()
        page.click(".foot a")
        save(page, "sources")
        chromium.close()


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2] if len(sys.argv) > 2 else "http://localhost:8000/")
