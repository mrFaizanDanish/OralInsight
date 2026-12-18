"""The page in a real browser: every button, drop, paste, several screen sizes.

Optional: needs `pip install playwright` and a Chromium or Chrome; without them these tests skip themselves.
Run inside OralInsight_final_build:  python -m unittest tests.test_web_page
"""
import base64
import io
import os
import shutil
import socket
import sys
import threading
import time
import unittest
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "web"), str(ROOT)]
PHOTOS = Path(os.environ.get("ORAL_INSIGHT_PHOTOS") or ROOT.parent) / "sample_photos"
try:
    from playwright.sync_api import sync_playwright
except ImportError:
    sync_playwright = None
BROWSER = next(filter(None, map(shutil.which, ("chromium", "google-chrome", "chrome", "msedge"))), None)


def picture(size, colour=(150, 90, 90)):
    buffer = io.BytesIO()
    Image.new("RGB", size, colour).save(buffer, "PNG")
    return {"name": "plain.png", "mimeType": "image/png", "buffer": buffer.getvalue()}


@unittest.skipUnless(sync_playwright and PHOTOS.is_dir(), "playwright or the sample photos are not here")
class PageTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import uvicorn
        import server
        with socket.socket() as free:
            free.bind(("127.0.0.1", 0))
            port = free.getsockname()[1]
        cls.server = uvicorn.Server(uvicorn.Config(server.app, host="127.0.0.1", port=port, log_level="error"))
        cls.thread = threading.Thread(target=cls.server.run, daemon=True)
        cls.thread.start()
        while not cls.server.started:
            time.sleep(0.1)
        cls.url = f"http://127.0.0.1:{port}/"
        cls.tool = sync_playwright().start()
        cls.browser = cls.tool.chromium.launch(**({"executable_path": BROWSER} if BROWSER else {}))

    @classmethod
    def tearDownClass(cls):
        cls.browser.close()
        cls.tool.stop()
        cls.server.should_exit = True
        cls.thread.join(10)

    def setUp(self):
        self.open(1360, 900)

    def open(self, width, height, **options):
        context = self.browser.new_context(viewport={"width": width, "height": height}, **options)
        self.addCleanup(context.close)
        self.page = context.new_page()
        self.problems, self.outside = [], []
        self.page.on("pageerror", lambda error: self.problems.append(str(error)))
        self.page.on("console", lambda m: self.problems.append(m.text) if m.type == "error" and "status of 4" not in m.text else None)
        self.page.on("request", lambda r: None if r.url.startswith((self.url, "data:", "blob:")) else self.outside.append(r.url))
        self.page.goto(self.url)
        self.addCleanup(lambda: self.assertEqual((self.problems, self.outside), ([], [])))

    # ---- helpers
    def upload(self, photo, where="#start"):
        self.page.set_input_files(f"{where} .file-input", str(PHOTOS / photo) if isinstance(photo, str) else photo)
        self.page.wait_for_selector("#busy", state="hidden", timeout=120000)

    def shown(self, selector):
        return self.page.locator(selector).is_visible()

    def text(self, selector):
        return self.page.locator(selector).inner_text()

    def selected(self):
        return self.text("#chips [aria-pressed=true]")

    def chip(self, name):
        self.page.get_by_role("button", name=name, exact=True).first.click()

    def value(self, field):
        return self.page.locator(f"#field-{field}").input_value()

    def exam(self):
        return [item.inner_text() for item in self.page.locator("#exam [aria-pressed=true]").all()]

    def choose(self, *options):
        for block, option in zip(self.page.locator("#exam .segments").all(), options):
            block.get_by_role("button", name=option, exact=True).click()

    def click_tooth(self, number):
        """Click the middle of a box on the photo, from the page's own box coordinates."""
        x, y = self.page.evaluate("""(fdi) => {
            const { box } = state.teeth.find((tooth) => tooth.fdi === fdi), scale = photoScale();
            return [(box[0] + box[2]) / 2 * scale, (box[1] + box[3]) / 2 * scale]; }""", number)
        self.page.locator("#photo-boxes").click(position={"x": x, "y": y})

    # ---- tests
    def test_start_page(self):
        self.assertEqual(self.page.title(), "Oral Insight")
        self.assertTrue(self.shown("#start"))
        self.assertFalse(self.shown("#workspace"))
        self.assertIn("A clear photo showing several teeth works best. JPG or PNG, not an X-ray.", self.text("#start"))

    def test_choosing_teeth_on_the_photo_by_button_and_in_the_table(self):
        self.upload("01_crown.jpg")
        self.assertEqual(self.selected(), "Tooth 46")
        self.assertIn("marks a missing tooth", self.text("#photo-caption"))
        for number, name in ((37, "Tooth 37"), (36, "Gap 36"), (41, "Tooth 41")):
            self.click_tooth(number)
            self.assertEqual(self.selected(), name)
        self.chip("Gap 35")
        self.assertEqual((self.selected(), self.value("Tooth_Status")), ("Gap 35", "Missing"))
        self.page.locator("#suggestions tbody tr", has_text="47").first.click()
        self.assertEqual(self.selected(), "Tooth 47")
        self.assertEqual(self.text("#suggestions tr.selected .tooth-link"), "47")

    def test_dental_chart_shows_every_finding_and_selects(self):
        self.upload("01_crown.jpg")
        status = self.page.evaluate("Object.fromEntries(state.teeth.map((t) => [t.fdi, t.detected.Tooth_Status]))")
        shown = {b.inner_text(): b for b in self.page.locator("#chart button").all()}
        self.assertEqual(list(shown), [str(n) for n in (48, 47, 46, 45, 44, 43, 42, 41, 31, 32, 33, 34, 35, 36, 37, 38)])
        for number, button in shown.items():
            kind = f"is-{status[number].lower().replace(' ', '-')}" if number in status else "is-absent"
            self.assertIn(kind, button.get_attribute("class").split())
            self.assertEqual(button.is_disabled(), number not in status)
        self.page.locator("#chart button", has_text="37").click()
        self.assertEqual((self.selected(), self.text("#chart [aria-pressed=true]")), ("Tooth 37", "37"))

    def test_each_tooth_keeps_its_own_edits_and_exam(self):
        self.upload("01_crown.jpg")
        self.assertEqual(self.exam(), [])
        self.assertTrue(self.page.locator("#create-plan").is_disabled())
        self.assertEqual(self.text("#plan-hint"), "Complete the clinical exam to continue.")
        self.page.select_option("#field-Tooth_Status", "Root remnant")
        self.assertEqual(self.page.locator(".field-mark", has_text="Edited").all_inner_texts(), ["Edited"])
        self.choose("Deep", "Non-vital", "Low")
        self.chip("Tooth 37")
        self.assertEqual(self.exam(), [])
        self.assertNotEqual(self.value("Tooth_Status"), "Root remnant")
        self.choose("Shallow")
        self.chip("Tooth 46")
        self.assertEqual((self.value("Tooth_Status"), self.exam()), ("Root remnant", ["Deep", "Non-vital", "Low"]))
        self.chip("Tooth 37")
        self.assertEqual(self.exam(), ["Shallow"])

    def test_plan_report_and_stale_plan(self):
        self.upload("01_crown.jpg")
        self.page.click("#estimate")
        self.page.wait_for_selector("#create-plan:enabled")
        self.assertEqual(self.exam(), ["None", "Vital", "High"])
        self.page.click("#create-plan")
        self.page.wait_for_selector("#plan-card")
        self.assertEqual((self.text("#plan-context"), self.text("#plan-title")), ("Tooth 46 · Mandibular molar", "Crown"))
        with self.page.expect_download() as download:
            self.page.click("#download")
        self.assertEqual(download.value.suggested_filename, "oral_insight_treatment_plan.html")
        report = Path(download.value.path()).read_text(encoding="utf-8")
        self.assertIn("Tooth 46 (FDI)", report)
        # a changed finding hides the plan; changing it back shows it again
        self.page.select_option("#field-Esthetic_Concern", "Yes")
        self.assertFalse(self.shown("#plan-card"))
        self.assertIn("Findings changed – update the plan.", self.text("#plan-hint"))
        self.page.select_option("#field-Esthetic_Concern", "No")
        self.assertTrue(self.shown("#plan-card"))
        # swapping sides keeps the plan, under the tooth's new number
        self.page.click("#swap")
        self.assertTrue(self.text("#plan-context").startswith("Tooth 36"))

    def test_swap_left_and_right(self):
        self.upload("07_right_side.jpg")
        before = self.page.locator("#chips button").all_inner_texts()
        self.page.select_option("#field-Crack_Lines", "Present")
        selected, boxes = self.selected(), self.page.evaluate("Object.fromEntries(state.teeth.map((t) => [t.fdi, t.box]))")
        other = lambda n: {1: 2, 2: 1, 3: 4, 4: 3}[n // 10] * 10 + n % 10
        turned = lambda name: f"{name[:-2]}{other(int(name[-2:]))}"
        self.page.click("#swap")
        after = self.page.locator("#chips button").all_inner_texts()
        self.assertEqual(after, sorted(map(turned, before), key=lambda name: int(name[-2:])))
        self.assertIn("Gap 25", after)
        self.assertEqual((self.selected(), self.value("Crack_Lines")), (turned(selected), "Present"))
        self.assertEqual(self.page.locator("#suggestions .tooth-link").all_inner_texts(), ["25"])
        moved = self.page.evaluate("Object.fromEntries(state.teeth.map((t) => [t.fdi, t.box]))")
        self.assertEqual({str(other(int(n))): box for n, box in boxes.items()}, moved)
        self.page.click("#swap")
        self.assertEqual(self.page.locator("#chips button").all_inner_texts(), before)

    def test_swap_upper_and_lower(self):
        self.upload("07_right_side.jpg")
        self.assertFalse(self.shown("#swap-jaw"))                  # both jaws are in the photo
        self.upload("08_upper_teeth_from_below.jpg", "#photo-card")
        self.assertTrue(self.shown("#swap-jaw"))
        self.assertFalse(self.shown("#jaw-note"))
        before, selected = self.page.locator("#chips button").all_inner_texts(), self.selected()
        self.assertEqual(self.value("Arch"), "Maxillary")
        self.page.evaluate("state.jawUncertain = true; render()")
        self.assertTrue(self.shown("#jaw-note"))
        self.page.click("#jaw-ok")
        self.assertFalse(self.shown("#jaw-note"))
        self.page.evaluate("state.jawUncertain = true; render()")
        self.page.click("#swap-jaw")
        self.assertFalse(self.shown("#jaw-note"))
        other = lambda name: f"{name[:-2]}{dict(zip('1234', '4321'))[name[-2]]}{name[-1]}"
        self.assertEqual(self.page.locator("#chips button").all_inner_texts(), sorted(map(other, before), key=lambda name: int(name[-2:])))
        self.assertEqual((self.selected(), self.value("Arch")), (other(selected), "Mandibular"))
        self.page.click("#swap-jaw")
        self.assertEqual((self.page.locator("#chips button").all_inner_texts(), self.value("Arch")), (before, "Maxillary"))

    def test_replace_photo_and_new_case_clear_everything(self):
        self.upload("01_crown.jpg")
        self.page.click("#estimate")
        self.page.wait_for_selector("#create-plan:enabled")
        self.page.click("#create-plan")
        self.page.wait_for_selector("#plan-card")
        self.upload("05_front_view.jpg", "#photo-card")
        self.assertEqual(self.exam(), [])
        self.assertFalse(self.shown("#plan-card"))
        self.assertIn("No treatment needed", self.text("#suggestions"))
        self.page.click("#new-case")
        self.assertTrue(self.shown("#start"))
        self.assertFalse(self.shown("#workspace"))
        self.upload("01_crown.jpg")
        self.assertEqual(self.exam(), [])

    def test_paste_and_drop(self):
        send = """([kind, data]) => {
            const bytes = Uint8Array.from(atob(data), (c) => c.charCodeAt(0)), transfer = new DataTransfer();
            transfer.items.add(new File([bytes], 'photo.jpg', { type: 'image/jpeg' }));
            document.body.dispatchEvent(kind === 'paste'
                ? new ClipboardEvent('paste', { clipboardData: transfer, bubbles: true, cancelable: true })
                : new DragEvent(kind, { dataTransfer: transfer, bubbles: true, cancelable: true })); }"""
        data = lambda name: base64.b64encode((PHOTOS / name).read_bytes()).decode()
        self.page.evaluate(send, ["paste", data("07_right_side.jpg")])
        self.page.wait_for_selector("#workspace")
        self.assertIn("Gap 15", self.text("#chips"))
        self.page.evaluate(send, ["dragenter", data("08_upper_teeth_from_below.jpg")])
        self.assertTrue(self.shown("#drop-hint"))
        self.page.evaluate(send, ["drop", data("08_upper_teeth_from_below.jpg")])
        self.page.wait_for_function("() => state.teeth.length === 14")
        self.page.wait_for_selector("#busy", state="hidden")
        self.assertFalse(self.shown("#drop-hint"))

    def test_bad_files_give_a_message_and_keep_the_open_case(self):
        self.upload({"name": "notes.txt", "mimeType": "text/plain", "buffer": b"hello"})
        self.assertIn("not a photo", self.text("#message"))
        self.assertTrue(self.shown("#start"))
        self.upload({"name": "big.jpg", "mimeType": "image/jpeg", "buffer": b"0" * (21 * 1024 * 1024)})
        self.assertIn("larger than 20 MB", self.text("#message"))
        self.upload("07_right_side.jpg")
        self.assertFalse(self.shown("#message"))
        self.upload({"name": "broken.jpg", "mimeType": "image/jpeg", "buffer": b"\xff\xd8\xff"}, "#photo-card")
        self.assertTrue(self.shown("#message"))
        self.assertIn("Gap 15", self.text("#chips"))

    def test_server_stopped_gives_a_message(self):
        self.page.route("**/api/**", lambda route: route.abort())
        self.upload("07_right_side.jpg")
        self.assertIn("not answering", self.text("#message"))
        self.problems.clear()          # the browser itself logs the refused connection

    def test_photo_without_teeth_uses_the_whole_photo(self):
        self.upload(picture((640, 480)))
        self.assertIn("No single teeth were found in this photo.", self.text("#no-teeth"))
        for hidden in ("#tooth-tools", "#photo-boxes", "#mouth-card", "#estimate"):
            self.assertFalse(self.shown(hidden), hidden)
        self.choose("Deep", "Vital", "High")
        self.page.click("#create-plan")
        self.page.wait_for_selector("#plan-card")
        self.assertNotIn("Tooth ", self.text("#plan-context"))
        with self.page.expect_download() as download:
            self.page.click("#download")
        self.assertNotIn("(FDI)", Path(download.value.path()).read_text(encoding="utf-8"))

    def test_fits_every_screen_and_photo_shape_with_boxes_in_place(self):
        source = Image.open(PHOTOS / "08_upper_teeth_from_below.jpg").convert("RGB")
        shapes = {"wide": (3 * source.width, source.height), "tall": (source.width, 3 * source.height), "square": (1300, 1300)}
        for width, height in ((1360, 900), (820, 1100), (390, 844)):
            self.open(width, height)
            for name, size in shapes.items():
                with self.subTest(screen=width, photo=name):
                    canvas = Image.new("RGB", size, (40, 20, 20))
                    canvas.paste(source, ((size[0] - source.width) // 2, (size[1] - source.height) // 2))
                    buffer = io.BytesIO()
                    canvas.save(buffer, "JPEG", quality=95)
                    if self.shown("#new-case"):
                        self.page.click("#new-case")
                    self.upload({"name": f"{name}.jpg", "mimeType": "image/jpeg", "buffer": buffer.getvalue()})
                    self.assertLessEqual(self.page.evaluate("document.documentElement.scrollWidth"), width)
                    photo, card = (self.page.locator(s).bounding_box() for s in ("#photo", "#photo-card"))
                    self.assertTrue(card["x"] <= photo["x"] and photo["x"] + photo["width"] <= card["x"] + card["width"])
                    self.assertLessEqual(photo["height"], height * 0.73)
                    self.assertAlmostEqual(photo["width"] / photo["height"], size[0] / size[1], delta=0.03 * size[0] / size[1])
                    if self.page.evaluate("state.teeth.length"):
                        number = self.page.evaluate("state.teeth.at(-1).fdi")
                        self.click_tooth(number)
                        self.assertTrue(self.selected().endswith(str(number)))

    def test_boxes_are_redrawn_when_the_window_changes(self):
        self.upload("01_crown.jpg")
        before = self.page.evaluate("document.getElementById('photo-boxes').width")
        self.page.set_viewport_size({"width": 700, "height": 900})
        self.page.wait_for_function("(old) => document.getElementById('photo-boxes').width !== old", arg=before)
        self.click_tooth(47)
        self.assertEqual(self.selected(), "Tooth 47")

    def test_keyboard_only(self):
        self.upload("01_crown.jpg")
        self.page.locator("#exam button", has_text="Shallow").focus()
        self.page.keyboard.press("Enter")
        self.assertEqual(self.exam(), ["Shallow"])
        self.assertEqual(self.page.evaluate("document.activeElement.textContent"), "Shallow")
        self.page.keyboard.press("Enter")       # pressing it again clears it
        self.assertEqual(self.exam(), [])


if __name__ == "__main__":
    unittest.main()
