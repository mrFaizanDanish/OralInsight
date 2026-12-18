"""The whole API on every test photo, on unusual files and on bad input.

Run inside OralInsight_final_build:  python -m unittest discover -s tests
The photos are read from ../sample_photos and ../test_photos_extra (ORAL_INSIGHT_PHOTOS: another parent folder).
"""
import importlib
import io
import json
import os
import re
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "web"), str(ROOT)]
from fastapi.testclient import TestClient  # noqa: E402

import engine  # noqa: E402
import server  # noqa: E402

PHOTOS = Path(os.environ.get("ORAL_INSIGHT_PHOTOS") or ROOT.parent)
SAMPLES = sorted((PHOTOS / "sample_photos").glob("*.*"))
EXTRA = sorted((PHOTOS / "test_photos_extra").glob("*.*"))
PHOTO_FIELDS = [field for field in engine.INPUT_ORDER if field not in engine.MANUAL_FIELDS]
EXAM = {"Caries_Depth": "Moderate", "Pulp_Status": "Vital", "Occlusal_Load": "High"}
LEVELS = {"High", "Moderate", "Low"}


def encode(image, fmt="PNG", **options):
    buffer = io.BytesIO()
    image.save(buffer, format=fmt, **options)
    return buffer.getvalue()


def upright(path):
    return ImageOps.exif_transpose(Image.open(path)).convert("RGB")


class ApiCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.context = TestClient(server.app, raise_server_exceptions=False)
        cls.client = cls.context.__enter__()

    @classmethod
    def tearDownClass(cls):
        cls.context.__exit__(None, None, None)

    def post_photo(self, data, name="photo.jpg", kind="image/jpeg"):
        return self.client.post("/api/analyse", files={"photo": (name, data, kind)})

    def analyse(self, data):
        response = self.post_photo(data)
        self.assertEqual(response.status_code, 200, response.text[:300])
        answer = response.json()
        self.check(answer)
        return answer

    def check(self, answer):
        """What every analysis must hold, whatever the photo."""
        width, height = answer["image"]["width"], answer["image"]["height"]
        self.assertTrue(answer["image"]["preview"].startswith("data:image/jpeg;base64,"))
        self.assertEqual(list(answer["options"]), engine.INPUT_ORDER)
        items = [answer["whole"], *answer["teeth"], *answer["gaps"]]
        for item in items:
            self.assertEqual(set(item["findings"]), set(PHOTO_FIELDS))
            for field, value in item["findings"].items():
                self.assertIn(value, answer["options"][field])
            self.assertLessEqual(set(item["confidence"].values()), LEVELS)
        numbers = [item["fdi"] for item in items[1:]]
        self.assertEqual(len(numbers), len(set(numbers)), "a number was used twice")
        for item in items[1:]:
            x1, y1, x2, y2 = item["box"]
            self.assertTrue(x1 < x2 and y1 < y2)
            self.assertTrue(-1 <= (x1 + x2) / 2 <= width + 1 and -1 <= (y1 + y2) / 2 <= height + 1)
        if answer["teeth"]:
            self.assertIn(answer["default_fdi"], numbers)
            suggestions = answer["suggestions"]
            self.assertEqual(len(suggestions["rows"]) + suggestions["untouched"], len(numbers))
            self.assertEqual(suggestions["counts"]["checked"], len(answer["teeth"]))
            self.assertEqual(suggestions["counts"]["missing"], len(answer["gaps"]))
        else:
            self.assertIsNone(answer["default_fdi"])
            self.assertIsNone(answer["suggestions"])

    def assert_refused(self, response, *statuses):
        self.assertIn(response.status_code, statuses or range(400, 500))
        self.assertEqual(list(response.json()), ["error"])
        message = response.json()["error"]
        self.assertTrue(0 < len(message) < 200)
        self.assertNotIn("Traceback", message)


class PageTest(ApiCase):
    def test_health(self):
        answer = self.client.get("/api/health")
        self.assertEqual((answer.status_code, answer.json()["status"]), (200, "ok"))

    def test_page_and_its_files_are_served_and_load_nothing_from_the_internet(self):
        for path in ("/", "/static/app.js", "/static/style.css", "/static/logo.png", "/static/arch.webp", "/static/tooth.webp", "/static/hanken-grotesk.woff2", "/static/chevron.svg", "/static/university_of_lahore.png", "/static/sources.html"):
            answer = self.client.get(path)
            self.assertEqual(answer.status_code, 200, path)
            text = answer.text.replace("http://www.w3.org/2000/svg", "")
            if path.endswith("sources.html"):   # links to the data sets, opened only by a click
                text = re.sub(r'<a href="https://[^"]+">', "<a>", text)
            self.assertNotIn("http://", text, path)
            self.assertNotIn("https://", text, path)
        self.assertIn("<title>Oral Insight</title>", self.client.get("/").text)

    def test_first_page_framework_and_removed_texts_are_gone(self):
        files = [p for p in ROOT.rglob("*") if p.suffix in (".py", ".js", ".html", ".css", ".txt", ".bat", ".sh") and ".venv" not in p.parts]
        self.assertGreater(len(files), 20)
        for path in files:
            text = " ".join(path.read_text(encoding="utf-8").lower().split())
            for word in ("stream" + "lit", "made from the " + "automatic findings", "does not replace " + "examination"):
                self.assertNotIn(word, text, path.name)

    def test_unknown_address_gives_a_message(self):
        self.assert_refused(self.client.get("/nothing-here"), 404)


@unittest.skipUnless(SAMPLES and EXTRA, f"test photos not found in {PHOTOS}")
class EveryPhotoTest(ApiCase):
    def test_every_photo_gives_teeth_or_the_whole_photo_findings(self):
        with_teeth = 0
        for path in SAMPLES + EXTRA:
            with self.subTest(photo=path.name):
                with_teeth += bool(self.analyse(path.read_bytes())["teeth"])
        print(f"\n{len(SAMPLES) + len(EXTRA)} photos analysed, teeth found in {with_teeth}")

    def test_known_gaps(self):
        for name, gaps in (("07_right_side.jpg", [15]), ("01_crown.jpg", [35, 36])):
            answer = self.analyse((PHOTOS / "sample_photos" / name).read_bytes())
            self.assertEqual(sorted(gap["fdi"] for gap in answer["gaps"]), gaps, name)

    def test_phone_photo_stored_sideways_is_read_upright(self):
        turn = {3: Image.Transpose.ROTATE_180, 6: Image.Transpose.ROTATE_90, 8: Image.Transpose.ROTATE_270}
        for index, path in enumerate(SAMPLES):
            photo = upright(path)
            photo.thumbnail((2000, 2000))
            orientation = list(turn)[index % 3]
            exif = Image.Exif()
            exif[0x0112] = orientation
            with self.subTest(photo=path.name, orientation=orientation):
                plain = self.analyse(encode(photo))
                turned = self.analyse(encode(photo.transpose(turn[orientation]), exif=exif))
                self.assertEqual(plain, turned)      # the same pixels once upright: the same answer

    def test_transparent_png_gives_the_same_answer(self):
        for path in SAMPLES:
            photo = upright(path)
            photo.thumbnail((2000, 2000))
            with self.subTest(photo=path.name):
                self.assertEqual(self.analyse(encode(photo)), self.analyse(encode(photo.convert("RGBA"))))

    def test_greyscale(self):
        for path in SAMPLES:
            with self.subTest(photo=path.name):
                self.analyse(encode(upright(path).convert("L"), "JPEG", quality=92))

    def test_very_large_and_very_small_copies(self):
        for path in SAMPLES:
            photo = upright(path)
            for width in (5000, 300):
                with self.subTest(photo=path.name, width=width):
                    copy = photo.resize((width, round(photo.height * width / photo.width)), Image.Resampling.BICUBIC)
                    answer = self.analyse(encode(copy, "JPEG", quality=90))
                    self.assertEqual((answer["image"]["width"], answer["image"]["height"]), copy.size)

    def test_other_formats(self):
        photo = upright(PHOTOS / "sample_photos" / "07_right_side.jpg")
        plain = self.analyse(encode(photo))
        grey16 = Image.fromarray((np.asarray(photo.convert("L")).astype("uint16") * 257))
        self.assertEqual(self.analyse(encode(photo, "WEBP", lossless=True)), plain)
        self.assertTrue(self.analyse(encode(photo.convert("CMYK"), "JPEG", quality=95))["teeth"])
        self.assertTrue(self.analyse(encode(photo.quantize(256)))["teeth"])
        # 16-bit greyscale must be scaled down, not cut off to a white picture
        self.assertEqual(self.analyse(encode(grey16)), self.analyse(encode(photo.convert("L"))))

    def test_photos_analysed_at_the_same_time_do_not_mix(self):
        data = [path.read_bytes() for path in (SAMPLES + EXTRA)[4:16]]
        one_by_one = [self.analyse(photo) for photo in data]
        with ThreadPoolExecutor(6) as pool:
            together = list(pool.map(lambda photo: self.post_photo(photo).json(), data))
        for alone, busy in zip(one_by_one, together):
            self.assertEqual([t["fdi"] for t in alone["teeth"]], [t["fdi"] for t in busy["teeth"]])
            self.assertEqual(alone["suggestions"], busy["suggestions"])
            self.assertEqual(alone["image"], busy["image"])


class UnusualInputTest(ApiCase):
    def test_pictures_without_teeth(self):
        noise = np.random.default_rng(0).integers(0, 255, (480, 640, 3), dtype="uint8")
        slope = np.linspace(0, 255, 640 * 480 * 3).reshape(480, 640, 3).astype("uint8")
        for name, picture in (("one colour", Image.new("RGB", (640, 480), (120, 60, 60))),
                              ("noise", Image.fromarray(noise)), ("landscape", Image.fromarray(slope))):
            with self.subTest(name):
                self.analyse(encode(picture))
        self.assertEqual(self.analyse(encode(Image.new("RGB", (640, 480), (120, 60, 60))))["teeth"], [])

    def test_extreme_shapes(self):
        for size in ((4000, 60), (60, 4000), (32, 32)):
            with self.subTest(size=size):
                self.analyse(encode(Image.new("RGB", size, (150, 90, 90))))

    def test_files_that_are_not_usable_photos(self):
        good = encode(Image.effect_noise((400, 300), 60).convert("RGB"), "JPEG")
        for name, data in {
            "empty": b"", "text": b"this is not a photo\n" * 50, "cut off": good[:len(good) // 2],
            "only a header": good[:40], "pdf": b"%PDF-1.4\n%abc\n" + b"0" * 500,
            "svg": b"<svg xmlns='http://www.w3.org/2000/svg'></svg>", "heic": b"\0\0\0\x18ftypheic" + b"\0" * 400,
            "tiny": encode(Image.new("RGB", (8, 8))),
        }.items():
            with self.subTest(name):
                self.assert_refused(self.post_photo(data), 415)

    def test_a_file_that_is_no_photo_never_starts_an_installation(self):
        engine.get_detector()          # loading it is what replaces Pillow's Image.open
        with mock.patch("subprocess.check_output") as command, mock.patch("subprocess.run") as other:
            self.assert_refused(self.post_photo(b"hello", "notes.txt", "text/plain"), 415)
        command.assert_not_called()
        other.assert_not_called()
        self.assertEqual(os.environ["YOLO_AUTOINSTALL"], "false")

    def test_too_many_pixels(self):
        self.assert_refused(self.post_photo(encode(Image.new("1", (16000, 9000)))), 415)

    def test_file_over_20_mb(self):
        self.assert_refused(self.post_photo(b"\xff\xd8" + b"\0" * (21 * 1024 * 1024)), 413)
        self.assert_refused(self.post_photo(b"\xff\xd8" + b"\0" * (30 * 1024 * 1024)), 413)

    def test_no_photo_at_all(self):
        self.assert_refused(self.client.post("/api/analyse"), 422)
        self.assert_refused(self.client.post("/api/analyse", data={"photo": "text"}), 422)

    def test_photos_never_touch_the_disk(self):
        photo = encode(Image.effect_noise((2400, 1800), 80).convert("RGB"), "JPEG", quality=97)
        self.assertGreater(len(photo), 2 * 1024 * 1024)
        with mock.patch.object(tempfile, "TemporaryFile", side_effect=AssertionError("written to disk")), \
             mock.patch.object(tempfile.SpooledTemporaryFile, "rollover", side_effect=AssertionError("written to disk")):
            self.assertEqual(self.post_photo(photo).status_code, 200)

    def test_the_detector_library_reports_nothing_to_its_maker(self):
        self.analyse(encode(Image.new("RGB", (640, 480), (120, 60, 60))))
        events = importlib.import_module("ultralytics.utils.events").events
        self.assertFalse(events.enabled)

    def test_a_fault_inside_the_server_gives_a_message_not_a_traceback(self):
        with mock.patch.object(engine, "predict_photo", side_effect=ZeroDivisionError("secret detail")), \
             self.assertLogs("oral_insight", "ERROR"):
            response = self.post_photo(encode(Image.new("RGB", (640, 480))))
        self.assert_refused(response, 500)
        self.assertNotIn("secret", response.text)


class PlanTest(ApiCase):
    def setUp(self):
        self.findings = {"Arch": "Mandibular", "Tooth_Type": "Molar", "Tooth_Status": "Carious", "Missing_Span": "None",
                         "Adjacent_Teeth": "NA", "Cusp_Involvement": "Yes", "Remaining_Structure": "Medium",
                         "Crack_Lines": "None", "Esthetic_Concern": "No"}

    def plan(self, **changes):
        return self.client.post("/api/plan", json={"inputs": {**self.findings, **EXAM}, **changes})

    def test_plan_for_a_filled_in_tooth(self):
        answer = self.plan(confidence={"Tooth_Status": "High"})
        self.assertEqual(answer.status_code, 200, answer.text)
        plan = answer.json()
        self.assertEqual(plan["plan"], "Onlay")
        self.assertTrue(plan["material"] and plan["reasons"] and plan["confidence_reasons"])
        self.assertEqual(len(plan["alternatives"]), 2)
        self.assertNotIn(plan["plan"], [item["plan"] for item in plan["alternatives"]])
        self.assertIn(plan["confidence"], LEVELS)
        self.assertEqual(plan["notes"], [])

    def test_contradictions_edits_and_estimates_reach_the_confidence(self):
        levels = {"Tooth_Status": "Low", "Arch": "High"}
        weak = " ".join(self.plan(confidence=levels).json()["confidence_reasons"])
        self.assertIn("Tooth Status", weak)
        edited = " ".join(self.plan(confidence=levels, edited=["Tooth_Status"]).json()["confidence_reasons"])
        self.assertNotIn("Tooth Status", edited)
        estimated = self.plan(estimated=["Pulp_Status"]).json()
        self.assertNotEqual(estimated["confidence"], "High")
        self.findings["Tooth_Status"] = "Missing"
        self.assertTrue(self.plan().json()["notes"])

    def test_incomplete_or_wrong_values_are_refused(self):
        for inputs in ({}, self.findings, {**self.findings, **EXAM, "Pulp_Status": None},
                       {**self.findings, **EXAM, "Arch": "<script>"}):
            self.assert_refused(self.client.post("/api/plan", json={"inputs": inputs}), 422)
        self.assert_refused(self.plan(confidence={"Tooth_Status": "sure"}), 422)
        self.assert_refused(self.client.post("/api/plan", content=b"{not json", headers={"content-type": "application/json"}), 422)

    def test_estimate(self):
        answer = self.client.post("/api/estimate", json={"findings": self.findings})
        self.assertEqual(answer.json(), {"Caries_Depth": "Moderate", "Pulp_Status": "Vital", "Occlusal_Load": "High"})
        self.assert_refused(self.client.post("/api/estimate", json={"findings": {"Arch": "Maxillary"}}), 422)

    def report(self, photo, **data):
        plan = self.plan().json()
        content = {"inputs": {**self.findings, **EXAM}, "plan": plan, **data}
        return self.client.post("/api/report", files={"photo": ("a.jpg", photo)}, data={"data": json.dumps(content)})

    def test_report(self):
        photo = encode(Image.new("RGB", (640, 480), (150, 90, 90)), "JPEG")
        tooth = {"fdi": 36, "box": [100, 100, 200, 220]}
        with_tooth = self.report(photo, fdi=36, teeth=[tooth], gaps=[{"fdi": 35, "box": [210, 100, 300, 220]}])
        self.assertEqual(with_tooth.status_code, 200, with_tooth.text[:300])
        self.assertIn("text/html", with_tooth.headers["content-type"])
        self.assertIn("oral_insight_treatment_plan.html", with_tooth.headers["content-disposition"])
        for text in ("Treatment plan", "Onlay", "Tooth 36 (FDI)", "Based on", "Confidence:", "Also suitable", "Caries Depth"):
            self.assertIn(text, with_tooth.text)
        whole = self.report(photo)
        self.assertEqual(whole.status_code, 200)
        self.assertNotIn("(FDI)", whole.text)

    def test_report_escapes_text_and_refuses_bad_input(self):
        photo = encode(Image.new("RGB", (640, 480)), "JPEG")
        plan = {"plan": "<script>alert(1)</script>"}
        self.assertNotIn("<script>", self.report(photo, plan=plan).text)
        self.assert_refused(self.report(b"not a photo"), 415)
        self.assert_refused(self.report(photo, inputs={}), 422)
        self.assert_refused(self.report(photo, teeth=[{"fdi": 99, "box": [0, 0, 1, 1]}]), 422)
        self.assert_refused(self.client.post("/api/report", files={"photo": ("a.jpg", photo)}, data={"data": "nonsense"}), 422)
        self.assert_refused(self.client.post("/api/report", files={"photo": ("a.jpg", photo)}), 422)


if __name__ == "__main__":
    unittest.main()
