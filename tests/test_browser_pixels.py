"""The website version prepares photos in JavaScript (web_browser/pixels.js). This compares its pixels with
those of Pillow and OpenCV, which the Python app uses. Needs Node.js."""
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

APP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP))

import tooth_pipeline as tp  # noqa: E402
from train_photo_model import Letterbox  # noqa: E402

RUN = """
const fs = require("fs"), P = require(process.argv[2]), folder = process.argv[3];
JSON.parse(fs.readFileSync(folder + "/jobs.json")).forEach(({ width, height, kind, given }, n) => {
  const photo = { width, height, data: new Uint8ClampedArray(fs.readFileSync(`${folder}/${n}.in`)) };
  const out = kind === "crop" ? P.toothCrop(photo, given) : kind === "square" ? P.square(photo, given)
    : kind === "linear" ? P.cvLinear(photo, ...given) : P.resize(photo, ...given);
  fs.writeFileSync(`${folder}/${n}.out`, Buffer.from(out.data.buffer, out.data.byteOffset, out.data.length));
});
"""


def photo(rng, width, height):
    """Smooth shapes with noise and sharp edges on top: more difficult than a real photo."""
    small = rng.integers(0, 256, (max(2, height // 40), max(2, width // 40), 3), dtype=np.uint8)
    image = cv2.resize(small, (width, height), interpolation=cv2.INTER_CUBIC).astype(int) + rng.integers(-20, 21, (height, width, 3))
    image[height // 3:height // 2, width // 4:width // 3] = 255
    return image.clip(0, 255).astype(np.uint8)


@unittest.skipUnless(shutil.which("node"), "Node.js is not installed")
class SamePixels(unittest.TestCase):
    def test_all_steps(self):
        rng, jobs, wanted, sources = np.random.default_rng(4), [], [], []
        def add(array, kind, given, answer):
            jobs.append({"width": array.shape[1], "height": array.shape[0], "kind": kind, "given": given})
            sources.append(array); wanted.append(np.asarray(answer))
        for width, height in ((1200, 800), (801, 1203), (333, 250), (64, 900), (1920, 1280)):
            array = photo(rng, width, height)
            image = Image.fromarray(array)
            for _ in range(6):
                x, y = rng.uniform(0, width * 0.8), rng.uniform(0, height * 0.8)
                box = [x, y, x + rng.uniform(8, width * 0.4), y + rng.uniform(8, height * 0.4)]
                box = [min(box[0], width), min(box[1], height), min(box[2], width), min(box[3], height)]
                add(array, "crop", box, tp.tooth_crop(image, box))
            add(array, "square", 224, Letterbox(224)(image))
            add(array, "resize", [224, 224, "bilinear"], image.resize((224, 224), Image.Resampling.BILINEAR))
            for size in (960, 640):
                gain = min(size / height, size / width)
                to = [round(width * gain), round(height * gain)]
                add(array, "linear", to, cv2.resize(array, to, interpolation=cv2.INTER_LINEAR))
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            (folder / "run.js").write_text(RUN, encoding="utf-8")
            (folder / "jobs.json").write_text(json.dumps(jobs))
            for n, array in enumerate(sources):
                (folder / f"{n}.in").write_bytes(array.tobytes())
            subprocess.run(["node", str(folder / "run.js"), str(APP / "web_browser" / "pixels.js"), str(folder)], check=True)
            for n, (job, answer) in enumerate(zip(jobs, wanted)):
                got = np.frombuffer((folder / f"{n}.out").read_bytes(), np.uint8)
                with self.subTest(**job):
                    self.assertEqual(got.size, answer.size)
                    worst = int(np.abs(got.astype(int) - answer.reshape(-1).astype(int)).max())
                    self.assertLessEqual(worst, 1 if job["kind"] == "linear" else 0)


if __name__ == "__main__":
    unittest.main()
