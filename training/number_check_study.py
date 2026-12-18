"""When should a tooth's number be shown as uncertain?

Runs the detector on the photos of the tune patients (never the test patients) and lists, for every possible
cut-off on number_support, how many wrong numbers are marked and how many right numbers are marked needlessly.

Usage: python training/number_check_study.py BENCH_FOLDER [detector.pt] [--every N] [--sides-as-seen] [--device cpu]
"""
import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from common import APP

CONDITIONS = ("clean", "jpeg_q10", "blur", "dark", "phone_mix")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("bench", type=Path)
    parser.add_argument("detector", type=Path, nargs="?")
    parser.add_argument("--every", type=int, default=1)
    parser.add_argument("--sides-as-seen", action="store_true")
    parser.add_argument("--device")
    args = parser.parse_args()
    sys.path.insert(0, str(args.bench))
    import bench
    tp, model = bench.load_app(APP, args.detector, args.device)
    iop = [p for p in sorted((bench.VAL / "images" / "val").iterdir()) if bench.held_out_part(p.stem.rsplit("_", 1)[1]) == "tune"]
    rows = []
    for source, photos in enumerate((iop, sorted((bench.CLINIC / "images" / "tune").iterdir()))):
        for number, path in enumerate(photos[::args.every]):
            picture = np.asarray(Image.open(path).convert("RGB"))
            turn = args.sides_as_seen and path.stem.startswith(("IOP_Left", "IOP_Right"))
            picture = picture[:, ::-1].copy() if turn else picture
            for name in ("clean", CONDITIONS[1 + number % (len(CONDITIONS) - 1)]):
                image = Image.fromarray(bench.DAMAGE[name](picture, np.random.default_rng(number)))
                truth = bench.read_truth(path.parents[2] / "labels" / path.parent.name / (path.stem + ".txt"), *image.size)
                boxes = [(fdi, (image.width - b[2], b[1], image.width - b[0], b[3]) if turn else b) for fdi, b, _ in truth]
                for tooth in tp.detector_detections(model, image, device=args.device):
                    overlap, fdi = max(((bench.iou(b, tooth.xyxy), fdi) for fdi, b in boxes), default=(0, 0))
                    if overlap >= 0.5:
                        rows.append((source, name == "clean", tooth.confidence, tooth.support, tooth.fdi == fdi))
    rows = np.array(rows, float)
    for title, part in (("IOP, clean", (rows[:, 0] == 0) & (rows[:, 1] == 1)), ("IOP, damaged", (rows[:, 0] == 0) & (rows[:, 1] == 0)),
                        ("clinic, clean", (rows[:, 0] == 1) & (rows[:, 1] == 1)), ("clinic, damaged", (rows[:, 0] == 1) & (rows[:, 1] == 0)),
                        ("all", rows[:, 0] >= 0)):
        support, right = rows[part, 3], rows[part, 4] == 1
        print(f"\n{title}: {len(right)} teeth, {(~right).sum()} with a wrong number")
        for cut in (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8):
            marked = support < cut
            print(f"  support < {cut:.1f}: marks {marked[~right].mean() if (~right).any() else 0:6.1%} of wrong and "
                  f"{marked[right].mean():6.1%} of right numbers; unmarked numbers are right in {right[~marked].mean():.1%}")


if __name__ == "__main__":
    main()
