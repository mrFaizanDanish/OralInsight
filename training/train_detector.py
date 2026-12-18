"""Train the tooth detector (YOLO11, 32 FDI classes) on the IOP-Compass photos.

Usage: python training/train_detector.py [epochs] [weights] [imgsz] [batch] [dataset]
  e.g. python training/train_detector.py 50 yolo11s-seg.pt 960 6 teeth_iop_seg
Writes training_runs/detector_<weights>[_<imgsz>][_official]/. It never copies into the app:
compare_detectors.py scores each run and choose_detector.py puts the best one in models/.
Left-right flips are off, because a flipped photo would need its tooth numbers swapped.
Re-running resumes an unfinished run.
"""
import sys

import yaml

from common import DATA, DEVICE, MODELS, OUT, WORKERS, describe, held_out_part

from ultralytics import YOLO

EPOCHS = int(sys.argv[1]) if len(sys.argv) > 1 else 100
WEIGHTS = sys.argv[2] if len(sys.argv) > 2 else "yolo11s.pt"   # yolo11m.pt = the next size up
IMGSZ = int(sys.argv[3]) if len(sys.argv) > 3 else 640
BATCH = int(sys.argv[4]) if len(sys.argv) > 4 else 32
# Dataset folder under datasets/: teeth_iop_full (boxes, 1,024 px) or teeth_iop_seg (outlines, 1,280 px, official release)
DATASET = sys.argv[5] if len(sys.argv) > 5 else "teeth_iop_full"
SET = DATA / "datasets" / DATASET
NAME = ("detector_" + WEIGHTS.split(".")[0] + ("" if IMGSZ == 640 else f"_{IMGSZ}")
        + ("" if DATASET == "teeth_iop_full" else "_official"))


def main():
    print(describe(), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    # Write the dataset file with this machine's paths (the stored one names the original PC).
    config = yaml.safe_load((SET / "data.yaml").read_text())
    # Training watches only the "tune" half of the held-out patients; the "test" half stays unseen.
    tune = [str(p) for p in sorted((SET / "images" / "val").iterdir()) if held_out_part(p.stem.rsplit("_", 1)[1]) == "tune"]
    (OUT / f"{DATASET}_tune.txt").write_text("\n".join(tune) + "\n")
    config.update(path=str(SET), train="images/train", val=str(OUT / f"{DATASET}_tune.txt"))
    data_yaml = OUT / f"{DATASET}_tune.yaml"
    data_yaml.write_text(yaml.safe_dump(config, sort_keys=False))

    run_dir = OUT / NAME
    last = run_dir / "weights" / "last.pt"
    if last.is_file() and not (run_dir / "DONE").is_file():
        model = YOLO(str(last))
        model.train(resume=True)
    else:
        model = YOLO(WEIGHTS)
        model.train(
            data=str(data_yaml), imgsz=IMGSZ, epochs=EPOCHS, patience=25, batch=BATCH,
            device=0 if DEVICE == "cuda" else "cpu", workers=WORKERS, cache="ram", amp=True,
            # A mirrored mouth swaps left and right tooth numbers, so never flip.
            fliplr=0.0, flipud=0.0, mosaic=1.0, close_mosaic=10,
            project=str(OUT), name=NAME, exist_ok=True, seed=0,
        )
    best = run_dir / "weights" / "best.pt"
    metrics = YOLO(str(best)).val(data=str(data_yaml), imgsz=IMGSZ, device=0 if DEVICE == "cuda" else "cpu",
                                  project=str(OUT), name=NAME + "_val", exist_ok=True)
    print(f"mAP50={metrics.box.map50:.4f} mAP50-95={metrics.box.map:.4f}", flush=True)
    (run_dir / "DONE").write_text(f"mAP50={metrics.box.map50:.4f} mAP50-95={metrics.box.map:.4f}\n")
    # The app's detector is replaced only after training/compare_detectors.py shows this one is better.
    print("FINISHED", NAME, "->", best, flush=True)


if __name__ == "__main__":
    main()
