"""Put the detector that scores best on the tune half of the held-out patients into the app."""
import json
import shutil

from common import DATA, MODELS, OUT

PATHS = {
    "original": DATA / "models" / "tooth_detector_original.pt",
    "yolo11s_full": OUT / "detector_yolo11s" / "weights" / "best.pt",
    "yolo11s_960": OUT / "detector_yolo11s_960" / "weights" / "best.pt",
    "yolo11m_full": OUT / "detector_yolo11m" / "weights" / "best.pt",
    "yolo11m_960": OUT / "detector_yolo11m_960" / "weights" / "best.pt",
    "yolo11s_960_official": OUT / "detector_yolo11s_960_official" / "weights" / "best.pt",
    "yolo11s_seg_960_official": OUT / "detector_yolo11s-seg_960_official" / "weights" / "best.pt",
}
results = json.loads((OUT / "detector_comparison.json").read_text())
key = "found_and_numbered_right_%"
scored = {name: r["tune"][key] for name, r in results.items() if name in PATHS and PATHS[name].is_file()}
best = max(scored, key=scored.get)
shutil.copy2(PATHS[best], MODELS / "tooth_detector.pt")
(OUT / "detector_chosen.json").write_text(json.dumps(
    {"chosen": best, "tune_scores": scored, "test": results[best]["test"], "imgsz": results[best].get("imgsz", 640)}, indent=1))
print("tune scores", scored, "-> using", best, "| its test-half result:", results[best]["test"])
