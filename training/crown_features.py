"""Backbone features of every lesion crop, for both lesion models, cached for refit_crown_head.py.

Run:  python training/crown_features.py
"""
import sys

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
import tooth_pipeline as tp
import lesion_data
from common import DATA, MODELS, OUT, WORKERS, describe

SET = lesion_data.SET
MEMBERS = {"new": MODELS / "tooth_lesion_model.pt", "original": DATA / "models" / "tooth_lesion_model_original.pt"}


class Crops(torch.utils.data.Dataset):
    def __init__(self, paths, transform):
        self.paths, self.transform = paths, transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        with Image.open(SET / self.paths[index]) as image:
            return self.transform(image.convert("RGB"))


def features(weights, frame):
    """Features exactly as the heads see them: backbone output (mirror-averaged when the model is
    used that way) followed by the tooth-type one-hot."""
    model, transform, ckpt = tp.load_lesion_model(weights)
    loader = torch.utils.data.DataLoader(Crops(list(frame.crop_path), transform), batch_size=256, num_workers=WORKERS)
    parts = []
    with torch.inference_mode(), torch.autocast("cuda", enabled=torch.cuda.is_available()):
        for number, x in enumerate(loader):
            x = x.to(next(model.parameters()).device)
            parts.append(model.backbone(x).float().cpu())
            if number % 100 == 0:
                print(f"  {number * 256}/{len(frame)}", flush=True)
    fdis = [int(v) if str(v).isdigit() else 0 for v in frame.fdi]
    out = torch.cat([torch.cat(parts), tp.tooth_type_onehot(fdis)], dim=1).numpy().astype("float32")
    del model
    torch.cuda.empty_cache()
    return out


def main():
    print(describe(), flush=True)
    frame = lesion_data.load()
    frame.to_pickle(OUT / "crown_frame.pkl")
    for name, weights in MEMBERS.items():
        print("features of the", name, "model", flush=True)
        np.save(OUT / f"crown_features_{name}.npy", features(weights, frame))
    print("FINISHED", flush=True)


if __name__ == "__main__":
    main()
