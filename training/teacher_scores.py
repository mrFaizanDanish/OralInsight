"""Score every training close-up with a finished model, so a smaller model can learn from it.

Usage: python training/teacher_scores.py RUN_NAME      writes training_runs/RUN_NAME/train_scores.npz
"""
import sys

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from common import OUT, WORKERS
from lesion_data import SET
from lesion_bench import load_frame
import tooth_pipeline as tp


class Crops(Dataset):
    def __init__(self, frame, transform):
        self.paths, self.transform = frame.crop_path.tolist(), transform
        self.types = tp.tooth_type_onehot([int(v) if str(v).isdigit() else 0 for v in frame.fdi])

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        with Image.open(SET / self.paths[index]) as image:
            return self.transform(image.convert("RGB")), self.types[index]


def main():
    run = OUT / sys.argv[1]
    model, transform, ckpt = tp.load_lesion_model(run / "tooth_lesion_model.pt")
    frame = load_frame()
    frame = frame[frame.role == "train"].reset_index(drop=True)
    parts = []
    with torch.inference_mode(), torch.amp.autocast("cuda"):
        for x, types in DataLoader(Crops(frame, transform), batch_size=128, num_workers=WORKERS, pin_memory=True):
            logits, _ = model(x.cuda(non_blocking=True), types.cuda(non_blocking=True))
            parts.append(torch.stack([torch.sigmoid(logits[n].float()) for n in ckpt["targets"]], 1).cpu().numpy())
    np.savez(run / "train_scores.npz", paths=frame.crop_path.to_numpy(), names=np.array(ckpt["targets"]), scores=np.concatenate(parts))
    print("FINISHED", run / "train_scores.npz")


if __name__ == "__main__":
    main()
