"""Train a per-tooth findings model that tells wear and stains from decay and copes with poor photos.

Usage: LESION_BACKBONE=<timm name> python training/train_lesion_robust.py [epochs] [batch] [sample] [run_name]

Differences from train_lesion.py:
  - AlphaDent's outlined worn areas (labels_wear.csv) are a finding of their own ("abrasion"), and worn
    teeth without decay count WORN_WEIGHT times as much when the model learns what is *not* decay;
  - four close-ups in ten are damaged like a poor photo (bad_photos.py);
  - the 48,645 easy teeth of the unmarked Zenodo photos are thinned: a new third of them in each epoch;
  - LESION_TEACHER=<run name> also lets a small model learn from a larger one's scores (teacher_scores.py).
The best epoch is chosen on the dev patients, half on normal and half on damaged close-ups. The result goes
to training_runs/<run_name>/; compare_lesion_models.py decides on the select patients what the app uses.
Run the same command again after an interruption: it goes on after the last finished epoch.
"""
import json
import os
import random
import sys
import time

import numpy as np
import pandas as pd
import timm
import torch
from PIL import Image
from sklearn.metrics import average_precision_score, balanced_accuracy_score, roc_auc_score
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from common import DEVICE, OUT, WORKERS, describe
import lesion_data
from lesion_data import SET
from bad_photos import damage
from lesion_bench import load_frame
from tooth_pipeline import backbone_size as tp_size
from tooth_pipeline import LESION_KEYS, REMAINING_KEYS, TOOTH_TYPE_ORDER, ToothLesionModel

EPOCHS = int(sys.argv[1]) if len(sys.argv) > 1 else 14
BATCH = int(sys.argv[2]) if len(sys.argv) > 2 else 64
SAMPLE = int(sys.argv[3]) if len(sys.argv) > 3 else 0    # quick self-test on a small sample
NAME = sys.argv[4] if len(sys.argv) > 4 else "lesion_robust"
WORN_WEIGHT, BAD_SHARE, EASY_SHARE = 3.0, 0.4, 1 / 3
TEACHER = os.environ.get("LESION_TEACHER", "")
BACKBONE = os.environ.get("LESION_BACKBONE", "vit_small_patch14_dinov2.lvd142m")
IMG = int(os.environ.get("LESION_IMG", "224"))
LOADERS = int(os.environ.get("LESION_WORKERS", WORKERS))
BIN, MULTI, TYPES = list(LESION_KEYS) + ["abrasion"], list(REMAINING_KEYS), list(TOOTH_TYPE_ORDER)
SCORED = ("caries", "cavity", "crack", "filling", "crown", "abrasion")
WORN = BIN.index("abrasion")
RUN = OUT / ("lesion_selftest" if SAMPLE else NAME)


class Crops(Dataset):
    def __init__(self, frame, transform, bad_share=0.0, fixed=False, teacher=None):
        self.bad_share, self.fixed, self.teacher = bad_share, fixed, teacher
        self.paths = frame.crop_path.tolist()
        self.types = frame._type.to_numpy()
        self.labels = frame[BIN].to_numpy(dtype=np.float32)
        self.remaining = frame._rem.to_numpy()
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        with Image.open(SET / self.paths[index]) as image:
            image = image.convert("RGB")
        rng = random.Random(index) if self.fixed else random   # the dev teeth are damaged the same way each time
        if rng.random() < self.bad_share:
            image = Image.fromarray(damage(np.asarray(image), 3.0, rng))
        tooth_type = torch.zeros(len(TYPES))
        if self.types[index] >= 0:
            tooth_type[self.types[index]] = 1.0
        return (self.transform(image), tooth_type, torch.from_numpy(self.labels[index]),
                torch.tensor(int(self.remaining[index])),
                torch.from_numpy(self.teacher[index]) if self.teacher is not None else torch.zeros(0))


class Sampler(torch.utils.data.Sampler):
    """All labelled teeth, plus a new random third of the easy ones, in each epoch."""

    def __init__(self, easy):
        self.hard, self.easy, self.round = np.where(~easy)[0], np.where(easy)[0], 0
        self.size = len(self.hard) + int(len(self.easy) * EASY_SHARE)

    def __len__(self):
        return self.size

    def __iter__(self):
        rng = np.random.default_rng(self.round); self.round += 1
        chosen = np.concatenate([self.hard, rng.choice(self.easy, self.size - len(self.hard), replace=False)])
        return iter(rng.permutation(chosen).tolist())


def main():
    print(describe(), f"loaders={LOADERS} backbone={BACKBONE} img={IMG}", flush=True)
    if DEVICE != "cuda":
        raise SystemExit("A GPU is required to train the lesion model.")
    random.seed(42); np.random.seed(42); torch.manual_seed(42)
    torch.backends.cudnn.benchmark = True
    RUN.mkdir(parents=True, exist_ok=True)
    frame = load_frame()
    frame["_type"] = frame.tooth_type.map({n: i for i, n in enumerate(TYPES)}).fillna(-1).astype(int)
    frame["_rem"] = (frame.remaining_structure.str.strip().str.casefold()
                     .map({n.casefold(): i for i, n in enumerate(MULTI)}).fillna(-1).astype(int))
    train = frame[frame.role == "train"].reset_index(drop=True)
    dev = frame[frame.role == "dev"].reset_index(drop=True)
    if SAMPLE:
        train = train.sample(SAMPLE, random_state=0).reset_index(drop=True)
        dev = dev.sample(min(1500, len(dev)), random_state=0).reset_index(drop=True)
    print(f"train crops {len(train)}, dev crops {len(dev)} "
          f"(dev positives: { {n: int((dev[n] == 1).sum()) for n in SCORED} })", flush=True)

    encoder = timm.create_model(BACKBONE, pretrained=True, num_classes=0, **tp_size(BACKBONE, IMG))
    cfg = timm.data.resolve_model_data_config(encoder)
    mean, std = tuple(cfg["mean"]), tuple(cfg["std"])
    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(IMG, scale=(0.7, 1.0), ratio=(0.8, 1.25)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(0.25, 0.25, 0.25, 0.02),
        transforms.RandomRotation(10),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    val_tf = transforms.Compose([   # identical to tooth_pipeline.load_lesion_model
        transforms.Resize((IMG, IMG)), transforms.ToTensor(), transforms.Normalize(mean, std),
    ])
    teacher = None
    if TEACHER:
        scores = np.load(OUT / TEACHER / "train_scores.npz", allow_pickle=True)
        assert list(scores["names"]) == BIN
        teacher = pd.DataFrame(scores["scores"], index=scores["paths"]).loc[train.crop_path].to_numpy(np.float32)
    worn_sound = (train.abrasion == 1) & (train.caries == 0)
    print("worn teeth without decay:", int(worn_sound.sum()), "| teacher:", TEACHER or "none", flush=True)
    train_loader = DataLoader(Crops(train, train_tf, BAD_SHARE, teacher=teacher), batch_size=BATCH, num_workers=LOADERS,
                              sampler=Sampler((train.source == "zenodo_neg").to_numpy()),
                              pin_memory=True, drop_last=True, persistent_workers=True, prefetch_factor=4)
    dev_loader = DataLoader(Crops(dev, val_tf, 0.5, fixed=True), batch_size=BATCH * 2, shuffle=False, num_workers=LOADERS,
                            pin_memory=True, persistent_workers=True)

    model = ToothLesionModel(encoder, BIN, MULTI).cuda()
    pos_weight = {}
    for name in BIN:   # rare findings count more, capped so a handful of examples cannot dominate
        positives, negatives = float((train[name] == 1).sum()), float((train[name] == 0).sum())
        pos_weight[name] = torch.tensor(min(20.0, negatives / max(1.0, positives)), device="cuda")
    grade_counts = np.bincount(train._rem[train._rem >= 0], minlength=len(MULTI)).astype(np.float32)
    grade_weight = 1.0 / np.sqrt(np.maximum(grade_counts, 1))
    grade_weight = torch.tensor(grade_weight / grade_weight.mean(), device="cuda")
    print("training positives:", {n: int((train[n] == 1).sum()) for n in BIN},
          "| remaining-structure grades:", dict(zip(MULTI, grade_counts.astype(int).tolist())), flush=True)
    heads = list(model.binary_heads.parameters()) + list(model.remaining_head.parameters())
    optimizer = torch.optim.AdamW([
        {"params": model.backbone.parameters(), "lr": 2e-5},
        {"params": heads, "lr": 1e-3},
    ], weight_decay=0.05)
    steps, warmup = EPOCHS * len(train_loader), len(train_loader)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda s: 0.1 + 0.9 * s / warmup if s < warmup
        else 0.5 * (1 + np.cos(np.pi * (s - warmup) / max(1, steps - warmup))),
    )
    scaler = torch.amp.GradScaler("cuda")

    def evaluate():
        model.eval()
        probs, remaining = {name: [] for name in BIN}, []
        with torch.inference_mode():
            for x, tooth_type, _, _, _ in dev_loader:
                x, tooth_type = x.cuda(non_blocking=True), tooth_type.cuda(non_blocking=True)
                with torch.amp.autocast("cuda"):   # the app averages a mirrored copy too
                    a, r = model(x, tooth_type)
                    b, r2 = model(torch.flip(x, dims=[3]), tooth_type)
                for name in BIN:
                    probs[name].append(((torch.sigmoid(a[name].float()) + torch.sigmoid(b[name].float())) / 2).cpu().numpy())
                remaining.append(((torch.softmax(r.float(), 1) + torch.softmax(r2.float(), 1)) / 2).cpu().numpy())
        probs = {name: np.concatenate(parts) for name, parts in probs.items()}
        remaining = np.concatenate(remaining)
        scores = {}
        for name in SCORED:
            known = dev[name].to_numpy() >= 0
            y = dev[name].to_numpy()[known]
            if y.sum() >= 3 and (y == 0).sum() >= 3:
                scores[name] = dict(AUROC=float(roc_auc_score(y, probs[name][known])),
                                    AP=float(average_precision_score(y, probs[name][known])),
                                    n=int(known.sum()), positives=int(y.sum()))
        known = dev._rem.to_numpy() >= 0
        if known.sum() >= 10:
            scores["remaining_balanced_accuracy"] = float(
                balanced_accuracy_score(dev._rem.to_numpy()[known], remaining[known].argmax(1)))
        scored = [name for name in SCORED if name in scores]
        scores["mean_AUROC"] = float(np.mean([scores[n]["AUROC"] for n in scored])) if scored else 0.0
        scores["mean_AP"] = float(np.mean([scores[n]["AP"] for n in scored])) if scored else 0.0
        return scores

    best, log, last = -1.0, [], RUN / "last.pt"
    if last.is_file():
        saved = torch.load(last, map_location="cpu", weights_only=False)
        model.load_state_dict(saved["model"]); optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"]); scaler.load_state_dict(saved["scaler"])
        best, log, train_loader.sampler.round = saved["best"], saved["log"], len(saved["log"])
        random.seed(42 + len(log)); np.random.seed(42 + len(log)); torch.manual_seed(42 + len(log))
        print("going on after epoch", len(log), flush=True)
        del saved
    for epoch in range(len(log) + 1, EPOCHS + 1):
        model.train()
        started, total = time.time(), 0.0
        for x, tooth_type, y, rem, taught in train_loader:
            x, tooth_type = x.cuda(non_blocking=True), tooth_type.cuda(non_blocking=True)
            y, rem = y.cuda(non_blocking=True), rem.cuda(non_blocking=True)
            with torch.amp.autocast("cuda"):
                logits, multi = model(x, tooth_type)
                loss = x.new_zeros(())
                for index, name in enumerate(BIN):
                    known = y[:, index] >= 0
                    if known.any():
                        each = torch.nn.functional.binary_cross_entropy_with_logits(
                            logits[name][known].float(), y[known, index], pos_weight=pos_weight[name], reduction="none")
                        if name == "caries":   # a worn tooth that is not decayed: the mistake to unlearn
                            worn = (y[known, WORN] == 1) & (y[known, index] == 0)
                            each = each * torch.where(worn, WORN_WEIGHT, 1.0)
                        loss = loss + each.mean()
                    if taught.shape[1]:
                        target = taught[:, index].cuda(non_blocking=True)
                        loss = loss + torch.nn.functional.binary_cross_entropy_with_logits(logits[name].float(), target)
                known = rem >= 0
                if known.any():
                    loss = loss + 0.5 * torch.nn.functional.cross_entropy(
                        multi[known].float(), rem[known], weight=grade_weight)
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer); scaler.update(); scheduler.step()
            total += loss.item()
        scores = evaluate()
        score = scores["mean_AUROC"] + scores["mean_AP"] + 0.5 * scores.get("remaining_balanced_accuracy", 0.0)
        minutes = (time.time() - started) / 60
        log.append(dict(epoch=epoch, loss=total / len(train_loader), minutes=minutes, **scores))
        print(json.dumps(dict(epoch=epoch, loss=round(total / len(train_loader), 4), min=round(minutes, 1),
                              auroc=round(scores["mean_AUROC"], 4), ap=round(scores["mean_AP"], 4),
                              rem=round(scores.get("remaining_balanced_accuracy", 0.0), 3),
                              **{n: round(scores[n]["AUROC"], 3) for n in SCORED if n in scores})), flush=True)
        if score > best:
            best = score
            torch.save(dict(
                backbone=BACKBONE, img_size=IMG, mean=mean, std=std, targets=BIN, multiclass_classes=MULTI,
                tooth_type_order=TYPES, flip_average=True, dev_metrics=dict(best_epoch=epoch, **scores),
                state_dict={k: v.cpu() for k, v in model.state_dict().items()},
            ), RUN / "tooth_lesion_model.pt")
            (RUN / "dev_metrics.json").write_text(json.dumps(dict(best_epoch=epoch, **scores), indent=2))
        (RUN / "log.json").write_text(json.dumps(log, indent=1))
        with open(RUN / "last.new", "wb") as file:   # complete on the disk before it replaces the older one
            torch.save(dict(model=model.state_dict(), optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
                            scaler=scaler.state_dict(), best=best, log=log), file)
            file.flush(); os.fsync(file.fileno())
        os.replace(RUN / "last.new", last)
    last.unlink(missing_ok=True)
    (RUN / "DONE").write_text("finished\n")
    print("FINISHED", RUN / "tooth_lesion_model.pt", "(not yet in the app: run compare_lesion_models.py)", flush=True)


if __name__ == "__main__":
    main()
