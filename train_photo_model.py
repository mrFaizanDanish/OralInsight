"""Train and evaluate the multi-head clinical photo model."""
import json
import math
import os
import random
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import timm
import torch
import torch.nn as nn
from PIL import Image, ImageOps
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

BASE_DIR = Path(__file__).resolve().parent
# Training data lives beside the app in OralInsight_archive (or wherever ORAL_INSIGHT_DATA points).
DATA_ROOT = Path(
    os.environ.get("ORAL_INSIGHT_DATA")
    or (BASE_DIR if (BASE_DIR / "data").is_dir() else BASE_DIR.parent / "OralInsight_archive")
)
SEL_DIR = DATA_ROOT / "data" / "selected"
DATASET_PATH = DATA_ROOT / "data" / "dataset.csv"
OUT_PATH = BASE_DIR / "photo_model.pt"
RUNS = DATA_ROOT / "runs"
DETAILS_PATH = RUNS / "benchmark_details.json"

FIELDS = {
    "Arch": ["Maxillary", "Mandibular"],
    "Tooth_Type": ["Anterior", "Premolar", "Molar", "Multiple"],
    "Tooth_Status": ["Sound", "Carious", "Restored", "Crowned", "Missing", "Root remnant"],
    "Missing_Span": ["None", "Bounded-single", "Bounded-multiple", "Free-end"],
    "Adjacent_Teeth": ["Intact", "Restored", "NA"],
    "Cusp_Involvement": ["Yes", "No", "NA"],
    "Remaining_Structure": ["Very low", "Low", "Medium", "High", "None", "NA"],
    "Crack_Lines": ["Present", "None", "NA"],
    "Esthetic_Concern": ["Yes", "No"],
}
DEFAULT_BACKBONE = "resnet18.a1_in1k"
DEFAULT_IMG_SIZE = 224
BATCH_SIZE = 16
MAX_EPOCHS = 15
SEED = 0
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
WORKERS = min(8, os.cpu_count() or 1)  # CPU threads that prepare photos while the GPU trains


def _norm(backbone):
    cfg = timm.get_pretrained_cfg(backbone)
    return cfg.mean, cfg.std


class Letterbox:
    def __init__(self, size):
        self.size = size

    def __call__(self, image):
        image = image.convert("RGB")
        image.thumbnail((self.size, self.size), Image.Resampling.BICUBIC)
        canvas = Image.new("RGB", (self.size, self.size), (0, 0, 0))
        canvas.paste(image, ((self.size - image.width) // 2, (self.size - image.height) // 2))
        return canvas


def make_eval_tf(backbone=DEFAULT_BACKBONE, img_size=DEFAULT_IMG_SIZE, mean=None, std=None):
    configured_mean, configured_std = _norm(backbone)
    return transforms.Compose([
        Letterbox(img_size),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=configured_mean if mean is None else mean,
            std=configured_std if std is None else std,
        ),
    ])


def make_train_tf(backbone, img_size):
    mean, std = _norm(backbone)
    return transforms.Compose([
        Letterbox(img_size),
        transforms.RandomResizedCrop(img_size, scale=(0.6, 1.0), ratio=(0.85, 1.15)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ColorJitter(0.2, 0.2, 0.15, 0.02),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])


EVAL_TF = make_eval_tf()


def load_labels():
    df = pd.read_csv(DATASET_PATH, dtype=str, keep_default_na=False).set_index("photo_id")
    for field, classes in FIELDS.items():
        df = df[df[field].isin(classes)]
    return df


class PhotoSet(Dataset):
    def __init__(self, ids, labels, tf):
        self.ids, self.labels, self.tf = list(ids), labels, tf

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, index):
        pid = self.ids[index]
        with Image.open(SEL_DIR / f"{pid}.jpg") as source:
            image = source.convert("RGB")
        target = {
            field: torch.tensor(FIELDS[field].index(self.labels.loc[pid, field]))
            for field in FIELDS
        }
        return self.tf(image), target


def build_model(backbone=None, img_size=None, pretrained=True):
    backbone = backbone or DEFAULT_BACKBONE
    img_size = img_size or DEFAULT_IMG_SIZE
    options = {"img_size": img_size} if backbone.startswith("vit_") else {}
    net = timm.create_model(backbone, pretrained=pretrained, num_classes=0, **options)
    heads = nn.ModuleDict({
        field: nn.Linear(net.num_features, len(classes))
        for field, classes in FIELDS.items()
    })
    return net, heads


def forward(net, heads, x):
    features = net(x)
    return {field: head(features) for field, head in heads.items()}


def _metrics(y_true, y_pred):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return {
            "bal_acc": float(balanced_accuracy_score(y_true, y_pred)),
            "acc": float(accuracy_score(y_true, y_pred)),
            "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        }


def evaluate(net, heads, loader, device=DEVICE):
    net.eval()
    heads.eval()
    truths = {field: [] for field in FIELDS}
    predictions = {field: [] for field in FIELDS}
    with torch.inference_mode():
        for x, target in loader:
            x = x.to(device)
            flipped = torch.flip(x, dims=[3])
            logits = (forward(net, heads, x))
            flipped_logits = forward(net, heads, flipped)
            for field in FIELDS:
                # Average class probabilities rather than logits for flip TTA.
                probs = (logits[field].softmax(1) + flipped_logits[field].softmax(1)) * 0.5
                predictions[field].extend(probs.argmax(1).cpu().tolist())
                truths[field].extend(target[field].tolist())
    return {
        field: _metrics(truths[field], predictions[field]) for field in FIELDS
    }


def _class_weights(ids, labels, field):
    classes = FIELDS[field]
    counts = np.asarray([
        sum(labels.loc[pid, field] == name for pid in ids) for name in classes
    ], dtype=np.float32)
    weights = torch.from_numpy(1.0 / np.sqrt(np.maximum(counts, 1)))
    return weights / weights.mean()


def _optimizer(net, heads, backbone):
    backbone_lr = 1e-5 if backbone.startswith("vit_") else 3e-5
    optimizer = torch.optim.AdamW([
        {"params": net.parameters(), "lr": backbone_lr},
        {"params": heads.parameters(), "lr": 1e-3},
    ], weight_decay=0.05)
    return optimizer


def _scheduler(optimizer, total_steps, warmup_steps):
    def scale(step):
        if step < warmup_steps:
            return max((step + 1) / max(warmup_steps, 1), 1e-6)
        progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
        return 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, scale)


def _make_loss(ids, labels):
    losses = {
        field: nn.CrossEntropyLoss(
            weight=_class_weights(ids, labels, field),
            label_smoothing=0.1,
        )
        for field in FIELDS
    }
    return losses


def train_epoch(net, heads, loader, optimizer, scheduler, losses, device=DEVICE,
                estimate_epoch_limit=None):
    net.train()
    heads.train()
    losses = {field: loss.to(device) for field, loss in losses.items()}
    total_loss = 0.0
    started = time.monotonic()
    for batch_no, (x, target) in enumerate(loader, 1):
        x = x.to(device, non_blocking=True)
        target = {field: y.to(device, non_blocking=True) for field, y in target.items()}
        with torch.autocast(device_type=device, enabled=device == "cuda"):
            output = forward(net, heads, x)
            loss = sum(losses[field](output[field].float(), target[field]) for field in FIELDS)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        scheduler.step()
        total_loss += loss.item() * len(x)
        if estimate_epoch_limit and batch_no >= min(5, len(loader)):
            estimate = (time.monotonic() - started) / batch_no * len(loader)
            if estimate > estimate_epoch_limit:
                raise TimeoutError(
                    f"estimated epoch time {estimate / 60:.1f} minutes exceeds "
                    f"{estimate_epoch_limit / 60:.0f}-minute CPU limit"
                )
    return total_loss / len(loader.dataset)


def _load_details():
    if not DETAILS_PATH.exists():
        raise FileNotFoundError(f"{DETAILS_PATH} not found; run benchmark_backbones.py first.")
    return json.loads(DETAILS_PATH.read_text())


def _probe_scores(details, model, resolution):
    result = details["results"][f"{model}|{resolution}"]
    return {field: result[field]["cv"]["bal_acc"] for field in FIELDS}


def _probe_fold_scores(details, model, resolution, fold_number=0):
    feature_path = RUNS / "features" / f"{model.replace('.', '_')}_{resolution}.npy"
    features = np.load(feature_path, mmap_mode="r")[:len(details["ai_ids"])]
    train_idx, test_idx = details["folds"][fold_number]
    labels = load_labels()
    scores = {}
    for field, classes in FIELDS.items():
        y = np.asarray([classes.index(labels.loc[pid, field]) for pid in details["ai_ids"]])
        c = details["results"][f"{model}|{resolution}"][field]["C"]
        pipe = make_pipeline(
            StandardScaler(),
            LogisticRegression(C=c, class_weight="balanced", max_iter=5000),
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            pipe.fit(features[train_idx], y[train_idx])
            predicted = pipe.predict(features[test_idx])
        scores[field] = _metrics(y[test_idx], predicted)["bal_acc"]
    return scores


def _candidate_order(details):
    summary = pd.read_csv(RUNS / "benchmark_summary.csv")
    rows = summary.sort_values("mean_bal_acc", ascending=False).to_dict("records")
    return [(row["model"], int(row["res"])) for row in rows]


def _choose_training_backbone(details):
    candidates = _candidate_order(details)
    selected = (details["selected_model"], int(details["selected_resolution"]))
    candidates = [selected] + [item for item in candidates if item != selected]
    for model, resolution in candidates:
        try:
            net, heads = build_model(model, resolution, pretrained=True)
            del net, heads
            return model, resolution
        except Exception as exc:
            print(f"Unable to initialize {model} at {resolution}: {exc}", flush=True)
    raise RuntimeError("Unable to initialize any benchmarked backbone.")


def _compare_and_train():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.set_num_threads(os.cpu_count() or 1)
    print(f"Training on {DEVICE} with {WORKERS} data workers", flush=True)
    RUNS.mkdir(exist_ok=True)
    details = _load_details()
    model_name, img_size = _choose_training_backbone(details)
    print(f"Selected benchmark winner: {model_name} at {img_size}", flush=True)
    ai_ids = details["ai_ids"]
    fold_train, fold_test = details["folds"][0]
    train_ids = [ai_ids[i] for i in fold_train]
    val_ids = [ai_ids[i] for i in fold_test]
    labels = load_labels()
    val_loader = DataLoader(
        PhotoSet(val_ids, labels, make_eval_tf(model_name, img_size)),
        batch_size=BATCH_SIZE, shuffle=False, num_workers=WORKERS, pin_memory=True,
    )
    train_loader = DataLoader(
        PhotoSet(train_ids, labels, make_train_tf(model_name, img_size)),
        batch_size=BATCH_SIZE, shuffle=True, num_workers=WORKERS, pin_memory=True,
    )
    net, heads = build_model(model_name, img_size, pretrained=True)
    net.to(DEVICE); heads.to(DEVICE)
    optimizer = _optimizer(net, heads, model_name)
    scheduler = _scheduler(optimizer, MAX_EPOCHS * len(train_loader), len(train_loader))
    losses = _make_loss(train_ids, labels)
    log_path = RUNS / "finetune_log.csv"
    if log_path.exists():
        log_path.unlink()
    best_score, best_epoch, stale, best_metrics = -1.0, 0, 0, {}
    try:
        for epoch in range(1, MAX_EPOCHS + 1):
            loss = train_epoch(
                net, heads, train_loader, optimizer, scheduler, losses,
                estimate_epoch_limit=12 * 60 if epoch == 1 and DEVICE == "cpu" else None,
            )
            metrics = evaluate(net, heads, val_loader)
            mean_score = float(np.mean([metrics[f]["bal_acc"] for f in FIELDS]))
            if mean_score > best_score:
                best_metrics = {f: metrics[f]["bal_acc"] for f in FIELDS}
            records = [{
                "epoch": epoch, "field": field, "train_loss": loss,
                "mean_bal_acc": mean_score, **metrics[field],
            } for field in FIELDS]
            pd.DataFrame(records).to_csv(log_path, mode="a", index=False,
                                         header=not log_path.exists())
            print(f"epoch {epoch:2d}: loss={loss:.4f}, mean_bal_acc={mean_score:.4f}",
                  flush=True)
            if mean_score > best_score:
                best_score, best_epoch = mean_score, epoch
                stale = 0
            else:
                stale += 1
            if stale >= 4:
                break
    except TimeoutError as exc:
        print(f"Training-time estimate: {exc}; switching to a smaller benchmark option.",
              flush=True)
        # Try the best lower-resolution/small variant, maintaining the same split.
        summary = pd.read_csv(RUNS / "benchmark_summary.csv")
        ranked = summary.sort_values("mean_bal_acc", ascending=False)
        alternatives = []
        for row in ranked.to_dict("records"):
            candidate = (row["model"], int(row["res"]))
            if candidate == (model_name, img_size):
                continue
            smaller = candidate[1] < img_size or (
                "small" in candidate[0] and "small" not in model_name
            )
            if smaller:
                alternatives.append(candidate)
        if not alternatives:
            raise
        del net, heads, optimizer, scheduler, losses
        model_name, img_size = alternatives[0]
        print(f"Fallback backbone: {model_name} at {img_size}", flush=True)
        return _compare_and_train_candidate(details, labels, train_ids, val_ids,
                                            model_name, img_size, log_path)

    frozen = _probe_fold_scores(details, model_name, img_size)
    probe_mean = float(np.mean(list(frozen.values())))
    gain = best_score - probe_mean
    chosen_mode = "finetune" if gain >= 0.01 else "probe"
    best_epochs = best_epoch if chosen_mode == "finetune" else None
    print(f"Fold 0 frozen mean balanced accuracy: {probe_mean:.4f}; "
          f"fine-tuned: {best_score:.4f}; gain: {gain:+.4f}; mode: {chosen_mode}",
          flush=True)
    del net, heads
    _train_final(details, labels, model_name, img_size, chosen_mode, best_epochs,
                 best_metrics if chosen_mode == "finetune" else None)


def _compare_and_train_candidate(details, labels, train_ids, val_ids,
                                 model_name, img_size, log_path):
    train_loader = DataLoader(
        PhotoSet(train_ids, labels, make_train_tf(model_name, img_size)),
        batch_size=BATCH_SIZE, shuffle=True, num_workers=WORKERS, pin_memory=True,
    )
    val_loader = DataLoader(
        PhotoSet(val_ids, labels, make_eval_tf(model_name, img_size)),
        batch_size=BATCH_SIZE, shuffle=False, num_workers=WORKERS, pin_memory=True,
    )
    net, heads = build_model(model_name, img_size, pretrained=True)
    net.to(DEVICE); heads.to(DEVICE)
    optimizer = _optimizer(net, heads, model_name)
    scheduler = _scheduler(optimizer, MAX_EPOCHS * len(train_loader), len(train_loader))
    losses = _make_loss(train_ids, labels)
    best_score, best_epoch, stale, best_metrics = -1.0, 0, 0, {}
    for epoch in range(1, MAX_EPOCHS + 1):
        loss = train_epoch(net, heads, train_loader, optimizer, scheduler, losses)
        metrics = evaluate(net, heads, val_loader)
        mean_score = float(np.mean([metrics[f]["bal_acc"] for f in FIELDS]))
        if mean_score > best_score:
            best_metrics = {f: metrics[f]["bal_acc"] for f in FIELDS}
        pd.DataFrame([{
            "epoch": epoch, "field": field, "train_loss": loss,
            "mean_bal_acc": mean_score, **metrics[field],
        } for field in FIELDS]).to_csv(
            log_path, mode="a", index=False, header=not log_path.exists()
        )
        print(f"epoch {epoch:2d}: loss={loss:.4f}, mean_bal_acc={mean_score:.4f}",
              flush=True)
        if mean_score > best_score:
            best_score, best_epoch = mean_score, epoch
            stale = 0
        else:
            stale += 1
        if stale >= 4:
            break
    frozen = _probe_fold_scores(details, model_name, img_size)
    probe_mean = float(np.mean(list(frozen.values())))
    chosen_mode = "finetune" if best_score - probe_mean >= 0.01 else "probe"
    print(f"Fold 0 frozen mean balanced accuracy: {probe_mean:.4f}; "
          f"fine-tuned: {best_score:.4f}; mode: {chosen_mode}", flush=True)
    del net, heads
    _train_final(details, labels, model_name, img_size, chosen_mode,
                 best_epoch if chosen_mode == "finetune" else None,
                 best_metrics if chosen_mode == "finetune" else None)


def _train_final(details, labels, backbone, img_size, mode, epochs, finetune_scores=None):
    all_ids = list(labels.index)
    norm_mean, norm_std = _norm(backbone)
    if mode == "finetune":
        net, heads = build_model(backbone, img_size, pretrained=True)
        net.to(DEVICE); heads.to(DEVICE)
        train_loader = DataLoader(
            PhotoSet(all_ids, labels, make_train_tf(backbone, img_size)),
            batch_size=BATCH_SIZE, shuffle=True, num_workers=WORKERS, pin_memory=True,
        )
        optimizer = _optimizer(net, heads, backbone)
        scheduler = _scheduler(optimizer, epochs * len(train_loader), len(train_loader))
        losses = _make_loss(all_ids, labels)
        for epoch in range(epochs):
            loss = train_epoch(net, heads, train_loader, optimizer, scheduler, losses)
            print(f"Final all-data epoch {epoch + 1}/{epochs}: loss={loss:.4f}", flush=True)
    else:
        net, heads = build_model(backbone, img_size, pretrained=True)
        feature_path = (
            RUNS / "features" / f"{backbone.replace('.', '_')}_{img_size}.npy"
        )
        cache = np.load(feature_path, mmap_mode="r")
        all_ids = details["ai_ids"] + details["doctor_ids"]
        id_to_row = {pid: i for i, pid in enumerate(all_ids)}
        features = np.asarray(cache[[id_to_row[pid] for pid in all_ids]])
        for field, classes in FIELDS.items():
            y = np.asarray([classes.index(labels.loc[pid, field]) for pid in all_ids])
            c = details["results"][f"{backbone}|{img_size}"][field]["C"]
            pipe = make_pipeline(
                StandardScaler(),
                LogisticRegression(C=c, class_weight="balanced", max_iter=5000),
            )
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                pipe.fit(features, y)
            scaler, clf = pipe.named_steps["standardscaler"], pipe.named_steps["logisticregression"]
            weight = np.zeros((len(classes), features.shape[1]), dtype=np.float32)
            bias = np.full(len(classes), -1e4, dtype=np.float32)
            scaled_weight = clf.coef_ / scaler.scale_[None, :]
            scaled_bias = clf.intercept_ - np.sum(scaled_weight * scaler.mean_[None, :], axis=1)
            for row, class_index in enumerate(clf.classes_):
                weight[int(class_index)] = scaled_weight[row]
                bias[int(class_index)] = scaled_bias[row]
            heads[field].weight.data.copy_(torch.from_numpy(weight))
            heads[field].bias.data.copy_(torch.from_numpy(bias))

    # Held-out score of the method actually used: fold-0 fine-tuning, or the 5-fold frozen probe.
    heldout = finetune_scores or _probe_scores(details, backbone, img_size)
    doctor = {
        field: details["results"][f"{backbone}|{img_size}"][field]["doctor"]["bal_acc"]
        for field in FIELDS
    }
    checkpoint = {
        "net": {key: value.cpu() for key, value in net.state_dict().items()},
        "heads": {key: value.cpu() for key, value in heads.state_dict().items()},
        "fields": FIELDS,
        "backbone": backbone,
        "img_size": img_size,
        "mode": mode,
        "heldout_accuracy": heldout,
        "doctor_accuracy": doctor,
        "mean": list(norm_mean),
        "std": list(norm_std),
    }
    temporary = OUT_PATH.with_suffix(".tmp")
    torch.save(checkpoint, temporary)
    temporary.replace(OUT_PATH)
    print(f"Saved {OUT_PATH}", flush=True)


def main():
    _compare_and_train()


if __name__ == "__main__":
    main()
