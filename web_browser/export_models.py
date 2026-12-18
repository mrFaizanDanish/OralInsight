"""Turns the app's PyTorch models into ONNX files for the browser and writes models.json about them.

    python web_browser/export_models.py OUT_FOLDER

Every file takes plain pictures (0-255) and gives finished scores: normalising, the mirrored second
look and the sigmoid/softmax are inside the model, so the browser cannot do them differently. Weights are stored with 16 bits, as
in the app's own model files, and used with 32 bits: half the download for the same answers.
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import onnx
import torch

APP = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(APP / "web"), str(APP)]

import engine  # noqa: E402
import tooth_pipeline as tp  # noqa: E402

OPSET = 18


class Pictures(torch.nn.Module):
    """0-255 pictures to the normalised form a model was trained on."""

    def __init__(self, mean, std):
        super().__init__()
        self.register_buffer("mean", torch.tensor(mean).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(std).view(1, 3, 1, 1))

    def forward(self, x):
        return (x / 255 - self.mean) / self.std


class Lesions(torch.nn.Module):
    def __init__(self, model, ckpt):
        super().__init__()
        self.prepare, self.model = Pictures(ckpt["mean"], ckpt["std"]), model
        self.names, self.flip = [n for n in ckpt["targets"] if n in tp.LESION_KEYS], bool(ckpt.get("flip_average"))

    def look(self, x, types):
        binary, grades = self.model(x, types)
        return torch.cat([torch.stack([torch.sigmoid(binary[n]) for n in self.names], 1), torch.softmax(grades, 1)], 1)

    def forward(self, images, types):
        x = self.prepare(images)
        scores = self.look(x, types)
        return (scores + self.look(torch.flip(x, [3]), types)) / 2 if self.flip else scores


class WholePhoto(torch.nn.Module):
    def __init__(self, net, heads, mean, std):
        super().__init__()
        self.prepare, self.net, self.heads = Pictures(mean, std), net, heads

    def forward(self, images):
        x = self.prepare(images)
        one, two = self.net(x), self.net(torch.flip(x, [3]))
        return torch.cat([(torch.softmax(h(one), 1) + torch.softmax(h(two), 1)) / 2 for h in self.heads.values()], 1)


def halve(graph):
    """Stores the weights with 16 bits and lets the model turn them back into 32 bits when it starts."""
    casts, kept = [], []
    for item in graph.graph.initializer:
        values = onnx.numpy_helper.to_array(item) if item.data_type == onnx.TensorProto.FLOAT else np.zeros(0)
        half = values.astype(np.float16)
        if values.size < 1024 or not np.isfinite(half).all():
            kept.append(item)
            continue
        kept.append(onnx.numpy_helper.from_array(half, item.name + "_half"))
        casts.append(onnx.helper.make_node("Cast", [item.name + "_half"], [item.name], to=onnx.TensorProto.FLOAT))
    nodes = casts + list(graph.graph.node)
    del graph.graph.initializer[:], graph.graph.node[:]
    graph.graph.initializer.extend(kept)
    graph.graph.node.extend(nodes)
    return graph


def save(model, inputs, names, dynamic, path):
    torch.onnx.export(model.eval().cpu().float(), inputs, str(path), input_names=names, output_names=["scores"],
                      dynamic_shapes=dynamic, opset_version=OPSET, dynamo=True, external_data=False, verbose=False)
    onnx.save(halve(onnx.load(str(path))), str(path))
    onnx.checker.check_model(str(path))


def add_photo_features(graph):
    """A second output "features": what tooth_pipeline.photo_features() reads, the mean and maximum of each channel of the
    last backbone layer."""
    ends = [node.output[0] for node in graph.graph.node if node.name.startswith(f"/model.{tp.BACKBONE_END}/")]
    if not ends:
        raise SystemExit("the last backbone layer of the detector was not found in the ONNX file")
    number = lambda name, values: onnx.helper.make_tensor(name, onnx.TensorProto.INT64, [len(values)], values)
    graph.graph.initializer.extend([number("photo_places", [2, 3]), number("photo_flat", [-1])])
    make = onnx.helper.make_node
    graph.graph.node.extend([
        make("ReduceMean", [ends[-1], "photo_places"], ["photo_mean"], keepdims=0), make("ReduceMax", [ends[-1], "photo_places"], ["photo_max"], keepdims=0),
        make("Concat", ["photo_mean", "photo_max"], ["photo_both"], axis=1), make("Reshape", ["photo_both", "photo_flat"], ["features"])])
    graph.graph.output.append(onnx.helper.make_tensor_value_info("features", onnx.TensorProto.FLOAT, [None]))


def export_detector(out):
    """Boxes and class scores, and the description of the photo: the tooth outlines are not used by the app."""
    from ultralytics import YOLO
    source = APP / "models" / "tooth_detector.pt"
    model = YOLO(str(source))
    size = model.overrides.get("imgsz", 640)
    size = int(size[0] if isinstance(size, (list, tuple)) else size)
    made = Path(model.export(format="onnx", imgsz=size, dynamic=True, simplify=True, opset=OPSET, device="cpu"))
    graph = onnx.load(str(made))
    made.unlink()
    first, output = graph.graph.input[0].name, graph.graph.output[0].name
    add_photo_features(graph)
    whole = out / "whole.onnx"
    onnx.save(graph, str(whole))
    onnx.utils.extract_model(str(whole), str(out / "detector.onnx"), [first], [output, "features"])
    onnx.save(halve(onnx.load(str(out / "detector.onnx"))), str(out / "detector.onnx"))
    whole.unlink()
    return {"file": "detector.onnx", "size": size, "input": first, "output": output, "classes": list(tp.FDI_CLASSES)}


def main(out):
    out.mkdir(parents=True, exist_ok=True)
    torch.set_grad_enabled(False)
    about = {"detector": export_detector(out), "lesions": []}
    members, _ = engine.get_lesion_models()
    batch = torch.export.Dim("teeth", min=1, max=64)
    for number, (model, _, ckpt) in enumerate(members, 1):
        size, wrapped = ckpt["img_size"], Lesions(model, ckpt)
        path = out / f"lesions_{number}.onnx"
        save(wrapped, (torch.rand(2, 3, size, size) * 255, torch.eye(3)[:2]), ["images", "types"], ({0: batch}, {0: batch}), path)
        about["lesions"].append({"file": path.name, "size": size, "names": wrapped.names, "grades": list(ckpt["multiclass_classes"])})
    net, heads, _ = engine.get_photo_model()
    ckpt = torch.load(engine.PHOTO_MODEL, map_location="cpu", weights_only=False)
    size = ckpt["img_size"]
    save(WholePhoto(net, heads, ckpt["mean"], ckpt["std"]), (torch.rand(1, 3, size, size) * 255,), ["images"], None, out / "photo.onnx")
    about["photo"] = {"file": "photo.onnx", "size": size, "mean": list(ckpt["mean"]),
                      "fields": {field: list(engine.FIELDS[field]) for field in heads}}
    for item in (about["detector"], about["photo"], *about["lesions"]):
        data = (out / item["file"]).read_bytes()
        item["bytes"], item["sha256"] = len(data), hashlib.sha256(data).hexdigest()
    (out / "models.json").write_text(json.dumps(about, indent=1))
    for path in sorted(out.iterdir()):
        print(f"{path.name:20s} {path.stat().st_size / 1e6:8.1f} MB")


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
