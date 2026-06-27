from __future__ import annotations

import json
import os
import sqlite3
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import yaml
from PIL import Image

from models.experimental import attempt_load
from utils import torch_utils
from utils.datasets import letterbox
from utils.utils import check_img_size, non_max_suppression, scale_coords

try:
    import onnxruntime as ort
except ImportError:
    ort = None


PROJECT_ROOT = Path(__file__).resolve().parent
WORKSPACE_DIR = PROJECT_ROOT / "workspace"
EXPORTS_DIR = WORKSPACE_DIR / "exports"
INFERENCE_DIR = WORKSPACE_DIR / "inference"
DB_PATH = WORKSPACE_DIR / "smoke_workstation.db"
PREFERRED_PYTHON = Path(r"D:\Anaconda3\envs\pytorch\python.exe")
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def ensure_workspace() -> None:
    WORKSPACE_DIR.mkdir(exist_ok=True)
    EXPORTS_DIR.mkdir(exist_ok=True)
    INFERENCE_DIR.mkdir(exist_ok=True)


def now_text() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def get_python_executable() -> str:
    if PREFERRED_PYTHON.exists():
        return str(PREFERRED_PYTHON)
    return sys.executable


def normalize_device(device: str) -> str:
    value = (device or "auto").strip().lower()
    if value == "auto":
        return "0" if torch.cuda.is_available() else "cpu"
    if value != "cpu" and not torch.cuda.is_available():
        return "cpu"
    return device


def resolve_path(path_value: str | os.PathLike[str], base_dir: Path | None = None) -> Path:
    path = Path(path_value)
    if path.is_absolute():
        return path
    roots = []
    if base_dir is not None:
        roots.append(base_dir)
    roots.append(PROJECT_ROOT)
    for root in roots:
        candidate = (root / path).resolve()
        if candidate.exists():
            return candidate
    root = base_dir if base_dir is not None else PROJECT_ROOT
    return (root / path).resolve()


def list_images(images_dir: str | os.PathLike[str]) -> list[Path]:
    root = Path(images_dir)
    if not root.exists():
        return []
    return sorted([path for path in root.iterdir() if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES])


def guess_label_dir(images_dir: str | os.PathLike[str]) -> Path:
    image_root = Path(images_dir)
    parent = image_root.parent
    candidates = []
    for name in ("labels", "label"):
        candidate = parent / name
        if candidate.exists():
            txt_count = len(list(candidate.glob("*.txt")))
            candidates.append((txt_count, candidate))
    if candidates:
        candidates.sort(key=lambda item: item[0], reverse=True)
        return candidates[0][1]
    return parent / "labels"


def load_dataset_yaml(dataset_yaml: str | os.PathLike[str]) -> dict[str, Any]:
    yaml_path = Path(dataset_yaml)
    with yaml_path.open("r", encoding="utf-8") as handle:
        return yaml.load(handle, Loader=yaml.FullLoader) or {}


def save_dataset_yaml(dataset_yaml: str | os.PathLike[str], dataset: dict[str, Any]) -> None:
    yaml_path = Path(dataset_yaml)
    with yaml_path.open("w", encoding="utf-8") as handle:
        yaml.dump(dataset, handle, allow_unicode=True, sort_keys=False)


def get_class_names(dataset_yaml: str | os.PathLike[str]) -> list[str]:
    dataset = load_dataset_yaml(dataset_yaml)
    names = dataset.get("names", [])
    return [str(name) for name in names]


def update_class_names(dataset_yaml: str | os.PathLike[str], names: list[str]) -> list[str]:
    dataset = load_dataset_yaml(dataset_yaml)
    dataset["nc"] = len(names)
    dataset["names"] = list(names)
    save_dataset_yaml(dataset_yaml, dataset)
    return list(names)


def add_class_name(dataset_yaml: str | os.PathLike[str], class_name: str) -> list[str]:
    names = get_class_names(dataset_yaml)
    names.append(class_name.strip())
    return update_class_names(dataset_yaml, names)


def rename_class_name(dataset_yaml: str | os.PathLike[str], class_index: int, class_name: str) -> list[str]:
    names = get_class_names(dataset_yaml)
    names[class_index] = class_name.strip()
    return update_class_names(dataset_yaml, names)


def delete_class_name(dataset_yaml: str | os.PathLike[str], label_dir: str | os.PathLike[str], class_index: int) -> list[str]:
    names = get_class_names(dataset_yaml)
    names.pop(class_index)
    update_class_names(dataset_yaml, names)

    label_root = Path(label_dir)
    if label_root.exists():
        for label_file in label_root.glob("*.txt"):
            new_lines = []
            for raw_line in label_file.read_text(encoding="utf-8").splitlines():
                line = raw_line.strip()
                if not line:
                    continue
                parts = line.split()
                cls_id = int(float(parts[0]))
                if cls_id == class_index:
                    continue
                if cls_id > class_index:
                    cls_id -= 1
                parts[0] = str(cls_id)
                new_lines.append(" ".join(parts))
            label_file.write_text("\n".join(new_lines), encoding="utf-8")
    return names


def infer_images_dir_from_dataset(dataset_yaml: str | os.PathLike[str]) -> Path | None:
    yaml_path = Path(dataset_yaml)
    dataset = load_dataset_yaml(yaml_path)
    for key in ("train", "val", "test"):
        value = dataset.get(key)
        if not value:
            continue
        resolved = resolve_path(value, yaml_path.parent)
        if resolved.is_dir():
            return resolved
        if resolved.is_file() and resolved.suffix.lower() == ".txt":
            lines = [line.strip() for line in resolved.read_text(encoding="utf-8").splitlines() if line.strip()]
            if lines:
                return resolve_path(lines[0], resolved.parent).parent
    fallback = yaml_path.parent / "images"
    return fallback if fallback.exists() else None


def annotation_file_for_image(image_path: str | os.PathLike[str], label_dir: str | os.PathLike[str]) -> Path:
    return Path(label_dir) / f"{Path(image_path).stem}.txt"


def load_annotations(image_path: str | os.PathLike[str], label_dir: str | os.PathLike[str]) -> list[dict[str, Any]]:
    image_file = Path(image_path)
    label_file = annotation_file_for_image(image_file, label_dir)
    if not label_file.exists():
        return []

    with Image.open(image_file) as image:
        width, height = image.size
    boxes = []
    for line in label_file.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) != 5:
            continue
        class_id = int(float(parts[0]))
        cx, cy, bw, bh = map(float, parts[1:])
        x1 = max(0, int((cx - bw / 2.0) * width))
        y1 = max(0, int((cy - bh / 2.0) * height))
        x2 = min(width, int((cx + bw / 2.0) * width))
        y2 = min(height, int((cy + bh / 2.0) * height))
        boxes.append({"class_id": class_id, "x1": x1, "y1": y1, "x2": x2, "y2": y2})
    return boxes


def save_annotations(
    image_path: str | os.PathLike[str],
    label_dir: str | os.PathLike[str],
    boxes: list[dict[str, Any]],
) -> Path:
    image_file = Path(image_path)
    target_dir = Path(label_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    label_file = annotation_file_for_image(image_file, target_dir)
    with Image.open(image_file) as image:
        width, height = image.size

    lines = []
    for box in boxes:
        x1 = max(0.0, min(float(box["x1"]), width))
        y1 = max(0.0, min(float(box["y1"]), height))
        x2 = max(0.0, min(float(box["x2"]), width))
        y2 = max(0.0, min(float(box["y2"]), height))
        if x2 - x1 < 2 or y2 - y1 < 2:
            continue
        cx = ((x1 + x2) / 2.0) / width
        cy = ((y1 + y2) / 2.0) / height
        bw = (x2 - x1) / width
        bh = (y2 - y1) / height
        lines.append(f"{int(box['class_id'])} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")

    label_file.write_text("\n".join(lines), encoding="utf-8")
    return label_file


def compute_dataset_stats(
    images_dir: str | os.PathLike[str],
    label_dir: str | os.PathLike[str],
    class_names: list[str] | None = None,
) -> dict[str, Any]:
    image_files = list_images(images_dir)
    label_root = Path(label_dir)
    labeled_images = 0
    total_boxes = 0
    histogram = {index: 0 for index in range(len(class_names or []))}

    for image_file in image_files:
        boxes = load_annotations(image_file, label_root)
        if boxes:
            labeled_images += 1
            total_boxes += len(boxes)
        for box in boxes:
            histogram[box["class_id"]] = histogram.get(box["class_id"], 0) + 1

    return {
        "images": len(image_files),
        "labeled_images": labeled_images,
        "unlabeled_images": max(0, len(image_files) - labeled_images),
        "total_boxes": total_boxes,
        "class_histogram": histogram,
    }


def parse_training_results(results_file: str | os.PathLike[str]) -> dict[str, Any]:
    results_path = Path(results_file)
    if not results_path.exists():
        return {}

    rows = []
    for raw_line in results_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) < 15:
            continue
        try:
            epoch_index = int(parts[0].split("/")[0])
            precision, recall, map50, map5095, val_giou, val_obj, val_cls = map(float, parts[-7:])
        except (ValueError, IndexError):
            continue
        rows.append(
            {
                "epoch": epoch_index,
                "precision": precision,
                "recall": recall,
                "map50": map50,
                "map5095": map5095,
                "val_giou": val_giou,
                "val_obj": val_obj,
                "val_cls": val_cls,
            }
        )

    return {"latest": rows[-1] if rows else {}, "history": rows}


class WorkspaceDatabase:
    def __init__(self, db_path: str | os.PathLike[str] = DB_PATH):
        ensure_workspace()
        self.db_path = Path(db_path)
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.db_path)
        connection.row_factory = sqlite3.Row
        return connection

    def _initialize(self) -> None:
        with self._connect() as connection:
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS training_runs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_name TEXT,
                    data_path TEXT,
                    weights_path TEXT,
                    epochs INTEGER,
                    batch_size INTEGER,
                    img_size INTEGER,
                    lr REAL,
                    device TEXT,
                    started_at TEXT,
                    finished_at TEXT,
                    status TEXT,
                    precision REAL,
                    recall REAL,
                    map50 REAL,
                    map5095 REAL,
                    log_dir TEXT,
                    best_model_path TEXT,
                    last_model_path TEXT,
                    results_path TEXT,
                    plot_path TEXT
                );

                CREATE TABLE IF NOT EXISTS inference_runs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    model_path TEXT,
                    model_type TEXT,
                    source_path TEXT,
                    output_path TEXT,
                    detection_count INTEGER,
                    avg_conf REAL,
                    elapsed_ms REAL,
                    created_at TEXT,
                    details_json TEXT
                );

                CREATE TABLE IF NOT EXISTS export_runs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    source_model_path TEXT,
                    export_type TEXT,
                    output_path TEXT,
                    note TEXT,
                    created_at TEXT
                );
                """
            )

    def insert_training_run(self, record: dict[str, Any]) -> None:
        keys = ",".join(record.keys())
        placeholders = ",".join(["?"] * len(record))
        with self._connect() as connection:
            connection.execute(
                f"INSERT INTO training_runs ({keys}) VALUES ({placeholders})",
                tuple(record.values()),
            )

    def insert_inference_run(self, record: dict[str, Any]) -> None:
        keys = ",".join(record.keys())
        placeholders = ",".join(["?"] * len(record))
        with self._connect() as connection:
            connection.execute(
                f"INSERT INTO inference_runs ({keys}) VALUES ({placeholders})",
                tuple(record.values()),
            )

    def insert_export_run(self, record: dict[str, Any]) -> None:
        keys = ",".join(record.keys())
        placeholders = ",".join(["?"] * len(record))
        with self._connect() as connection:
            connection.execute(
                f"INSERT INTO export_runs ({keys}) VALUES ({placeholders})",
                tuple(record.values()),
            )

    def recent_training_runs(self, limit: int = 8) -> list[dict[str, Any]]:
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT run_name, status, map50, map5095, finished_at
                FROM training_runs
                ORDER BY id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [dict(row) for row in rows]

    def recent_inference_runs(self, limit: int = 8) -> list[dict[str, Any]]:
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT model_type, source_path, detection_count, avg_conf, created_at
                FROM inference_runs
                ORDER BY id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [dict(row) for row in rows]


@dataclass
class Detection:
    class_id: int
    class_name: str
    confidence: float
    bbox: tuple[int, int, int, int]


def _draw_detection(image: np.ndarray, detection: Detection) -> None:
    x1, y1, x2, y2 = detection.bbox
    color = (25, 118, 210)
    cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
    text = f"{detection.class_name} {detection.confidence:.2f}"
    cv2.rectangle(image, (x1, max(0, y1 - 26)), (x1 + 180, y1), color, -1)
    cv2.putText(image, text, (x1 + 6, max(18, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)


class TorchDetector:
    def __init__(self, model_path: str | os.PathLike[str], device: str = "auto", conf: float = 0.35, iou: float = 0.45):
        self.model_path = str(model_path)
        self.device_name = normalize_device(device)
        self.device = torch_utils.select_device(self.device_name)
        self.model = attempt_load(self.model_path, map_location=self.device)
        self.img_size = check_img_size(640, s=int(self.model.stride.max()))
        self.conf = conf
        self.iou = iou
        self.use_half = self.device.type != "cpu"
        if self.use_half:
            self.model.half()
        self.names = self.model.module.names if hasattr(self.model, "module") else getattr(self.model, "names", ["smoke"])

    def predict(self, image_path: str | os.PathLike[str]) -> tuple[np.ndarray, list[Detection], float]:
        image = cv2.imread(str(image_path))
        if image is None:
            raise FileNotFoundError(f"无法读取图片: {image_path}")

        input_image = letterbox(image, new_shape=self.img_size)[0]
        input_image = input_image[:, :, ::-1].transpose(2, 0, 1)
        input_image = np.ascontiguousarray(input_image)

        tensor = torch.from_numpy(input_image).to(self.device)
        tensor = tensor.half() if self.use_half else tensor.float()
        tensor /= 255.0
        tensor = tensor.unsqueeze(0)

        start = time.time()
        with torch.no_grad():
            prediction = self.model(tensor, augment=False)[0]
            if prediction.ndim == 3 and prediction.shape[1] < prediction.shape[2]:
                prediction = prediction.permute(0, 2, 1).contiguous()
            prediction = non_max_suppression(prediction, self.conf, self.iou)
        elapsed_ms = (time.time() - start) * 1000.0

        rendered = image.copy()
        detections: list[Detection] = []
        for det in prediction:
            if det is None or not len(det):
                continue
            det[:, :4] = scale_coords(tensor.shape[2:], det[:, :4], image.shape).round()
            for *xyxy, conf, cls in det.tolist():
                detection = Detection(
                    class_id=int(cls),
                    class_name=str(self.names[int(cls)]),
                    confidence=float(conf),
                    bbox=(int(xyxy[0]), int(xyxy[1]), int(xyxy[2]), int(xyxy[3])),
                )
                detections.append(detection)
                _draw_detection(rendered, detection)
        return rendered, detections, elapsed_ms


class OnnxDetector:
    def __init__(self, model_path: str | os.PathLike[str], device: str = "cpu", conf: float = 0.35, iou: float = 0.45):
        if ort is None:
            raise RuntimeError("当前环境未安装 onnxruntime，无法运行 ONNX 推理。")
        providers = ["CPUExecutionProvider"]
        if normalize_device(device) != "cpu" and "CUDAExecutionProvider" in ort.get_available_providers():
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        self.session = ort.InferenceSession(str(model_path), providers=providers)
        model_input = self.session.get_inputs()[0]
        self.input_name = model_input.name
        self.img_size = 640
        if len(model_input.shape) >= 4 and isinstance(model_input.shape[2], int):
            self.img_size = int(model_input.shape[2])
        self.conf = conf
        self.iou = iou

    def predict(self, image_path: str | os.PathLike[str]) -> tuple[np.ndarray, list[Detection], float]:
        image = cv2.imread(str(image_path))
        if image is None:
            raise FileNotFoundError(f"无法读取图片: {image_path}")

        input_image = letterbox(image, new_shape=(self.img_size, self.img_size), auto=False)[0]
        input_image = input_image[:, :, ::-1].transpose(2, 0, 1)
        input_image = np.ascontiguousarray(input_image).astype(np.float32) / 255.0
        input_image = np.expand_dims(input_image, axis=0)

        start = time.time()
        outputs = self.session.run(None, {self.input_name: input_image})
        elapsed_ms = (time.time() - start) * 1000.0

        prediction = torch.from_numpy(outputs[0])
        if prediction.ndim == 3 and prediction.shape[1] < prediction.shape[2]:
            prediction = prediction.permute(0, 2, 1).contiguous()
        prediction = non_max_suppression(prediction, self.conf, self.iou)

        rendered = image.copy()
        detections: list[Detection] = []
        for det in prediction:
            if det is None or not len(det):
                continue
            det[:, :4] = scale_coords(input_image.shape[2:], det[:, :4], image.shape).round()
            for *xyxy, conf, cls in det.tolist():
                detection = Detection(
                    class_id=int(cls),
                    class_name=f"class_{int(cls)}",
                    confidence=float(conf),
                    bbox=(int(xyxy[0]), int(xyxy[1]), int(xyxy[2]), int(xyxy[3])),
                )
                detections.append(detection)
                _draw_detection(rendered, detection)
        return rendered, detections, elapsed_ms


def create_detector(model_path: str | os.PathLike[str], device: str = "auto", conf: float = 0.35, iou: float = 0.45):
    suffix = Path(model_path).suffix.lower()
    if suffix == ".onnx":
        return OnnxDetector(model_path, device=device, conf=conf, iou=iou)
    return TorchDetector(model_path, device=device, conf=conf, iou=iou)


def save_rendered_inference(source_image: str | os.PathLike[str], rendered_image: np.ndarray, model_path: str | os.PathLike[str]) -> Path:
    ensure_workspace()
    stem = Path(source_image).stem
    model_stem = Path(model_path).stem
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = INFERENCE_DIR / f"{stem}_{model_stem}_{timestamp}.jpg"
    cv2.imwrite(str(output_path), rendered_image)
    return output_path


def export_fp16_model(source_model: str | os.PathLike[str], output_path: str | os.PathLike[str]) -> Path:
    source_path = Path(source_model)
    target_path = Path(output_path)
    target_path.parent.mkdir(parents=True, exist_ok=True)

    checkpoint = torch.load(source_path, map_location=torch.device("cpu"), weights_only=False)
    model = checkpoint["model"]
    model.half()
    checkpoint["model"] = model
    torch.save(checkpoint, target_path)
    return target_path


def export_onnx_model(source_model: str | os.PathLike[str], output_path: str | os.PathLike[str], img_size: int = 640) -> Path:
    try:
        import onnx
    except ImportError as exc:
        raise RuntimeError("当前环境未安装 onnx，请先安装后再导出 ONNX。") from exc

    source_path = Path(source_model)
    target_path = Path(output_path)
    target_path.parent.mkdir(parents=True, exist_ok=True)

    checkpoint = torch.load(source_path, map_location=torch.device("cpu"), weights_only=False)
    model = checkpoint["model"].float().fuse().eval()

    class OnnxExportWrapper(torch.nn.Module):
        def __init__(self, wrapped_model: torch.nn.Module):
            super().__init__()
            self.wrapped_model = wrapped_model

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            prediction = self.wrapped_model(x)
            if isinstance(prediction, tuple):
                return prediction[0]
            return prediction

    export_model = OnnxExportWrapper(model).eval()

    dummy = torch.zeros((1, 3, img_size, img_size), dtype=torch.float32)
    with torch.no_grad():
        torch.onnx.export(
            export_model,
            dummy,
            str(target_path),
            verbose=False,
            opset_version=12,
            input_names=["images"],
            output_names=["output"],
        )
    onnx_model = onnx.load(str(target_path))
    onnx.checker.check_model(onnx_model)
    return target_path


def detections_to_json(detections: list[Detection]) -> str:
    payload = [
        {
            "class_id": detection.class_id,
            "class_name": detection.class_name,
            "confidence": round(detection.confidence, 4),
            "bbox": detection.bbox,
        }
        for detection in detections
    ]
    return json.dumps(payload, ensure_ascii=False)
