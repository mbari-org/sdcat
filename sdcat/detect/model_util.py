import json
import os
from pathlib import Path
from typing import Optional

from sahi import AutoDetectionModel
from huggingface_hub import hf_hub_download

from sdcat.logger import info


def load_category_names_from_coco(coco_json_path: str) -> list:
    """
    Load category names from a COCO format JSON file.

    Args:
        coco_json_path: Path to the COCO JSON file

    Returns:
        list: A list of category names ordered by ID, e.g., ["cat", "dog"]
    """
    with open(coco_json_path, "r") as f:
        coco_data = json.load(f)

    categories = coco_data.get("categories", [])
    # Sort by ID to ensure correct indexing
    categories.sort(key=lambda x: x["id"])
    return [cat["name"] for cat in categories]


def find_coco_json(model_path: str) -> Optional[str]:
    """
    Search for a coco.json file in the same directory as the model checkpoint.

    Args:
        model_path: Path to the model checkpoint file (.pth, .pt, etc.)

    Returns:
        str: Path to coco.json if found, None otherwise
    """
    model_dir = Path(model_path).parent
    coco_json_path = model_dir / "coco.json"
    if coco_json_path.exists():
        return str(coco_json_path)
    return None


def create_model(model: str, conf: float, device: str, model_type=None):
    """
    Utility to determine the model type, model path, and create a detection model using SAHI.

    Args:
        model (str): The name of the model to use. Can be a predefined name or a local file path.
        conf (float): Confidence threshold for the model.
        device (str): The device to run the model on ('cpu', 'cuda', etc.).
        model_type (str): The type of model to use (e.g., 'ultralytics', 'onnx'). If None, will auto-detect

    Returns:
        detection_model: An instance of the AutoDetectionModel.
    """

    # Check if the provided model is a local file path
    category_names = None
    if os.path.exists(model):
        if not os.path.isdir(model):
            raise ValueError(f"Model path is not a directory: {model}")

        pt_files = [f for f in os.listdir(model) if f.endswith((".pt", ".pth"))]
        if not pt_files:
            raise ValueError(f"No .pt or .pth file found in directory: {model}")

        if model_type is None:
            raise ValueError(
                f"Could not determine model type from directory name: {model}. "
                "Try the --model-type option, e.g., --model-type onnx, --model-type ultralytics, etc."
            )

        model_path = str(Path(model) / pt_files[0])

        # Search for coco.json in the same directory for category names
        coco_json_path = find_coco_json(model_path)
        if coco_json_path:
            info(f"Found category names in {coco_json_path}")
            category_names = load_category_names_from_coco(coco_json_path)

        # Build kwargs for local models
        kwargs = {
            "model_type": model_type,
            "model_path": model_path,
            "confidence_threshold": conf,
            "device": device,
        }
        if category_names:
            kwargs["category_names"] = category_names

        return AutoDetectionModel.from_pretrained(**kwargs)

    # Predefined model mapping
    model_map = {
        "hustvl/yolos-small": {
            "model_type": "huggingface",
            "model_path": "hustvl/yolos-small",
            "config_path": "hustvl/yolos-small",
            "image_processor": "hustvl/yolos-small",
        },
        "hustvl/yolos-tiny": {
            "model_type": "huggingface",
            "model_path": "hustvl/yolos-tiny",
            "config_path": "hustvl/yolos-tiny",
            "image_processor": "hustvl/yolos-tiny",
        },
        "MBARI-org/i2MAP-rfdetrl": {
            "model_type": "onnx",
            "model_path": lambda: hf_hub_download("MBARI-org/i2MAP-rfdetrl", "rfdetrl.onnx"),
            "config_path": lambda: hf_hub_download("MBARI-org/i2MAP-rfdetrl", "training_config.json"),
        },
        "MBARI-org/i2MAP-rfdetrl-slice": {
            "model_type": "onnx",
            "model_path": lambda: hf_hub_download("MBARI-org/i2MAP-rfdetrl-slice", "rfdetrl-20161128.onnx"),
            "config_path": lambda: hf_hub_download("MBARI-org/i2MAP-rfdetrl-slice", "training_config.json"),
        },
        "MBARI-org/rf-detrNano-detect-v0": {
            "model_type": "onnx",
            "model_path": lambda: hf_hub_download("MBARI-org/rf-detrNano-detect-v0", "rfdetr-nano.onnx"),
            "config_path": lambda: hf_hub_download("MBARI-org/rf-detrNano-detect-v0", "training_config.json"),
        },
        "MBARI-org/mbari-1m-single-class-yolo26s": {
            "model_type": "ultralytics",
            "model_path": lambda: hf_hub_download("MBARI-org/mbari-1m-single-class-yolo26s", "mbari-1m-single-class-yolo26s.pt")
        }
    }

    if model not in model_map:
        raise ValueError(
            f"Unknown model: {model}. Available models: {list(model_map.keys())}, "
            f"or provide a local file path. You can also use the --model-type option to specify the model type."
        )

    model_info = model_map[model]
    model_type = model_info["model_type"]
    model_path = model_info.get("model_path", None)

    if callable(model_path):  # If the path is a function (e.g., requires download)
        model_path = model_path()

    config_path = model_info.get("config_path", None)
    image_processor_name = model_info.get("image_processor", None)

    # Handle ONNX models via onnxruntime
    if model_type == "onnx":
        from sdcat.detect.onnx_model import OnnxDetectionModel
        cfg = model_map[model]["config_path"]
        config_path = cfg() if callable(cfg) else cfg
        return OnnxDetectionModel(model_path=model_path, device=device, confidence_threshold=conf, config_path=config_path)

    # Build kwargs for AutoDetectionModel (for other model types)
    kwargs = {
        "model_type": model_type,
        "confidence_threshold": conf,
        "device": device,
    }

    if model_path:
        kwargs["model_path"] = model_path
    if config_path:
        kwargs["config_path"] = config_path
    if image_processor_name:
        from transformers import AutoImageProcessor
        # HuggingFace models require an image processor
        image_processor = AutoImageProcessor.from_pretrained(image_processor_name)
        kwargs["image_processor"] = image_processor

    detection_model = AutoDetectionModel.from_pretrained(**kwargs)

    return detection_model
