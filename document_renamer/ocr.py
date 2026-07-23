from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
import threading
from functools import lru_cache
from pathlib import Path
from statistics import median

import cv2
import numpy as np

from .models import OCRLine
from .normalization import normalize_text

try:
    from omegaconf import OmegaConf
except ImportError:
    OmegaConf = None

try:
    import onnxruntime as ort
except ImportError:
    ort = None

try:
    from rapidocr import RapidOCR
except ImportError:
    RapidOCR = None


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "rapidocr_config.yml"
DEFAULT_MODEL_ROOT = PROJECT_ROOT / "models"
DOC_ORIENTATION_MODEL_PATH = (
    DEFAULT_MODEL_ROOT / "PP-LCNet_x1_0_doc_ori_onnx" / "inference.onnx"
)
GENERATED_CONFIG_DIR = PROJECT_ROOT / ".cache" / "rapidocr"
OCR_RESULT_CACHE_DIR = PROJECT_ROOT / ".cache" / "ocr-results"
OCR_CACHE_VERSION = 4
DOC_ORIENTATION_LABELS = (0, 90, 180, 270)
DOC_ORIENTATION_CONFIDENCE_THRESHOLD = 0.65
RUSSIAN_LANG_HINTS = ("rus", "ru", "cyr", "kk", "kaz", "uk", "be", "bg", "sr")
V6_REC_KEY_FILES = ("dict.txt", "keys.txt", "ppocr_keys_v1.txt")
ESLAV_REC_KEY_FILES = ("ppocrv5_eslav_dict.txt", "dict.txt", "keys.txt")
CYRILLIC_REC_KEY_FILES = (
    "ppocrv5_cyrillic_dict.txt",
    "cyrillic_dict.txt",
    "dict.txt",
    "keys.txt",
    "ppocr_keys_v1.txt",
)
DET_MODEL_CANDIDATES = (
    DEFAULT_MODEL_ROOT / "PP-OCRv6_medium_det_onnx" / "inference.onnx",
    DEFAULT_MODEL_ROOT / "PP-OCRv6_medium_det_onnx" / "PP-OCRv6_det_medium.onnx",
    DEFAULT_MODEL_ROOT / "PP-OCRv6_small_det_onnx" / "inference.onnx",
    DEFAULT_MODEL_ROOT / "PP-OCRv6_mobile_det_onnx" / "inference.onnx",
)
CLS_MODEL_CANDIDATES = (
    DEFAULT_MODEL_ROOT / "ch_ppocr_mobile_v2.0_cls_mobile.onnx",
    DEFAULT_MODEL_ROOT / "PP-LCNet_x0_25_textline_ori_onnx" / "inference.onnx",
    DEFAULT_MODEL_ROOT / "PP-LCNet_x0_25_textline_ori" / "inference.onnx",
    DEFAULT_MODEL_ROOT / "PP-OCRv4_mobile_cls_onnx" / "inference.onnx",
    DEFAULT_MODEL_ROOT / "ch_ppocr_mobile_v2.0_cls_mobile" / "inference.onnx",
)
V6_REC_MODEL_CANDIDATES = (
    DEFAULT_MODEL_ROOT / "PP-OCRv6_medium_rec_onnx" / "inference.onnx",
    DEFAULT_MODEL_ROOT / "PP-OCRv6_small_rec_onnx" / "inference.onnx",
    DEFAULT_MODEL_ROOT / "PP-OCRv6_mobile_rec_onnx" / "inference.onnx",
)
V6_REC_DIR_CANDIDATES = tuple(path.parent for path in V6_REC_MODEL_CANDIDATES)
ESLAV_REC_MODEL_CANDIDATES = (
    DEFAULT_MODEL_ROOT / "eslav_PP-OCRv5_mobile_rec_onnx" / "inference.onnx",
    DEFAULT_MODEL_ROOT / "eslav_PP-OCRv5_mobile_rec" / "inference.onnx",
)
CYRILLIC_REC_MODEL_CANDIDATES = (
    DEFAULT_MODEL_ROOT / "cyrillic_PP-OCRv5_mobile_rec" / "inference.onnx",
    DEFAULT_MODEL_ROOT / "cyrillic_PP-OCRv5_mobile_rec_onnx" / "inference.onnx",
    DEFAULT_MODEL_ROOT / "PP-OCRv5_cyrillic_mobile_rec_onnx" / "inference.onnx",
)
CYRILLIC_REC_DIR_CANDIDATES = tuple(path.parent for path in CYRILLIC_REC_MODEL_CANDIDATES)
ESLAV_REC_DIR_CANDIDATES = tuple(path.parent for path in ESLAV_REC_MODEL_CANDIDATES)


@dataclass(slots=True)
class OCRVariant:
    name: str
    image: np.ndarray
    rotation: int = 0


def _rotate_image(image, angle: float):
    height, width = image.shape[:2]
    center = (width / 2, height / 2)
    matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
    return cv2.warpAffine(
        image,
        matrix,
        (width, height),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(255, 255, 255),
    )


def _rotate_right_angle(image, angle: int):
    normalized = angle % 360
    if normalized == 0:
        return image.copy()
    if normalized == 90:
        return cv2.rotate(image, cv2.ROTATE_90_COUNTERCLOCKWISE)
    if normalized == 180:
        return cv2.rotate(image, cv2.ROTATE_180)
    if normalized == 270:
        return cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)
    raise ValueError(f"Unsupported right-angle rotation: {angle}")


def _estimate_skew_angle(gray_image) -> float:
    blurred = cv2.GaussianBlur(gray_image, (5, 5), 0)
    binary = cv2.adaptiveThreshold(
        blurred,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        31,
        11,
    )
    coords = np.column_stack(np.where(binary > 0))
    if len(coords) < 100:
        return 0.0
    angle = cv2.minAreaRect(coords)[-1]
    if angle < -45:
        angle = 90 + angle
    if abs(angle) < 0.3 or abs(angle) > 15:
        return 0.0
    return float(angle)


def _load_image(image_path: Path):
    image = cv2.imread(str(image_path))
    if image is None:
        raise ValueError(f"Cannot read image: {image_path}")
    return image


def _resize_for_ocr(image):
    height, width = image.shape[:2]
    del height

    if width < 2000:
        scale = 2000 / width
        image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    return image


def _deskew_image(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    angle = _estimate_skew_angle(gray)
    if angle:
        image = _rotate_image(image, angle)
    return image


def _add_ocr_border(image):
    image = cv2.copyMakeBorder(
        image,
        20,
        20,
        20,
        20,
        borderType=cv2.BORDER_CONSTANT,
        value=(255, 255, 255),
    )
    return image


def _gray_to_bgr(gray_image):
    return cv2.cvtColor(gray_image, cv2.COLOR_GRAY2BGR)


def _enhance_contrast(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.4, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)
    return _gray_to_bgr(enhanced)


def _sharpen_image(image):
    blurred = cv2.GaussianBlur(image, (0, 0), 1.2)
    return cv2.addWeighted(image, 1.35, blurred, -0.35, 0)


def _binarize_image(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)
    denoised = cv2.GaussianBlur(enhanced, (3, 3), 0)
    binary = cv2.adaptiveThreshold(
        denoised,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        35,
        11,
    )
    return _gray_to_bgr(binary)


def preprocess_image(image_path: Path):
    """Prepare a high-resolution deskewed source image for OCR."""
    image = _load_image(image_path)
    image = _resize_for_ocr(image)
    image = _deskew_image(image)
    image = _add_ocr_border(image)
    return image


def _prepare_document_orientation_input(image: np.ndarray) -> np.ndarray:
    height, width = image.shape[:2]
    scale = 256.0 / max(min(height, width), 1)
    resized_width = max(int(round(width * scale)), 224)
    resized_height = max(int(round(height * scale)), 224)
    resized = cv2.resize(
        image,
        (resized_width, resized_height),
        interpolation=cv2.INTER_LINEAR,
    )
    left = (resized_width - 224) // 2
    top = (resized_height - 224) // 2
    cropped = resized[top : top + 224, left : left + 224]
    rgb = cv2.cvtColor(cropped, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    mean = np.asarray((0.485, 0.456, 0.406), dtype=np.float32)
    std = np.asarray((0.229, 0.224, 0.225), dtype=np.float32)
    normalized = (rgb - mean) / std
    return np.transpose(normalized, (2, 0, 1))[None, ...].astype(np.float32)


@lru_cache(maxsize=1)
def _get_document_orientation_session():
    if ort is None:
        raise RuntimeError("onnxruntime is required for document orientation classification")
    if not DOC_ORIENTATION_MODEL_PATH.exists():
        raise FileNotFoundError(f"Document orientation model is missing: {DOC_ORIENTATION_MODEL_PATH}")
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    return ort.InferenceSession(
        str(DOC_ORIENTATION_MODEL_PATH),
        sess_options=options,
        providers=["CPUExecutionProvider"],
    )


def classify_document_orientation(image: np.ndarray) -> tuple[int, float]:
    """Return the corrective counter-clockwise rotation and classifier confidence."""
    session = _get_document_orientation_session()
    input_name = session.get_inputs()[0].name
    raw_scores = np.asarray(
        session.run(None, {input_name: _prepare_document_orientation_input(image)})[0],
        dtype=np.float32,
    ).reshape(-1)
    if raw_scores.size != len(DOC_ORIENTATION_LABELS):
        raise RuntimeError(f"Unexpected orientation classifier output shape: {raw_scores.shape}")
    raw_sum = float(np.sum(raw_scores))
    if np.all(raw_scores >= 0.0) and abs(raw_sum - 1.0) <= 1e-3:
        probabilities = raw_scores
    else:
        shifted = raw_scores - float(np.max(raw_scores))
        probabilities = np.exp(shifted)
        probabilities /= max(float(np.sum(probabilities)), 1e-8)
    best_index = int(np.argmax(probabilities))
    return DOC_ORIENTATION_LABELS[best_index], float(probabilities[best_index])


def _build_ocr_variants(image) -> list[OCRVariant]:
    contrast = _enhance_contrast(image)
    variants = [
        OCRVariant(name="base", image=image, rotation=0),
        OCRVariant(name="contrast", image=contrast, rotation=0),
        OCRVariant(name="sharpen", image=_sharpen_image(contrast), rotation=0),
        OCRVariant(name="binary", image=_binarize_image(image), rotation=0),
    ]
    return variants


def _is_truthy(value: str | None) -> bool:
    return (value or "").strip().lower() in {"1", "true", "yes", "on"}


def _is_russian_like(lang: str) -> bool:
    normalized = lang.lower()
    return any(token in normalized for token in RUSSIAN_LANG_HINTS)


def _path_from_env(name: str) -> Path | None:
    raw_value = os.getenv(name)
    if not raw_value:
        return None
    candidate = Path(raw_value).expanduser()
    return candidate if candidate.exists() else None


def _first_env_path(*names: str) -> Path | None:
    for name in names:
        candidate = _path_from_env(name)
        if candidate is not None:
            return candidate
    return None


def _pick_existing_path(*candidates: Path) -> Path | None:
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


def _dedupe_paths(paths: tuple[Path, ...] | list[Path]) -> list[Path]:
    seen: set[Path] = set()
    unique: list[Path] = []
    for path in paths:
        if path in seen:
            continue
        seen.add(path)
        unique.append(path)
    return unique


def _pick_named_file(directories: tuple[Path, ...] | list[Path], filenames: tuple[str, ...]) -> Path | None:
    for directory in _dedupe_paths(directories):
        for filename in filenames:
            candidate = directory / filename
            if candidate.exists():
                return candidate
    return None


def _resolve_rec_bundle(
    *,
    env_model_names: tuple[str, ...],
    env_key_names: tuple[str, ...],
    model_candidates: tuple[Path, ...],
    extra_key_dirs: tuple[Path, ...],
    key_filenames: tuple[str, ...],
) -> tuple[Path | None, Path | None]:
    model_path = _first_env_path(*env_model_names) or _pick_existing_path(*model_candidates)
    keys_path = _first_env_path(*env_key_names)
    if keys_path is None:
        key_dirs: list[Path] = []
        if model_path is not None:
            key_dirs.append(model_path.parent)
        key_dirs.extend(extra_key_dirs)
        keys_path = _pick_named_file(key_dirs, key_filenames)
    return model_path, keys_path


def _infer_model_type(path: Path | None, default: str) -> str:
    if path is None:
        return default
    normalized = path.as_posix().lower()
    for value in ("server", "medium", "small", "mobile", "tiny"):
        if value in normalized:
            return value
    return default


def _resolve_det_model_path() -> Path | None:
    return _first_env_path("DOCUMENT_RENAMER_RAPIDOCR_DET_MODEL") or _pick_existing_path(*DET_MODEL_CANDIDATES)


def _resolve_cls_model_path() -> Path | None:
    return _first_env_path("DOCUMENT_RENAMER_RAPIDOCR_CLS_MODEL") or _pick_existing_path(*CLS_MODEL_CANDIDATES)


def _infer_cls_ocr_version(path: Path | None) -> str:
    if path is None:
        return "PP-OCRv4"
    normalized = path.as_posix().lower()
    if "textline_ori" in normalized or "pp-ocrv5" in normalized:
        return "PP-OCRv5"
    return "PP-OCRv4"


def _resolve_local_ru_v6_rec() -> tuple[Path | None, Path | None]:
    return _resolve_rec_bundle(
        env_model_names=("DOCUMENT_RENAMER_RAPIDOCR_RU_REC_MODEL",),
        env_key_names=("DOCUMENT_RENAMER_RAPIDOCR_RU_REC_KEYS",),
        model_candidates=V6_REC_MODEL_CANDIDATES,
        extra_key_dirs=V6_REC_DIR_CANDIDATES,
        key_filenames=V6_REC_KEY_FILES,
    )


def _resolve_eslav_fallback() -> tuple[Path | None, Path | None]:
    return _resolve_rec_bundle(
        env_model_names=(
            "DOCUMENT_RENAMER_RAPIDOCR_ESLAV_REC_MODEL",
            "DOCUMENT_RENAMER_RAPIDOCR_CYRILLIC_REC_MODEL",
        ),
        env_key_names=(
            "DOCUMENT_RENAMER_RAPIDOCR_ESLAV_REC_KEYS",
            "DOCUMENT_RENAMER_RAPIDOCR_CYRILLIC_REC_KEYS",
        ),
        model_candidates=ESLAV_REC_MODEL_CANDIDATES + CYRILLIC_REC_MODEL_CANDIDATES,
        extra_key_dirs=ESLAV_REC_DIR_CANDIDATES + CYRILLIC_REC_DIR_CANDIDATES,
        key_filenames=ESLAV_REC_KEY_FILES + CYRILLIC_REC_KEY_FILES,
    )


def _resolve_rec_profile(lang: str) -> dict[str, object]:
    if not _is_russian_like(lang):
        local_model, local_keys = _resolve_rec_bundle(
            env_model_names=("DOCUMENT_RENAMER_RAPIDOCR_REC_MODEL",),
            env_key_names=("DOCUMENT_RENAMER_RAPIDOCR_REC_KEYS",),
            model_candidates=V6_REC_MODEL_CANDIDATES,
            extra_key_dirs=V6_REC_DIR_CANDIDATES,
            key_filenames=V6_REC_KEY_FILES,
        )
        return {
            "name": "latin_v6",
            "ocr_version": "PP-OCRv6",
            "lang_type": os.getenv("DOCUMENT_RENAMER_RAPIDOCR_REC_LANG_TYPE", "en"),
            "model_type": _infer_model_type(local_model, "medium"),
            "model_path": local_model,
            "rec_keys_path": local_keys,
        }

    custom_model, custom_keys = _resolve_local_ru_v6_rec()
    if custom_model is not None and custom_keys is not None:
        return {
            "name": "custom_ru_v6",
            "ocr_version": "PP-OCRv6",
            "lang_type": os.getenv("DOCUMENT_RENAMER_RAPIDOCR_CUSTOM_REC_LANG_TYPE", "en"),
            "model_type": _infer_model_type(custom_model, "medium"),
            "model_path": custom_model,
            "rec_keys_path": custom_keys,
        }

    fallback_model, fallback_keys = _resolve_eslav_fallback()
    return {
        "name": "eslav_v5",
        "ocr_version": "PP-OCRv5",
        "lang_type": "eslav" if fallback_model and "eslav" in fallback_model.as_posix().lower() else "cyrillic",
        "model_type": _infer_model_type(fallback_model, "mobile"),
        "model_path": fallback_model,
        "rec_keys_path": fallback_keys,
    }


def _prepare_onnxruntime(use_cuda: bool) -> None:
    if ort is None or not use_cuda:
        return

    preload_dlls = getattr(ort, "preload_dlls", None)
    if callable(preload_dlls):
        try:
            preload_dlls()
        except TypeError:
            preload_dlls(directory="")
        except Exception:
            pass

    providers = set(ort.get_available_providers())
    if "CUDAExecutionProvider" in providers:
        return

    raise RuntimeError(
        "CUDA was requested, but ONNX Runtime does not expose CUDAExecutionProvider. "
        "For CUDA 13 install dependencies from requirements-cuda13.txt "
        "so that onnxruntime-gpu comes from the CUDA 13 nightly feed, "
        "not the default PyPI CUDA 12 package."
    )


def _default_config() -> dict[str, object]:
    return {
        "Global": {
            "text_score": 0.3,
            "use_det": True,
            "use_cls": True,
            "use_rec": True,
            "min_height": 30,
            "width_height_ratio": 8,
            "max_side_len": 2000,
            "min_side_len": 30,
            "return_word_box": False,
            "return_single_char_box": False,
            "font_path": None,
            "log_level": "info",
            "model_root_dir": str(DEFAULT_MODEL_ROOT),
        },
        "EngineConfig": {
            "onnxruntime": {
                "intra_op_num_threads": -1,
                "inter_op_num_threads": -1,
                "enable_cpu_mem_arena": False,
                "use_cuda": False,
            }
        },
        "Det": {
            "engine_type": "onnxruntime",
            "lang_type": "ch",
            "model_type": "medium",
            "ocr_version": "PP-OCRv6",
            "task_type": "det",
            "model_path": None,
            "model_dir": None,
            "limit_side_len": 736,
            "limit_type": "min",
            "std": [0.5, 0.5, 0.5],
            "mean": [0.5, 0.5, 0.5],
            "thresh": 0.3,
            "box_thresh": 0.3,
            "max_candidates": 1000,
            "unclip_ratio": 2.0,
            "use_dilation": True,
            "score_mode": "fast",
        },
        "Cls": {
            "engine_type": "onnxruntime",
            "lang_type": "ch",
            "model_type": "mobile",
            "ocr_version": "PP-OCRv4",
            "task_type": "cls",
            "model_path": None,
            "model_dir": None,
            "cls_image_shape": [3, 48, 192],
            "cls_batch_num": 6,
            "cls_thresh": 0.9,
            "label_list": ["0", "180"],
        },
        "Rec": {
            "engine_type": "onnxruntime",
            "lang_type": "eslav",
            "model_type": "mobile",
            "ocr_version": "PP-OCRv5",
            "task_type": "rec",
            "model_path": None,
            "model_dir": None,
            "rec_keys_path": None,
            "rec_img_shape": [3, 48, 320],
            "rec_batch_num": 6,
        },
    }


def _cfg_update(cfg, key: str, value) -> None:
    try:
        OmegaConf.update(cfg, key, value, force_add=True)
    except TypeError:
        OmegaConf.update(cfg, key, value, merge=False)


def _build_runtime_config(lang: str) -> tuple[Path, dict[str, str]]:
    if OmegaConf is None:
        raise ImportError("RapidOCR requires omegaconf to be installed.")
    if ort is None:
        raise ImportError(
            "RapidOCR requires onnxruntime (or onnxruntime-gpu for CUDA) to be installed."
        )

    DEFAULT_MODEL_ROOT.mkdir(parents=True, exist_ok=True)
    GENERATED_CONFIG_DIR.mkdir(parents=True, exist_ok=True)

    if DEFAULT_CONFIG_PATH.exists():
        cfg = OmegaConf.load(DEFAULT_CONFIG_PATH)
    else:
        cfg = OmegaConf.create(_default_config())

    rec_profile = _resolve_rec_profile(lang)
    det_model_path = _resolve_det_model_path()
    cls_model_path = _resolve_cls_model_path()
    det_model_type = _infer_model_type(det_model_path, "medium")
    cls_ocr_version = _infer_cls_ocr_version(cls_model_path)
    use_cuda = _is_truthy(os.getenv("DOCUMENT_RENAMER_RAPIDOCR_USE_CUDA"))
    _prepare_onnxruntime(use_cuda)

    _cfg_update(cfg, "Global.text_score", 0.3)
    _cfg_update(cfg, "Global.model_root_dir", str(DEFAULT_MODEL_ROOT))
    _cfg_update(cfg, "EngineConfig.onnxruntime.use_cuda", use_cuda)

    _cfg_update(cfg, "Det.engine_type", "onnxruntime")
    _cfg_update(cfg, "Det.lang_type", os.getenv("DOCUMENT_RENAMER_RAPIDOCR_DET_LANG_TYPE", "ch"))
    _cfg_update(cfg, "Det.model_type", det_model_type)
    _cfg_update(cfg, "Det.ocr_version", "PP-OCRv6")
    _cfg_update(cfg, "Det.task_type", "det")
    _cfg_update(cfg, "Det.model_path", str(det_model_path) if det_model_path else None)
    _cfg_update(cfg, "Det.model_dir", None)
    _cfg_update(cfg, "Det.thresh", 0.3)
    _cfg_update(cfg, "Det.box_thresh", 0.3)
    _cfg_update(cfg, "Det.unclip_ratio", 2.0)

    _cfg_update(cfg, "Cls.engine_type", "onnxruntime")
    _cfg_update(cfg, "Cls.lang_type", "ch")
    _cfg_update(cfg, "Cls.model_type", "mobile")
    _cfg_update(cfg, "Cls.ocr_version", cls_ocr_version)
    _cfg_update(cfg, "Cls.task_type", "cls")
    _cfg_update(cfg, "Cls.model_path", str(cls_model_path) if cls_model_path else None)
    _cfg_update(cfg, "Cls.model_dir", None)

    _cfg_update(cfg, "Rec.engine_type", "onnxruntime")
    _cfg_update(cfg, "Rec.lang_type", str(rec_profile["lang_type"]))
    _cfg_update(cfg, "Rec.model_type", str(rec_profile["model_type"]))
    _cfg_update(cfg, "Rec.ocr_version", str(rec_profile["ocr_version"]))
    _cfg_update(cfg, "Rec.task_type", "rec")
    model_path = rec_profile["model_path"]
    keys_path = rec_profile["rec_keys_path"]
    _cfg_update(cfg, "Rec.model_path", str(model_path) if model_path else None)
    _cfg_update(cfg, "Rec.model_dir", None)
    _cfg_update(cfg, "Rec.rec_keys_path", str(keys_path) if keys_path else None)

    config_path = GENERATED_CONFIG_DIR / f"{rec_profile['name']}_{'cuda' if use_cuda else 'cpu'}.yml"
    OmegaConf.save(cfg, config_path)
    summary = {
        "profile": str(rec_profile["name"]),
        "det_model": str(det_model_path) if det_model_path else "auto-download",
        "cls_model": str(cls_model_path) if cls_model_path else "auto-download",
        "rec_model": str(model_path) if model_path else "auto-download",
        "rec_dict": str(keys_path) if keys_path else "auto-download",
        "use_cuda": "true" if use_cuda else "false",
    }
    return config_path, summary


@lru_cache(maxsize=8)
def _load_ocr_engine(config_path_str: str, summary_key: str):
    if RapidOCR is None:
        raise ImportError("RapidOCR is not installed.")

    config_path = Path(config_path_str)
    summary = json.loads(summary_key)
    try:
        engine = RapidOCR(config_path=config_path_str)
    except Exception as error:  # noqa: BLE001
        raise RuntimeError(
            "Failed to initialize RapidOCR. "
            f"profile={summary['profile']}, config={config_path}, error={error}"
        ) from error

    print(
        "RapidOCR profile="
        f"{summary['profile']} | det={summary['det_model']} | cls={summary['cls_model']} | rec={summary['rec_model']} "
        f"| dict={summary['rec_dict']} | cuda={summary['use_cuda']}"
    )
    return engine


def _get_ocr_engine(lang: str):
    config_path, summary = _build_runtime_config(lang)
    summary_key = json.dumps(summary, ensure_ascii=True, sort_keys=True)
    return _load_ocr_engine(str(config_path), summary_key)


def _flatten_results(result) -> list[list[object]]:
    if result is None:
        return []

    items: list[list[object]] = []

    if hasattr(result, "boxes") and hasattr(result, "txts") and hasattr(result, "scores"):
        boxes = result.boxes
        txts = result.txts
        scores = result.scores

        if len(boxes) != len(txts) or len(txts) != len(scores):
            return items

        for box, text, confidence in zip(boxes, txts, scores):
            if not text or not str(text).strip():
                continue
            box_list = [[float(point[0]), float(point[1])] for point in box]
            items.append([box_list, [str(text), float(confidence)]])
        return items

    if isinstance(result, (list, tuple)):
        if len(result) == 2 and isinstance(result[0], list):
            result = result[0]

        if isinstance(result, list):
            for detection in result:
                if not isinstance(detection, (list, tuple)) or len(detection) != 3:
                    continue
                box, text, confidence = detection
                if not text or not str(text).strip():
                    continue
                items.append([box, [str(text), float(confidence)]])
            return items

    return []


def _items_to_lines(items: list[list[object]], *, page_height: int) -> list[OCRLine]:
    lines: list[OCRLine] = []
    for box, payload in items:
        text = str(payload[0]).strip()
        confidence = float(payload[1])
        if not text:
            continue

        xs = [int(point[0]) for point in box]
        ys = [int(point[1]) for point in box]
        left = min(xs)
        top = min(ys)
        right = max(xs)
        bottom = max(ys)

        lines.append(
            OCRLine(
                text=text,
                confidence=confidence * 100.0,
                left=left,
                top=top,
                width=right - left,
                height=bottom - top,
                y_ratio=top / max(page_height, 1),
            )
        )

    lines.sort(key=lambda line: (line.top, line.left))
    return lines


def _remap_point_from_rotation(
    x: float,
    y: float,
    *,
    rotation: int,
    original_width: int,
    original_height: int,
) -> tuple[float, float]:
    normalized = rotation % 360
    if normalized == 0:
        return x, y
    if normalized == 270:
        return y, original_height - x
    if normalized == 90:
        return original_width - y, x
    if normalized == 180:
        return original_width - x, original_height - y
    raise ValueError(f"Unsupported rotation for remap: {rotation}")


def _remap_lines_from_rotation(
    lines: list[OCRLine],
    *,
    rotation: int,
    original_shape: tuple[int, int],
) -> list[OCRLine]:
    normalized = rotation % 360
    if normalized == 0:
        return lines

    original_height, original_width = original_shape
    remapped: list[OCRLine] = []
    for line in lines:
        corners = [
            (line.left, line.top),
            (line.left + line.width, line.top),
            (line.left + line.width, line.top + line.height),
            (line.left, line.top + line.height),
        ]
        mapped = [
            _remap_point_from_rotation(
                x,
                y,
                rotation=rotation,
                original_width=original_width,
                original_height=original_height,
            )
            for x, y in corners
        ]
        xs = [min(max(point[0], 0.0), float(original_width)) for point in mapped]
        ys = [min(max(point[1], 0.0), float(original_height)) for point in mapped]
        left = int(round(min(xs)))
        top = int(round(min(ys)))
        right = int(round(max(xs)))
        bottom = int(round(max(ys)))

        remapped.append(
            OCRLine(
                text=line.text,
                confidence=line.confidence,
                left=left,
                top=top,
                width=max(0, right - left),
                height=max(0, bottom - top),
                y_ratio=top / max(original_height, 1),
            )
        )

    remapped.sort(key=lambda line: (line.top, line.left))
    return remapped


def _line_set_signature(lines: list[OCRLine]) -> tuple[int, int, float, int]:
    if not lines:
        return (0, 0, 0.0, 0)
    high_conf_count = sum(1 for line in lines if line.confidence >= 60.0)
    top_chars = sum(len(line.text) for line in lines if line.y_ratio <= 0.45)
    average_conf = sum(line.confidence for line in lines) / len(lines)
    total_chars = sum(len(line.text) for line in lines)
    return (high_conf_count, top_chars, average_conf, total_chars)


def _line_set_strength(lines: list[OCRLine]) -> float:
    high_conf_count, top_chars, average_conf, total_chars = _line_set_signature(lines)
    return high_conf_count * 28.0 + top_chars * 0.55 + average_conf * 1.1 + total_chars * 0.08


def _orientation_line_set_signature(lines: list[OCRLine]) -> tuple[float, float, float, float, int]:
    """Rank page orientations by horizontal text geometry, then OCR quality."""
    if not lines:
        return (0.0, 0.0, 0.0, 0.0, 0)

    aspect_ratios = [line.width / max(line.height, 1) for line in lines]
    horizontal_ratio = sum(ratio >= 1.5 for ratio in aspect_ratios) / len(aspect_ratios)
    median_aspect = median(aspect_ratios)
    average_confidence = sum(line.confidence for line in lines) / len(lines)
    typical_height = median(max(line.height, 1) for line in lines)
    top_heading_score = sum(
        max(line.height / typical_height - 1.0, 0.0) * max(1.0 - line.y_ratio, 0.0)
        for line in lines
    )
    total_characters = sum(len(line.text) for line in lines)
    return (
        horizontal_ratio,
        median_aspect,
        top_heading_score,
        average_confidence,
        total_characters,
    )


def _is_strong_line_set(lines: list[OCRLine]) -> bool:
    high_conf_count, top_chars, average_conf, total_chars = _line_set_signature(lines)
    return (
        high_conf_count >= 4
        or top_chars >= 42
        or total_chars >= 110
        or (high_conf_count >= 2 and average_conf >= 78.0)
    )


def _merge_lines(line_sets: list[list[OCRLine]]) -> list[OCRLine]:
    merged: dict[tuple[str, int, int], OCRLine] = {}
    for current_lines in line_sets:
        for line in current_lines:
            normalized = normalize_text(line.text)
            if not normalized:
                continue
            key = (normalized, round(line.top / 12), round(line.left / 20))
            existing = merged.get(key)
            if existing is None or (line.confidence, line.width * line.height) > (
                existing.confidence,
                existing.width * existing.height,
            ):
                merged[key] = line
    lines = list(merged.values())
    lines.sort(key=lambda line: (line.top, line.left))
    return lines


def _ocr_lines_for_image(
    image,
    *,
    lang: str,
    rotation: int = 0,
    original_shape: tuple[int, int] | None = None,
) -> list[OCRLine]:
    engine = _get_ocr_engine(lang)
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    result = engine(rgb)
    items = _flatten_results(result)
    lines = _items_to_lines(items, page_height=image.shape[0])
    if rotation and original_shape is not None:
        lines = _remap_lines_from_rotation(lines, rotation=rotation, original_shape=original_shape)
    return lines


def _select_line_sets(line_sets: list[list[OCRLine]], *, limit: int = 2) -> list[list[OCRLine]]:
    ranked = sorted(
        (lines for lines in line_sets if lines),
        key=lambda lines: (_line_set_strength(lines), _line_set_signature(lines)),
        reverse=True,
    )
    if not ranked:
        return []

    selected = [ranked[0]]
    best_strength = _line_set_strength(ranked[0])
    for lines in ranked[1:]:
        if len(selected) >= limit:
            break
        strength = _line_set_strength(lines)
        if strength >= best_strength * 0.72:
            selected.append(lines)
    return selected


def extract_lines(
    image_path: Path,
    *,
    lang: str = "rus+eng",
    psm: int = 6,
    fast_mode: bool = False,
    force_fallback: bool = False,
    auto_rotate: bool = False,
) -> list[OCRLine]:
    del psm
    image = preprocess_image(image_path)
    classifier_used = False
    if auto_rotate and DOC_ORIENTATION_MODEL_PATH.exists():
        orientation, orientation_confidence = classify_document_orientation(image)
        if orientation_confidence >= DOC_ORIENTATION_CONFIDENCE_THRESHOLD:
            image = _rotate_right_angle(image, orientation)
            classifier_used = True
    original_shape = image.shape[:2]

    variants = _build_ocr_variants(image)
    primary_lines = _ocr_lines_for_image(variants[0].image, lang=lang)
    line_sets = [primary_lines]

    if _is_strong_line_set(primary_lines) and not force_fallback and (not auto_rotate or classifier_used):
        return primary_lines

    if auto_rotate and not classifier_used:
        rotated_variants = [
            OCRVariant(
                name=f"base_rot_{angle}",
                image=_rotate_right_angle(image, angle),
                rotation=angle,
            )
            for angle in (90, 180, 270)
        ]
        for variant in rotated_variants:
            line_sets.append(
                _ocr_lines_for_image(
                    variant.image,
                    lang=lang,
                )
            )

        best_oriented_lines = max(line_sets, key=_orientation_line_set_signature)
        if fast_mode or _is_strong_line_set(best_oriented_lines):
            return best_oriented_lines

    if fast_mode:
        return primary_lines

    for variant in variants[1:]:
        line_sets.append(_ocr_lines_for_image(variant.image, lang=lang))

    merged_non_rotated = _merge_lines(_select_line_sets(line_sets, limit=2))
    if _is_strong_line_set(merged_non_rotated):
        return merged_non_rotated

    fallback_variants = []
    if not auto_rotate:
        fallback_variants.extend(
            OCRVariant(name=f"base_rot_{angle}", image=_rotate_right_angle(image, angle), rotation=angle)
            for angle in (90, 180, 270)
        )
    contrast_image = variants[1].image
    fallback_variants.extend(
        OCRVariant(
            name=f"contrast_rot_{angle}",
            image=_rotate_right_angle(contrast_image, angle),
            rotation=angle,
        )
        for angle in (-90, 90)
    )
    for variant in fallback_variants:
        line_sets.append(
            _ocr_lines_for_image(
                variant.image,
                lang=lang,
                rotation=variant.rotation,
                original_shape=original_shape,
            )
        )

    return _merge_lines(_select_line_sets(line_sets, limit=3))


def _ocr_cache_path(
    image_path: Path,
    *,
    lang: str,
    fast_mode: bool,
    force_fallback: bool,
    auto_rotate: bool,
    cache_dir: Path,
) -> tuple[Path, str]:
    stat = image_path.stat()
    fingerprint_payload = {
        "version": OCR_CACHE_VERSION,
        "path": str(image_path.resolve()),
        "size": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
        "lang": lang,
        "fast_mode": bool(fast_mode),
        "force_fallback": bool(force_fallback),
        "auto_rotate": bool(auto_rotate),
        "use_cuda": os.getenv("DOCUMENT_RENAMER_RAPIDOCR_USE_CUDA", "0"),
    }
    if auto_rotate and DOC_ORIENTATION_MODEL_PATH.exists():
        orientation_stat = DOC_ORIENTATION_MODEL_PATH.stat()
        fingerprint_payload["orientation_model"] = {
            "size": orientation_stat.st_size,
            "mtime_ns": orientation_stat.st_mtime_ns,
        }
    fingerprint = hashlib.sha256(
        json.dumps(fingerprint_payload, ensure_ascii=True, sort_keys=True).encode("utf-8")
    ).hexdigest()
    path_key = hashlib.sha256(str(image_path.resolve()).encode("utf-8")).hexdigest()[:24]
    mode = "fast-rot" if fast_mode and auto_rotate else "fast" if fast_mode else "full"
    return cache_dir / f"{path_key}-{mode}.json", fingerprint


def extract_lines_cached(
    image_path: Path,
    *,
    lang: str = "rus+eng",
    psm: int = 6,
    fast_mode: bool = False,
    force_fallback: bool = False,
    auto_rotate: bool = False,
    cache_dir: Path = OCR_RESULT_CACHE_DIR,
) -> list[OCRLine]:
    """Return cached OCR lines when the image and OCR settings are unchanged."""
    cache_path, fingerprint = _ocr_cache_path(
        image_path,
        lang=lang,
        fast_mode=fast_mode,
        force_fallback=force_fallback,
        auto_rotate=auto_rotate,
        cache_dir=cache_dir,
    )
    try:
        payload = json.loads(cache_path.read_text(encoding="utf-8"))
        if payload.get("fingerprint") == fingerprint:
            return [OCRLine(**line) for line in payload.get("lines", [])]
    except (OSError, ValueError, TypeError):
        pass

    lines = extract_lines(
        image_path,
        lang=lang,
        psm=psm,
        fast_mode=fast_mode,
        force_fallback=force_fallback,
        auto_rotate=auto_rotate,
    )
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "fingerprint": fingerprint,
        "lines": [
            {
                "text": line.text,
                "confidence": line.confidence,
                "left": line.left,
                "top": line.top,
                "width": line.width,
                "height": line.height,
                "y_ratio": line.y_ratio,
            }
            for line in lines
        ],
    }
    temporary_path = cache_path.with_suffix(f".{threading.get_ident()}.tmp")
    temporary_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    temporary_path.replace(cache_path)
    return lines
