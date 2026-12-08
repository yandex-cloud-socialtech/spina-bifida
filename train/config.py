"""Загрузка общих настроек обучения из ``config.yaml``.

Jupyter-ноутбуки импортируют готовые значения из этого модуля. Настройки
читаются при первом импорте в Python-ядре. После изменения YAML необходим
перезапуск ядра и повторное выполнение ячеек ноутбука.

Приоритет: переменные окружения > config.local.yaml > config.yaml.
Секреты и пути к закрытым данным не нужно добавлять в публичный config.yaml.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml


TRAIN_DIR = Path(__file__).resolve().parent


def _resolve_path(value: str | Path, base: Path) -> Path:
    """Преобразовать относительный путь в абсолютный относительно base."""
    path = Path(value).expanduser()
    return (path if path.is_absolute() else base / path).resolve()


def _read_yaml(path: Path) -> dict[str, Any]:
    """Загрузить словарь настроек из YAML, явно сообщив об ошибке формата."""
    with path.open(encoding="utf-8") as config_file:
        values = yaml.safe_load(config_file)
    if not isinstance(values, dict):
        raise ValueError(f"Конфигурация {path} должна содержать YAML-словарь.")
    return values


def _merge_settings(current: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Рекурсивно применить выборочные переопределения параметров."""
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(current.get(key), dict):
            _merge_settings(current[key], value)
        else:
            current[key] = value
    return current


def _env_bool(name: str, default: bool) -> bool:
    """Читать булеву переменную окружения с поддержкой 1/0 и true/false."""
    raw = os.environ.get(name)
    if raw is None:
        return default
    if raw.strip().lower() in ("1", "true", "yes", "on"):
        return True
    if raw.strip().lower() in ("0", "false", "no", "off"):
        return False
    raise ValueError(f"Ожидалось булево значение для {name}, получено: {raw!r}")


CONFIG_FILE = _resolve_path(os.environ.get("SPINA_CONFIG", "config.yaml"), TRAIN_DIR)
CONFIG = _read_yaml(CONFIG_FILE)

LOCAL_CONFIG_FILE = TRAIN_DIR / "config.local.yaml"
if LOCAL_CONFIG_FILE.is_file() and LOCAL_CONFIG_FILE != CONFIG_FILE:
    _merge_settings(CONFIG, _read_yaml(LOCAL_CONFIG_FILE))

# Выбор эксперимента и аппаратной среды.
DEMO_MODE = _env_bool("SPINA_DEMO", bool(CONFIG["experiment"]["demo"]))
DENSENET_ARCH = os.environ.get("SPINA_DENSENET", CONFIG["experiment"]["densenet"]).lower()
if DENSENET_ARCH not in {"densenet121", "densenet201"}:
    raise ValueError("experiment.densenet: допустимы densenet121 или densenet201")
DEVICE = str(CONFIG["experiment"]["device"]).lower()
if not (DEVICE in {"auto", "cpu", "cuda"} or DEVICE.startswith("cuda:")):
    raise ValueError("experiment.device: допустимы auto, cpu, cuda или cuda:N")

# Исходные изображения и CVAT-разметка.
PATHS = CONFIG["paths"]
DATA_DIR = _resolve_path(
    os.environ.get(
        "SPINA_DATA_DIR",
        PATHS["demo_data_dir"] if DEMO_MODE else PATHS["data_dir"],
    ),
    TRAIN_DIR,
)
IMAGES_DIR = _resolve_path(os.environ.get("SPINA_IMAGES_DIR", PATHS["images_dir"]), DATA_DIR)
LABELS_XML = _resolve_path(os.environ.get("SPINA_LABELS_XML", PATHS["labels_xml"]), DATA_DIR)
OUTPUT_DIR = _resolve_path(os.environ.get("SPINA_OUTPUT_DIR", PATHS["output_dir"]), TRAIN_DIR)
YOLO_DIR = OUTPUT_DIR / "yolo"

# Параметры обучения классификаторов. Демо изменяет только количество итераций
# и размер пакета; используемые метки, разбиение и функции потерь те же.
CLASSIFICATION = CONFIG["classification"]
CLASSIFICATION_RUN = CONFIG["demo"]["classification"] if DEMO_MODE else CLASSIFICATION
MAX_EPOCHS = int(CLASSIFICATION_RUN["max_epochs"])
BATCH_SIZE = int(CLASSIFICATION_RUN["batch_size"])
NUM_WORKERS = int(CLASSIFICATION_RUN["num_workers"])
TEST_NUM_WORKERS = int(CLASSIFICATION_RUN["test_num_workers"])
LEARNING_RATE = float(CLASSIFICATION["learning_rate"])
CHECKPOINT_INTERVAL = int(CLASSIFICATION["checkpoint_interval"])
PRETRAINED = bool(CLASSIFICATION["pretrained"]) and not DEMO_MODE

# Параметры обучения детектора; его архитектура задаётся в yolo_train.ipynb.
YOLO_RUN = CONFIG["demo"]["yolo"] if DEMO_MODE else CONFIG["yolo"]
YOLO_EPOCHS = int(YOLO_RUN["max_epochs"])
YOLO_BATCH = int(YOLO_RUN["batch_size"])
YOLO_IMAGE_SIZE = int(YOLO_RUN["image_size"])
