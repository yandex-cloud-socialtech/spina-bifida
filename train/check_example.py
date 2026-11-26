"""Проверка структуры синтетического набора данных без запуска нейросетей.

Сверяет имена и контрольные суммы файлов из JSONL-манифеста, разметку CVAT XML,
размеры изображений и представленность классов в каждой части разбиения.
Запуск: ``python check_example.py`` из каталога ``train/``.
"""
from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
from PIL import Image
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "example_data"


def main():
    """Проверить файлы и вернуть сводные параметры демонстрационного набора."""
    entries = [
        json.loads(line)
        for line in (DATA / "manifest.jsonl.json").read_text().splitlines()
    ]
    assert entries[:2] == [{"version": "1.0"}, {"type": "images"}]
    manifest = entries[2:]
    images = ET.parse(DATA / "labels.xml").getroot().findall("image")
    assert len(images) == len(manifest) == 104
    by_name = {m["name"] + m["extension"]: m for m in manifest}

    task_counts = Counter()
    for i, item in enumerate(images):
        # Каждая запись CVAT ссылается на существующее RGB-изображение.
        name = item.get("name")
        assert name in by_name
        image_path = DATA / "images" / name
        assert image_path.is_file(), image_path
        with Image.open(image_path) as sample:
            assert sample.size == (int(item.get("width")), int(item.get("height")))
            assert sample.mode == "RGB"
        assert hashlib.md5(image_path.read_bytes()).hexdigest() == by_name[name]["checksum"]

        # Все условные метки должны согласовываться с наличием ROI и качеством.
        tags = {a.get("name"): a.text for a in item.findall("./tag/attribute")}
        box = item.find("box")
        if tags["head_tag"] == "head":
            assert box is not None
            assert tags["plane_tag"] in ("axial", "sagittal")
            assert tags["quality_tag"] in ("bad", "good")
            if tags["quality_tag"] == "good":
                assert tags["pathology_tag"] in ("norm", "pathology")
            else:
                assert "pathology_tag" not in tags
            task_counts[
                (tags["plane_tag"], tags["quality_tag"], tags.get("pathology_tag"))
            ] += 1
        else:
            assert box is None

    assert len(task_counts) == 6

    # Синтетические примеры каждого класса должны быть во всех трёх частях.
    train, tv = train_test_split(np.arange(100), test_size=0.3, random_state=42)
    val, test = train_test_split(tv, test_size=0.5, random_state=42)
    for part in (train, val, test):
        tags = Counter()
        for i in part:
            node = images[int(i)]
            labels = {a.get("name"): a.text for a in node.findall("./tag/attribute")}
            tags[
                (labels["plane_tag"], labels["quality_tag"], labels.get("pathology_tag"))
            ] += 1
        assert all(tags[key] for key in task_counts), (part, tags)

    return {
        "images": len(images),
        "head_images": 100,
        "no_head": 4,
        "per_label": dict((str(k), v) for k, v in task_counts.items()),
        "train": len(train),
        "val": len(val),
        "test": len(test),
    }


if __name__ == "__main__":
    raise SystemExit(0 if main() else 1)
