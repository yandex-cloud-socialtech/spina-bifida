# Обучение моделей для анализа УЗИ первого триместра

Каталог `train/` — раздел обучения проекта [Spina bifida](https://github.com/yandex-cloud-socialtech/spina-bifida). В нём находятся **пять Jupyter-ноутбуков для подготовки данных, обучения и оценки моделей**. Пользовательское приложение и сервис обработки данных описаны в [основном README](../README.md).

Цель моделей — выделить голову плода на УЗИ первого триместра и оценить признаки Spina bifida в двух проекциях.

> **Назначение:** исследовательский код. Демонстрационные изображения синтетические и не содержат медицинской информации. Результаты на них не предназначены для диагностики или измерения клинической точности.

## Как устроен конвейер

```text
УЗИ первого триместра
         │
         ▼
YOLOv8s: голова + плоскость
         │
    вырезание ROI
         │
      ┌──┴─────────────┐
      ▼                ▼
   axial            sagittal
      │                │
DenseNet121/201     DenseNet121/201
quality: bad/good  quality: bad/good
      │                │
  если good        если good
      │                │
DenseNet121/201     DenseNet121/201
pathology: 0/1     pathology: 0/1
      └──────┬─────────┘
             ▼
    norm / pathology
```

**ROI (region of interest)** — прямоугольная область изображения, содержащая голову плода. Детектор локализует ROI и определяет плоскость. Классификатор качества оценивает, достаточно ли информативна область головы для анализа. Только для класса `good` предусмотрен этап классификации патологии. Аксиальная и сагиттальная ветви обучаются независимо.

## Навигация по ноутбукам

| Ноутбук | Назначение | Модель и функция потерь | Данные для обучения |
| --- | --- | --- | --- |
| [`yolo_train.ipynb`](yolo_train.ipynb) | Находит голову и различает аксиальную/сагиттальную плоскости | YOLOv8s, задача детекции | Все изображения, включая `no_head`; рамки `head` и метка плоскости |
| [`axial-quality.ipynb`](axial-quality.ipynb) | Оценивает пригодность аксиального среза | DenseNet121 или DenseNet201, взвешенная CrossEntropyLoss | Аксиальные ROI с метками `bad` / `good` |
| [`sagittal-quality.ipynb`](sagittal-quality.ipynb) | Оценивает пригодность сагиттального среза | DenseNet121 или DenseNet201, взвешенная CrossEntropyLoss | Сагиттальные ROI с метками `bad` / `good` |
| [`axial-pathology.ipynb`](axial-pathology.ipynb) | Классифицирует признаки патологии на аксиальном срезе | DenseNet121 или DenseNet201, Balanced Softmax | Аксиальные ROI с `quality_tag=good` |
| [`sagittal-pathology.ipynb`](sagittal-pathology.ipynb) | Классифицирует признаки патологии на сагиттальном срезе | DenseNet121 или DenseNet201, Balanced Softmax | Сагиттальные ROI с `quality_tag=good` |

**Порядок знакомства с кодом:** `yolo_train.ipynb` → ноутбук качества выбранной плоскости → ноутбук патологии той же плоскости. Структура четырёх классификационных ноутбуков: конфигурация → выборки → частоты классов → выбор DenseNet и метрик → обучение → тестирование.

Вспомогательные файлы:

- [`config.yaml`](config.yaml) — единые параметры архитектуры, путей, обучения и короткого демонстрационного режима;
- [`config.py`](config.py) — загрузка YAML и предоставление настроек Python-коду;
- [`train_utils.py`](train_utils.py) — чтение CVAT, создание выборок, обрезка ROI, аугментации, функция Balanced Softmax и метрики;
- [`check_example.py`](check_example.py) — проверка синтетического набора без запуска нейросетей;
- [`example_data/`](example_data/) — открытый синтетический набор для проверки формата и выполнения кода.

## Установка и запуск

Рекомендуемая версия Python — **3.11–3.12**. Порядок установки соответствует принятому в [основном README репозитория](../README.md):

1. Клонировать репозиторий и перейти в каталог обучения:

   ```bash
   git clone https://github.com/yandex-cloud-socialtech/spina-bifida.git
   cd spina-bifida/train
   ```

2. Создать и активировать виртуальное окружение:

   ```bash
   python3.11 -m venv .venv
   source .venv/bin/activate
   ```

   Для Windows вместо `source .venv/bin/activate` использовать `.venv\Scripts\activate`.

3. Обновить `pip` и установить зависимости:

   ```bash
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```

4. При использовании NVIDIA GPU установить версии PyTorch и torchvision, совместимые с драйвером и CUDA, согласно [инструкции PyTorch](https://pytorch.org/get-started/locally/).

Все пять ноутбуков используют одно окружение с зависимостями из [`requirements.txt`](requirements.txt). Одновременный запуск моделей на одном GPU не требуется.

### Конфигурация обучения в JupyterLab

Все пять ноутбуков получают настройки из [`config.yaml`](config.yaml) через Python-модуль [`config.py`](config.py). По умолчанию обучаются четыре классификатора **DenseNet201**. Для переключения всей классификационной ветви на **DenseNet121** измените только одно значение:

```yaml
# train/config.yaml
experiment:
  densenet: densenet121  # densenet121 или densenet201
  device: auto           # auto, cpu или cuda
  demo: false            # true — короткий запуск на синтетических данных
```

Для локальных настроек создать рядом файл **`config.local.yaml`** с необходимыми переопределениями. Модуль автоматически объединяет его с `config.yaml`; `.gitignore` исключает локальный файл из репозитория. Пример:

```yaml
# train/config.local.yaml
experiment:
  densenet: densenet121
  demo: true
```

При необходимости в разделе `classification` задать число эпох, размер пакета, learning rate, число загрузчиков и частоту сохранения контрольных точек; для детектора предусмотрен раздел `yolo`. Полный перечень полей и стандартных значений находится в `config.yaml`. Внутри ноутбуков параметры доступны обычным импортом:

```python
from config import DENSENET_ARCH, BATCH_SIZE, MAX_EPOCHS, DATA_DIR
```

**После изменения YAML в JupyterLab перезапустить ядро** (*Kernel → Restart Kernel and Run All Cells*): Python кэширует уже импортированные модули. Переключать модель отдельно в каждой ячейке не требуется. Функция потерь, разбиение и вычисление метрик не зависят от выбора DenseNet. Веса и TensorBoard-логи DenseNet121 и DenseNet201 записываются раздельно.

### Демонстрация на синтетических данных

Для демонстрационного запуска установить `experiment.demo: true` в конфигурации (или задать переменную окружения `SPINA_DEMO=1`) и выполнить:

```bash
# В каталоге train/
python check_example.py
jupyter lab
```

В JupyterLab открыть нужный `.ipynb` и выполнить все ячейки сверху вниз. Режим демонстрации выбирает `example_data/` и уменьшает вычислительную нагрузку: для классификаторов — 1 эпоха и batch size 4, для YOLO — 1 эпоха, batch size 4 и `imgsz=320`. Классификаторы не загружают предобученные веса. **Это проверка выполнения конвейера, а не оценка качества диагностики.**

При `experiment.demo: false` данные берутся из `data/`, а параметры по умолчанию составляют 200 эпох и batch size 128 для классификаторов, 50 эпох, batch size 16 и `imgsz=1280` для YOLO. Обе DenseNet-архитектуры поддерживают предобученные веса; их загрузка может потребовать доступ в интернет. Устройство выбирается автоматически (CUDA при наличии, иначе CPU). Полный эксперимент требует значительных вычислительных ресурсов.

Для запуска ноутбуков нужен Jupyter kernel из созданного окружения. Если нужное окружение отсутствует в списке ядер JupyterLab, зарегистрировать его командой:

```bash
python -m ipykernel install --user --name spina-train --display-name "Spina bifida (train)"
```

### Файлы и результаты

```text
spina-bifida/
├── README.md                       # документация всего репозитория
├── user-app/
├── dataset-app/
└── train/
    ├── README.md                   # этот файл
    ├── requirements.txt
    ├── config.yaml                 # публичные настройки обучения
    ├── config.local.yaml           # необязательные локальные настройки; игнорируются Git
    ├── config.py
    ├── train_utils.py
    ├── check_example.py
    ├── yolo_train.ipynb
    ├── axial-quality.ipynb
    ├── sagittal-quality.ipynb
    ├── axial-pathology.ipynb
    ├── sagittal-pathology.ipynb
    ├── data/                       # локальные данные; содержимое исключено из Git
    │   ├── labels.xml
    │   ├── manifest.jsonl.json
    │   └── images/
    ├── example_data/               # синтетический набор
    │   ├── labels.xml
    │   ├── manifest.jsonl.json
    │   └── images/synthetic_XXXX.jpg
    └── outputs/                    # веса, логи и YOLO-разметка; исключены из Git
```

В `outputs/` сохраняются контрольные точки, журналы TensorBoard и каталоги YOLO. У каждой DenseNet-архитектуры собственный каталог, например `outputs/densenet121/balms-axial-qua/checkpoint.pt` и `outputs/densenet201/balms-axial-qua/checkpoint.pt`. Логи расположены в `outputs/tb_logs/densenet121/` и `outputs/tb_logs/densenet201/`. YOLO сохраняет подготовленные `annotations/`, `yolo_dataset/`, конфигурацию `scan_v8.yaml` и результаты обучения в `runs/`.

## Формат данных

### Изображения и CVAT for Images

Изображения размещаются в `images/` (`.jpg`, `.png` и другие форматы, поддерживаемые PIL). Файл [`labels.xml`](example_data/labels.xml) — экспорт **CVAT for Images**. Каждый элемент `<image>` содержит имя файла, размеры, категориальные признаки и, при наличии головы, рамку `<box label="head">` с координатами `xtl`, `ytl`, `xbr`, `ybr` в пикселях:

```xml
<image id="0" name="synthetic_0000.jpg" width="128" height="128">
  <tag label="">
    <attribute name="head_tag">head</attribute>
    <attribute name="plane_tag">axial</attribute>
    <attribute name="quality_tag">good</attribute>
    <attribute name="pathology_tag">norm</attribute>
  </tag>
  <box label="head" xtl="27" ytl="29" xbr="104" ybr="104" occluded="0" />
</image>
```

| Атрибут | Допустимые значения | Роль |
| --- | --- | --- |
| `head_tag` | `head`, `no_head` | Наличие головы на снимке |
| `plane_tag` | `axial`, `sagittal` | Плоскость для изображений с головой |
| `quality_tag` | `bad`, `good` | Пригодность изображения для диагностики |
| `pathology_tag` | `norm`, `pathology` | Признаки патологии; задаётся для качественных изображений |
| `box label="head"` | координаты прямоугольника | ROI для классификаторов и цель детектора |

В классификаторах **метка `0`** означает `bad` для качества или `norm` для патологии, **метка `1`** — `good` или `pathology` соответственно. Изображения без размеченной головы не попадают в классификационные наборы. Задача патологии использует только изображения с `pathology_tag`, то есть диагностически пригодные снимки по принятой схеме разметки.

Для YOLO CVAT-рамки преобразуются в текстовые файлы `labels/*.txt`, по одной строке на рамку: `class_id center_x center_y width height`. Координаты нормализуются в диапазон 0–1 относительно ширины и высоты изображения. Классы заданы как `0: head`, `1: head_sagittal`, `2: head_axial`; при наличии `plane_tag` размеченные рамки получают класс `1` или `2`. Файлы без головы получают пустую аннотацию.

### Манифест

`manifest.jsonl.json` — текстовый файл формата **JSON Lines** (один JSON-объект на строку). Первые две строки описывают версию и тип, следующие — файлы изображений:

```jsonl
{"version": "1.0"}
{"type": "images"}
{"name": "synthetic_0000", "extension": ".jpg", "width": 128, "height": 128, "checksum": "<md5>", "meta": {"related_images": []}}
```

Ноутбуки читают **XML и сами изображения**. Манифест нужен для совместимости с выгрузкой набора и проверки контрольных сумм через `check_example.py`.

### Разбиение выборки

Разбиение выполняется в `CustomImageDataset` для классификации и непосредственно в `yolo_train.ipynb` для детектора:

- **Классификаторы:** доли `train/val/test = 70/15/15`. Метод `make_partition` создаёт распределение индексов `0…99` с `random_state=42`, затем по `index % 100` распределяет записи по наборам и четырём комбинациям плоскости/задачи. Дополнительная стратификация по классам не применяется; распределение зависит от порядка записей в XML.
- **Детектор:** сортируются списки путей к изображениям и `.txt`-аннотациям, затем выполняются два последовательных `train_test_split` с `random_state=1`: сначала `80/20`, затем удержанные `20%` разделяются пополам (`10/10`). Имена изображений и аннотаций должны соответствовать друг другу.

Различие между схемами — часть реализации двух задач. При подготовке набора данных важно обеспечить согласованность имён, разметки и наличия обоих классов в каждой классификационной подвыборке.

## Параметры и пути к данным

Основной файл — [`config.yaml`](config.yaml). В нём четыре группы настроек:

| Раздел | Основные параметры | Назначение |
| --- | --- | --- |
| `experiment` | `densenet`, `device`, `demo` | Выбор DenseNet121/201, GPU или CPU, режим запуска |
| `paths` | `data_dir`, `demo_data_dir`, `images_dir`, `labels_xml`, `output_dir` | Расположение данных, CVAT-аннотаций и результатов |
| `classification` | `max_epochs`, `batch_size`, `num_workers`, `test_num_workers`, `learning_rate`, `checkpoint_interval`, `pretrained` | Общие настройки четырёх классификаторов |
| `yolo` | `max_epochs`, `batch_size`, `image_size` | Параметры обучения детектора |
| `demo` | `classification`, `yolo` | Облегчённые настройки для синтетического набора |

Относительные пути отсчитываются от `train/`; пути `images_dir` и `labels_xml` — от выбранного каталога данных. При `demo: true` автоматически выбирается `example_data/`.

Для запуска DenseNet121 на локальных данных создать файл **`train/config.local.yaml`**:

```yaml
experiment:
  densenet: densenet121
  device: auto
  demo: false
paths:
  data_dir: /absolute/path/to/dataset
  output_dir: outputs
classification:
  batch_size: 32
  learning_rate: 0.00001
```

`config.local.yaml` можно не создавать: тогда используются настройки из `config.yaml`. При необходимости файл конфигурации можно выбрать через `SPINA_CONFIG=/path/to/other.yaml`. Также для совместимости доступны переменные окружения `SPINA_DEMO`, `SPINA_DENSENET`, `SPINA_DATA_DIR`, `SPINA_LABELS_XML`, `SPINA_IMAGES_DIR` и `SPINA_OUTPUT_DIR`; они имеют приоритет над YAML. Если XML и изображения расположены в разных каталогах, пути задать раздельно. **Секреты и пути к закрытым наборам не включать в публикуемый `config.yaml`.**

## Проверка данных и ограничения

Команда `python check_example.py` проверяет число синтетических изображений, соответствие XML и манифеста, размеры файлов, MD5 и представленность классов в разбиении классификационных задач. Для неё не требуется обучение моделей.

В `example_data/` содержится **104 искусственно сгенерированных изображения**: 100 с условной рамкой головы и четыре без неё. Их метки `good`, `bad`, `norm`, `pathology` нужны только для проверки работы кода и не кодируют медицинских признаков. Реальные медицинские данные и обученные веса в эту папку не входят. Для исследований использовать только данные с надлежащими правами и соблюдением требований конфиденциальности.

Тренировочные чекпоинты, медицинские изображения, секреты доступа и окружения должны оставаться вне Git. Правила игнорирования находятся в [`.gitignore`](.gitignore). Лицензия проекта указана в [`../LICENSE`](../LICENSE).
