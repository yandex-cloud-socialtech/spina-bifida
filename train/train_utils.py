"""Датасет, преобразования изображений, функции потерь и метрики классификации.

Этот модуль обслуживает четыре задачи: axial/sagittal × quality/pathology.
Входные данные: снимки из каталога ``IMAGES_DIR`` и аннотации CVAT for Images
из ``LABELS_XML``. Разделение train/val/test выполняет ``CustomImageDataset``.

Схема меток: quality — 0=bad, 1=good; pathology — 0=norm, 1=pathology.
Для классификации патологии используются только снимки, у которых присутствует
разметка патологии. Все пути задаются в ``config.yaml``.
"""
from __future__ import annotations

from collections import defaultdict
from typing import Callable
import xml.etree.ElementTree as ET

import numpy as np
import torch
import torch.nn.functional as F_torch
from torch.nn.modules.loss import _Loss
from PIL import Image
from torchvision.transforms import functional as F
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_curve, brier_score_loss
from ignite.metrics import Metric, Recall
from ignite.metrics.metric import sync_all_reduce, reinit__is_reduced
from monai.data import Dataset, MetaTensor
from monai.transforms import (
    MapTransform, Compose, ScaleIntensityD, ResizeD, RandRotateD,
    RandFlipD, RandGaussianSmoothD, RandSimulateLowResolutiond,
    RandShiftIntensityD, RandAdjustContrastD, EnsureTyped, AsDiscreted,
)
from config import LABELS_XML, IMAGES_DIR


class MyCrop(MapTransform):
    """Обрезать CHW-тензор по рамке головы из CVAT, включая правую/нижнюю границу."""

    def __call__(self, data_dict):
        xtl, ytl, xbp, ybp = data_dict['bounding_box']
        data_dict['image'] = data_dict['image'][:, ytl: ybp + 1, xtl: xbp + 1]
        return data_dict


class DownloadImage(MapTransform):
    """Прочитать RGB-изображение из ``IMAGES_DIR`` и преобразовать его в MetaTensor."""

    def __call__(self, data_dict):
        image = data_dict['image']
        img = F.pil_to_tensor(Image.open(IMAGES_DIR / image))
        data_dict['image'] = MetaTensor(img)
        return data_dict


class CustomImageDataset(Dataset):
    """Датасет вырезанных областей головы с бинарными метками.

    Для каждого объекта с рамкой головы читаются CVAT-теги и назначается подвыборка
    ``train``, ``val`` или ``test``. Для выбранной проекции и задачи вычисляется метка
    ``0``/``1``. Обучающая подвыборка получает случайные аугментации, остальные —
    только обрезку, нормализацию интенсивности и масштабирование до 255×255.

    Args:
        typo: Название подвыборки: ``train``, ``val`` или ``test``.
        task: ``quality`` или ``pathology``.
        plain: ``axial`` или ``sagittal``.
    """
    def __init__(self, bucket_name="", 
                 labels_path="", 
                 typo="train",
                 task="quality", # pathology | quality
                 plain="axial", # axial | sagittal
                 indices_file="",
                 ):
        self.bucket_name = bucket_name
        self.labels_path = labels_path
        self.task = task
        self.plain = plain
        self.mapper = {
            'good': 1,
            'bad': 0,
            'pathology': 1, 
            'norm': 0
        }
        self.task_mapper = {
            "pathology_tag": "pathology",
            "quality_tag": "quality"
        }
        
        self.labels_mapper = {
            'good': 1,
            'bad': 0,
            'patology': 1,
            'pathology': 1,
            'norm': 0
        }
              
        
        self.labels = self.get_labels()
        indices = self.make_partition(70, 15, 15)

        self.indices = indices[typo][f'{self.plain}_{self.task}']
        self.form_classification_labels()
        self.labels = [self.labels[idx] for idx in self.indices]
            
        
        self.transforms = Compose([
                DownloadImage(keys=["image"]),
                MyCrop(keys=["image", "bounding_box"]),
                ScaleIntensityD(keys=["image"]),
                ResizeD(keys=["image"], spatial_size=(255, 255), mode='area'),
                RandRotateD(keys=["image"], range_x=np.pi/12, prob=0.5, keep_size=True),
                RandFlipD(keys=["image"], spatial_axis=0, prob=0.5),
                RandGaussianSmoothD(keys=['image'], prob=0.1),
                RandSimulateLowResolutiond(keys=["image"], prob=0.25),
                RandShiftIntensityD(keys=["image"], offsets=0.1, prob=0.25),
                RandAdjustContrastD(keys=["image"], prob=0.25),
                EnsureTyped(keys=["image", "label"]),
                AsDiscreted(keys=["label"], to_onehot=2, n_classes=2)
            ]) if typo == "train" else Compose([
                DownloadImage(keys=["image"]),
                MyCrop(keys=["image", "bounding_box"]),
                ScaleIntensityD(keys=["image"]),
                ResizeD(keys=["image"], spatial_size=(255, 255), mode='area'),
                EnsureTyped(keys=["image", "label"]),
                AsDiscreted(keys=["label"], to_onehot=2, n_classes=2)
            ])  
        
    def __len__(self):
        """Количество доступных объектов выбранной подвыборки."""
        return len(self.labels)

    def __getitem__(self, idx):
        """Получить словарь с изображением ROI и one-hot меткой класса."""
        element = self.labels[idx]
        
        x = self.transforms({'image': element['image'],
                             'bounding_box': [
                                    int(element['xtl']),
                                    int(element['ytl']),
                                    int(element['xbr']),
                                    int(element['ybr'])],
                             'label': element['classification_label']})
        return x
    
    def form_classification_labels(self):
        """Преобразовать строковые CVAT-теги в бинарные классификационные метки."""
        for idx in self.indices:
            self.labels[idx]['classification_label'] = self.labels_mapper[self.labels[idx][f'{self.task}_tag']]
        
    
    def get_labels(self):
        """Прочитать из CVAT XML изображения с рамкой головы и атрибутами снимка."""
        result = []
        tree = ET.parse(LABELS_XML)
        xml_root = tree.getroot()

        for child in xml_root:
            if child.tag == "image":
                info = defaultdict(str)
                info['image'] = child.attrib['name'].split('/')[-1]
                info['width'] = child.attrib['width']
                info['height'] = child.attrib['height']

                for picture_info in child:
                    if picture_info.tag == "box":
                        info['ROI'] = True
                        for key, value in picture_info.attrib.items():
                            info[key] = value

                    for classification_tag in picture_info:
                        info[classification_tag.attrib['name']] = classification_tag.text

                if 'ROI' in info.keys():
                    result.append(info)

        return result
    
    def get_all_labels_for_weighting(self):
        """Вернуть метки объектов текущей подвыборки для расчёта частот классов."""
        return [elem['classification_label'] for elem in self.labels]
        
    def prepare_for_task(self, info):
        """Выбрать запись заданной проекции и получить метку для нужной задачи.

        Для классификации патологии допускаются записи с ``quality_tag=good``.
        Возвращается ``None``, если запись не подходит по условиям фильтрации.
        """
        if info['plane_tag'] == self.plain:
            if self.task == 'quality':
                info['quality'] = self.mapper[info['quality_tag']]
                return info
            if self.task == 'pathology':
                if info['quality_tag'] == 'good':
                    info['pathology'] = self.mapper[info['pathology_tag']]
                    return info
                return None
        
        return None

    def make_partition(self, 
                       train_percentage,
                       val_percentage,
                       test_percentage):
        """Разбить изображения по группам и четырём задачам классификации.

        Сначала случайно выбираются индексы из ``range(100)`` с
        ``random_state=42`` и долями ``70/15/15``. Затем индекс каждой группы
        по модулю 100 определяет её подвыборку. Для каждой подвыборки
        формируются списки индексов для axial/sagittal и quality/pathology.
        Классы отдельно не стратифицируются.
        """
        all_groups = set()
        groups = {}
        quality_groups = set()
        for image in self.labels:
            group = image['image'].split('/')[0]
            all_groups.add(group)
            if group not in groups.keys(): 
                groups[group] = [0, 0]
            else:
                if 'pathology' in image.keys():
                    groups[group][image['pathology']] += 1
                else:
                    quality_groups.add(group)

        resulting_groups = groups.items()

        train_groups, test_groups, val_groups = set(), set(), set()
        train_part, test_val_part = train_test_split(np.arange(100), 
                                         test_size=(val_percentage + test_percentage) / 100, 
                                         random_state=42)

        val_part, test_part = train_test_split(test_val_part, 
                                         test_size=test_percentage / (val_percentage + test_percentage), 
                                         random_state=42)
        
        train_part, val_part, test_part = list(train_part), list(val_part), list(test_part)
        for idx, (group, _) in enumerate(resulting_groups):
            if idx % 100 in val_part:
                val_groups.add(group)
            elif idx % 100 in test_part:
                test_groups.add(group)
            else:
                train_groups.add(group)

        left_groups = list(set(list(quality_groups)) - set(list(groups.keys())))

        for idx, group in enumerate(left_groups):
            if idx % 100 in val_part:
                val_groups.add(group)
            elif idx % 100 in test_part:
                test_groups.add(group)
            else:
                train_groups.add(group)


        indices = {
            'train': {
                'full': [],
                'axial_pathology': [],
                'sagittal_pathology': [],
                'axial_quality': [],
                'sagittal_quality': []
            },
            'test': {
                'full': [],
                'axial_pathology': [],
                'sagittal_pathology': [],
                'axial_quality': [],
                'sagittal_quality': []
            },
            'val': {
                'full': [],
                'axial_pathology': [],
                'sagittal_pathology': [],
                'axial_quality': [],
                'sagittal_quality': []
            }
        }
            
        train_indices, test_indices, val_indices = [], [], []
        for idx, image in enumerate(self.labels):
            group = image['image'].split('/')[0]
            plane = image['plane_tag']
            if group in train_groups:
                indices['train']['full'].append(idx)
                indices['train'][f'{plane}_quality'].append(idx)
                if 'pathology_tag' in image.keys():
                    indices['train'][f'{plane}_pathology'].append(idx)
            elif group in val_groups:
                indices['val']['full'].append(idx)
                indices['val'][f'{plane}_quality'].append(idx)
                if 'pathology_tag' in image.keys():
                    indices['val'][f'{plane}_pathology'].append(idx)
            elif group in test_groups:
                indices['test']['full'].append(idx)
                indices['test'][f'{plane}_quality'].append(idx)
                if 'pathology_tag' in image.keys():
                    indices['test'][f'{plane}_pathology'].append(idx)

        return indices

class BalancedSoftmax(_Loss):
    """Функция потерь для классификации с дисбалансом классов.

    Args:
        frequencies: Частоты классов ``[class_0, class_1]`` в обучающей выборке.
    """
    def __init__(self, frequencies):
        super(BalancedSoftmax, self).__init__()
        freq = torch.tensor(frequencies)
        self.sample_per_class = freq

    def forward(self, input, label, reduction='mean'):
        """Рассчитать loss по логитам модели и истинным меткам классов."""
        return balanced_softmax_loss(label, input, self.sample_per_class, reduction)


def balanced_softmax_loss(labels, logits, sample_per_class, reduction):
    """Рассчитать cross-entropy после коррекции логитов по частотам классов.

    Args:
        labels: Целочисленные метки, форма ``[batch]``.
        logits: Логиты классификатора, форма ``[batch, n_classes]``.
        sample_per_class: Вектор размеров/частот классов, форма ``[n_classes]``.
        reduction: ``none``, ``mean`` или ``sum``.

    Returns:
        Значение Balanced Softmax Loss.
    """
    spc = sample_per_class.type_as(logits)
    spc = spc.unsqueeze(0).expand(logits.shape[0], -1)
    logits = logits + spc.log()
    loss = F_torch.cross_entropy(input=logits, target=labels, reduction=reduction)
    return loss


class Specificity(Metric):
    """Специфичность: TN / (TN + FP), доля верно определённого класса 0."""
    @reinit__is_reduced
    def reset(self):
        self._true_negatives = 0
        self._false_positives = 0
        super().reset()

    @reinit__is_reduced
    def update(self, output):
        y_pred, y = output
        
        if y_pred.ndimension() > 1 and y_pred.shape[1] > 1:
            y_pred = torch.argmax(y_pred, dim=1)
        
        y_pred = y_pred == 1
        y = y == 1
        
        true_neg = torch.logical_and(torch.logical_not(y_pred), torch.logical_not(y)).sum().item()
        false_pos = torch.logical_and(y_pred, torch.logical_not(y)).sum().item()
        
        self._true_negatives += true_neg
        self._false_positives += false_pos

    @sync_all_reduce("_true_negatives", "_false_positives")
    def compute(self):
        if self._true_negatives + self._false_positives == 0:
            return torch.Tensor([0.0])
        return torch.Tensor([self._true_negatives / (self._true_negatives + self._false_positives)])
    
class YoudensStatistics(Metric):
    """Индекс Юдена: чувствительность + специфичность − 1."""
    @reinit__is_reduced
    def reset(self):
        self._recall = Recall()
        self._specificity = Specificity()
        super().reset()

    @reinit__is_reduced
    def update(self, output):
        self._recall.update(output)
        self._specificity.update(output)

    def compute(self):
        recall = self._recall.compute()
        specificity = self._specificity.compute()
        return torch.Tensor([recall + specificity - 1])
    
class GeometricMean(Metric):
    """Геометрическое среднее чувствительности и специфичности."""
    @reinit__is_reduced
    def reset(self):
        self._recall = Recall()
        self._specificity = Specificity()
        super().reset()

    @reinit__is_reduced
    def update(self, output):
        self._recall.update(output)
        self._specificity.update(output)

    def compute(self):
        recall = self._recall.compute()
        specificity = self._specificity.compute()
        return torch.sqrt(torch.Tensor([recall * specificity]))

class NPV(Metric):
    """Отрицательная прогностическая ценность: TN / (TN + FN)."""
    @reinit__is_reduced
    def reset(self):
        self._true_negatives = 0
        self._false_negatives = 0
        super().reset()

    @reinit__is_reduced
    def update(self, output):
        y_pred, y = output
        
        if y_pred.ndimension() > 1 and y_pred.shape[1] > 1:
            y_pred = torch.argmax(y_pred, dim=1)
        
        y_pred = y_pred == 1
        y = y == 1
        
        true_neg = torch.logical_and(torch.logical_not(y_pred), torch.logical_not(y)).sum().item()
        false_neg = torch.logical_and(torch.logical_not(y_pred), y).sum().item()
        
        self._true_negatives += true_neg
        self._false_negatives += false_neg

    @sync_all_reduce("_true_negatives", "_false_negatives")
    def compute(self):
        if self._true_negatives + self._false_negatives == 0:
            return torch.Tensor([0.0])
        return torch.Tensor([self._true_negatives / (self._true_negatives + self._false_negatives)])
    
class MCC(Metric):
    """Коэффициент корреляции Мэтьюса для бинарной классификации."""
    @reinit__is_reduced
    def reset(self):
        self._true_positives = 0
        self._true_negatives = 0
        self._false_positives = 0
        self._false_negatives = 0
        super().reset()

    @reinit__is_reduced
    def update(self, output):
        y_pred, y = output
        
        if y_pred.ndimension() > 1 and y_pred.shape[1] > 1:
            y_pred = torch.argmax(y_pred, dim=1)
        
        y_pred = y_pred == 1
        y = y == 1
        
        self._true_positives += torch.logical_and(y_pred, y).sum().item()
        self._true_negatives += torch.logical_and(torch.logical_not(y_pred), torch.logical_not(y)).sum().item()
        self._false_positives += torch.logical_and(y_pred, torch.logical_not(y)).sum().item()
        self._false_negatives += torch.logical_and(torch.logical_not(y_pred), y).sum().item()

    @sync_all_reduce("_true_positives", "_true_negatives", "_false_positives", "_false_negatives")
    def compute(self):
        numerator = (self._true_positives * self._true_negatives - 
                    self._false_positives * self._false_negatives)
        
        denominator = torch.sqrt(torch.tensor(
            (self._true_positives + self._false_positives) *
            (self._true_positives + self._false_negatives) *
            (self._true_negatives + self._false_positives) *
            (self._true_negatives + self._false_negatives)
        ).float())
        
        if denominator == 0:
            return torch.Tensor([0.0])
        return torch.Tensor([numerator / denominator])
    
class BrierScore(Metric):
    """Оценка Брайера: средняя квадратичная ошибка вероятностного прогноза."""
    @reinit__is_reduced
    def reset(self):
        self._y_pred = []
        self._y = []
        super().reset()

    @reinit__is_reduced
    def update(self, output):
        y_pred, y = output
        self._y_pred.append(y_pred)
        self._y.append(y)

    @sync_all_reduce("_y_pred", "_y")
    def compute(self):
        y_pred = torch.cat(self._y_pred, dim=0)
        y = torch.cat(self._y, dim=0)
        
        if y_pred.ndim > 1 and y_pred.shape[1] > 1:
            # Multiclass case
            y_one_hot = torch.zeros_like(y_pred)
            y_one_hot.scatter_(1, y.unsqueeze(1), 1)
            return torch.Tensor(brier_score_loss(y_one_hot.cpu().numpy(), y_pred.cpu().numpy()))
        else:
            # Binary case
            if y_pred.ndim > 1:
                y_pred = y_pred[:, 1]  # Take the positive class probabilities
            y = y.float()
            return torch.Tensor([brier_score_loss(y.cpu().numpy(), y_pred.cpu().numpy())])
        
class YoudensJStatistic(Metric):
    """Индекс Юдена с подбором порога по ROC-кривой.

    Для каждого класса выбирается порог, максимизирующий TPR − FPR.
    В многоклассовом случае возвращается среднее по классам.

    Args:
        output_transform: Преобразует выход Ignite-движка в пару ``(pred, label)``.
        return_threshold: Вместе с индексом вернуть подобранный порог.
    """
    def __init__(self, output_transform: Callable = lambda x: x, return_threshold: bool = False):
        self._return_threshold = return_threshold
        super().__init__(output_transform=output_transform)

    @reinit__is_reduced
    def reset(self):
        self._y_pred = []
        self._y = []
        super().reset()

    @reinit__is_reduced
    def update(self, output):
        y_pred, y = output
        self._y_pred.append(y_pred)
        self._y.append(y)

    @sync_all_reduce("_y_pred", "_y")
    def compute(self):
        y_pred = torch.cat(self._y_pred, dim=0)
        y = torch.cat(self._y, dim=0)
        # Handle binary and multiclass cases
        if y_pred.ndim > 1 and y_pred.shape[1] > 1:
            # Multiclass case - compute for each class and average
            n_classes = y_pred.shape[1]
            j_stats = []
            thresholds = []
            
            for i in range(n_classes):
                class_y = (y == i).float()
                class_y_pred = y_pred[:, i]
                
                # Compute ROC curve
                fpr, tpr, thresh = roc_curve(class_y.cpu().numpy(), 
                                            class_y_pred.cpu().numpy())
                
                # Compute Youden's J statistic for each threshold
                j = tpr + (1 - fpr) - 1
                optimal_idx = np.argmax(j)
                
                j_stats.append(j[optimal_idx])
                thresholds.append(thresh[optimal_idx])
            
            # Average across classes
            optimal_j = np.mean(j_stats)
            optimal_threshold = np.mean(thresholds)
        else:
            # Binary case
            if y_pred.ndim > 1:
                y_pred = y_pred[:, 1]  # Take positive class probabilities
            
            fpr, tpr, thresh = roc_curve(y.cpu().numpy(), y_pred.cpu().numpy())
            j = tpr + (1 - fpr) - 1
            optimal_idx = np.argmax(j)
            
            optimal_j = j[optimal_idx]
            optimal_threshold = thresh[optimal_idx]
        
        if self._return_threshold:
            return torch.Tensor([optimal_j, optimal_threshold])
        return torch.Tensor([optimal_j])
