"""Leave-one-object-out scores with an equal total weight per well."""

import logging
from dataclasses import dataclass
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.model_selection import LeaveOneGroupOut


LOGGER = logging.getLogger(__name__)


@dataclass
class ClassResult:
    label: str
    wells: int
    recall: float | None


@dataclass
class ObjectResult:
    object_id: int
    title: str
    wells: int
    checked: bool = False
    score: float | None = None
    classes: tuple[ClassResult, ...] = ()
    note: str = ''


@dataclass
class RegressionPredictions:
    object_ids: np.ndarray
    actual: np.ndarray
    predicted: np.ndarray


@dataclass
class CrossObjectResult:
    objects: list[ObjectResult]
    score: float | None
    wells_checked: int
    wells_total: int
    rows_without_object: int
    rows_without_well: int
    classes: tuple[ClassResult, ...]
    regression_predictions: RegressionPredictions | None = None


def _weights(wells):
    _, inverse, counts = np.unique(wells, return_inverse=True, return_counts=True)
    return 1 / counts[inverse]


def _classification_metrics(actual, wells, labels, predicted=None):
    weights = _weights(wells)
    classes = []
    for label in labels:
        mask = actual == label
        count = np.unique(wells[mask]).size
        recall = None
        if count and predicted is not None:
            recall = float(np.average(predicted[mask] == label, weights=weights[mask]))
        classes.append(ClassResult(str(label), count, recall))

    score = None
    if len(classes) >= 2 and all(result.recall is not None for result in classes):
        score = float(np.mean([result.recall for result in classes]))
    return score, tuple(classes)


def evaluate_cross_object(
    X, y, samples, object_titles, predict_fold, *,
    labels=None, minimum_well_share=0, progress=None, on_object_complete=None,
    load_prediction=None, on_prediction=None,
):
    """Call predict_fold with training and test row positions.

    A null well ID marks training-only data. on_object_complete receives the
    fold number, total, final object result, and time spent in seconds.
    """
    y = np.asarray(y)
    groups = samples['object_id'].to_numpy(dtype=np.int64, na_value=0)
    wells = samples['well_id'].to_numpy(dtype=np.int64, na_value=0)
    if len(X) != len(y) or len(y) != len(groups):
        raise ValueError('Число строк признаков, целевых значений и разметки различается.')

    classification = labels is not None
    if classification:
        labels = tuple(dict.fromkeys([*labels, *pd.unique(y[groups != 0])]))
    else:
        y = y.astype(float)

    known = np.flatnonzero(groups)
    total_wells = np.unique(wells[(groups != 0) & (wells != 0)]).size
    object_ids = np.unique(groups[known])
    if len(object_ids) > 1:
        folds = LeaveOneGroupOut().split(known, groups=groups[known])
    elif len(object_ids):
        folds = [(np.empty(0, dtype=int), np.arange(len(known)))]
    else:
        folds = []

    objects = []
    test_positions = []
    predictions = []
    for number, (train, test) in enumerate(folds, start=1):
        train = known[train]
        test = known[test]
        object_id = int(groups[test[0]])
        test = test[wells[test] != 0]
        test_wells = np.unique(wells[test])
        row = ObjectResult(object_id, object_titles[object_id], len(test_wells))
        objects.append(row)
        if progress is not None:
            progress(number, len(object_ids), row.title)

        started = perf_counter()
        try:
            if classification:
                _, row.classes = _classification_metrics(y[test], wells[test], labels)
            if not row.wells:
                row.note = 'Нет измерений по скважинам'
                continue
            if row.wells / total_wells < minimum_well_share:
                row.note = 'Пропущен по порогу доли скважин'
                continue
            # A well can be linked to profiles on several objects.
            train = train[~np.isin(wells[train], test_wells)]
            if not train.size:
                row.note = 'Нет данных для обучения после исключения объекта и его скважин'
                continue
            if classification:
                train_labels = set(y[train])
                missing = [str(label) for label in pd.unique(y[test]) if label not in train_labels]
                if missing:
                    row.note = 'В обучении отсутствуют классы ' + ', '.join(missing)
                    continue
                if len(train_labels) < 2:
                    row.note = 'В обучении только один класс'
                    continue

            cached = load_prediction(object_id) if load_prediction is not None else None
            try:
                predicted = np.asarray(predict_fold(X, y, train, test) if cached is None else cached).reshape(-1)
                if len(predicted) != len(test):
                    raise ValueError('Число прогнозов не совпадает с числом проверяемых измерений.')
                if classification:
                    if not np.all(np.isin(predicted, labels)):
                        raise ValueError('Модель вернула неизвестные метки классов.')
                else:
                    predicted = predicted.astype(float)
                    if not np.isfinite(predicted).all() or not np.isfinite(y[test]).all():
                        raise ValueError('Обнаружены неконечные значения в прогнозах или цели.')
            except Exception as error:
                if cached is not None:
                    raise ValueError(f'Повреждены сохранённые прогнозы объекта {object_titles[object_id]}.') from error
                LOGGER.exception('Cross-object validation failed for object %s', object_id)
                row.note = f'Ошибка фолда · {error or type(error).__name__}'
                continue

            row.checked = True
            if classification:
                row.score, row.classes = _classification_metrics(y[test], wells[test], labels, predicted)
            else:
                row.score = float(np.average(np.abs(y[test] - predicted), weights=_weights(wells[test])))
            if on_prediction is not None and cached is None:
                on_prediction(object_id, predicted)
            test_positions.append(test)
            predictions.append(predicted)
        finally:
            if on_object_complete is not None and (row.checked or row.note):
                on_object_complete(number, len(object_ids), row, perf_counter() - started)

    tested = np.concatenate(test_positions) if test_positions else np.empty(0, dtype=int)
    predicted = np.concatenate(predictions) if predictions else None
    score, classes = None, ()
    regression_predictions = None
    if classification:
        score, classes = _classification_metrics(y[tested], wells[tested], labels, predicted)
    elif tested.size:
        actual = y[tested]
        errors = np.abs(actual - predicted)
        score = float(np.average(errors, weights=_weights(wells[tested])))
        regression_predictions = RegressionPredictions(groups[tested], actual, predicted)
    objects.sort(key=lambda row: (-row.wells, row.title.casefold(), row.object_id))
    return CrossObjectResult(
        objects, score, np.unique(wells[tested]).size, total_wells,
        int((groups == 0).sum()), int(((groups != 0) & (wells == 0)).sum()), classes,
        regression_predictions,
    )
