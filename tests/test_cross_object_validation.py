import numpy as np
import pandas as pd
import pytest

from cross_object_validation import evaluate_cross_object


def test_classification_pools_predictions_and_balances_classes_and_wells():
    # The same well contributes 100 measurements. The last object contains only A.
    samples = pd.DataFrame({
        'object_id': [1] * 101 + [2, 2, 3],
        'well_id': [10] * 100 + [11, 20, 21, 30],
    })
    actual = np.array(['А'] * 100 + ['Б', 'А', 'Б', 'А'])
    predicted = np.array(['А'] * 101 + ['Б', 'Б', 'А'])

    def predict_fold(X, y, train, test):
        assert set(samples.object_id.iloc[train]).isdisjoint(samples.object_id.iloc[test])
        return X[test]

    result = evaluate_cross_object(
        predicted, actual, samples, {1: 'Север', 2: 'Юг', 3: 'Восток'},
        predict_fold, labels=['А', 'Б'],
    )

    assert result.score == pytest.approx((2 / 3 + 0.5) / 2)
    assert [item.recall for item in result.classes] == pytest.approx([2 / 3, 0.5])
    assert result.wells_checked == result.wells_total == 5
    single_class = result.objects[-1]
    assert single_class.checked and single_class.score is None
    assert [(item.label, item.wells, item.recall) for item in single_class.classes] == [
        ('А', 1, 1.0), ('Б', 0, None),
    ]


def test_regression_mae_uses_one_total_weight_per_well():
    samples = pd.DataFrame({'object_id': [1] * 100 + [2, 2], 'well_id': [10] * 100 + [20, 21]})
    errors = np.array([1.] * 100 + [3., 5.])
    result = evaluate_cross_object(
        errors, np.zeros(len(samples)), samples, {1: 'Первый', 2: 'Второй'},
        lambda X, y, train, test: X[test],
    )

    assert result.score == pytest.approx(3.)
    assert {row.object_id: row.score for row in result.objects} == pytest.approx({1: 1., 2: 4.})


def test_shared_wells_are_excluded_from_training_and_failed_folds_show_coverage():
    samples = pd.DataFrame({
        'object_id': pd.array([1, 1, 2, 2, 3, 3, None], dtype='Int64'),
        'well_id': pd.array([10, 11, 10, 20, 30, None, 99], dtype='Int64'),
    })
    events = []

    def predict_fold(X, y, train, test):
        events.append(('fit', samples.object_id.iloc[test[0]]))
        assert 6 not in train
        assert set(samples.well_id.iloc[train].dropna()).isdisjoint(samples.well_id.iloc[test])
        assert 5 not in test
        if test[0] == 2:
            raise ValueError('Пример ошибки')
        if test[0] == 0:
            assert 5 in train
        return X[test]

    def on_object_complete(number, total, row, elapsed):
        assert total == 3 and elapsed >= 0
        events.append(('result', number, row.checked, row.score))

    result = evaluate_cross_object(
        np.array([1, 3, 99, 99, 5, 99, 99]), np.zeros(len(samples)), samples,
        {1: 'Одинаковые названия', 2: 'Одинаковые названия', 3: 'Восток'}, predict_fold,
        on_object_complete=on_object_complete,
    )
    assert events == [
        ('fit', 1), ('result', 1, True, 2.0),
        ('fit', 2), ('result', 2, False, None),
        ('fit', 3), ('result', 3, True, 5.0),
    ]
    assert result.score == pytest.approx(3.)
    assert result.wells_checked == 3
    assert result.wells_total == 4
    assert result.rows_without_object == result.rows_without_well == 1
    assert not result.objects[1].checked
    assert 'Пример ошибки' in result.objects[1].note
    predictions = result.regression_predictions
    np.testing.assert_array_equal(predictions.object_ids, [1, 1, 3])
    np.testing.assert_array_equal(predictions.actual, [0, 0, 0])
    np.testing.assert_array_equal(predictions.predicted, [1, 3, 5])


def test_missing_training_class_and_filter_are_reported():
    samples = pd.DataFrame({'object_id': [1, 1, 2, 3], 'well_id': [10, 11, 20, 30]})
    actual = np.array(['А', 'А', 'Б', 'Б'])
    reported = []
    result = evaluate_cross_object(
        actual, actual, samples, {1: 'Первый', 2: 'Второй', 3: 'Третий'},
        lambda X, y, train, test: pytest.fail('No fold can be evaluated'),
        labels=['А', 'Б'], minimum_well_share=0.3,
        on_object_complete=lambda number, total, row, elapsed: reported.append(row.note),
    )

    assert result.score is None
    assert result.wells_checked == 0
    assert 'отсутствуют классы А' in result.objects[0].note
    assert all('порог' in row.note for row in result.objects[1:])
    assert reported == [row.note for row in result.objects]
