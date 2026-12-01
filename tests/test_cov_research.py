import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import pandas as pd
import pytest

from cov_research import CovStore, Research
from cov_worker import run_job
from cross_object_validation import CrossObjectResult


def research(classification=False):
    objects = np.repeat([1, 2, 3], 4)
    wells = np.repeat([10, 11, 20, 21, 30, 31], 2)
    values = np.tile([0., 1., 2., 3.], 3)
    controls = {
        'checkBox_pca': False, 'checkBox_stack_vote': False, 'checkBox_baggig': False,
    }
    if classification:
        controls.update({
            'buttonGroup': 'DTC', 'checkBox_splitter_rnd': False, 'checkBox_log': False,
            'checkBox_power_trans': False, 'checkBox_norm_l1': False,
            'checkBox_stdscaler': False, 'checkBox_power_trans_after': False,
            'checkBox_robscaler': False, 'checkBox_mnmxscaler': False,
            'checkBox_mxabsscaler': False, 'checkBox_smote': False, 'checkBox_adasyn': False,
            'checkBox_calibr': False,
        })
    else:
        controls.update({
            'buttonGroup': 'LR', 'checkBox_fit_intercept': True,
            'checkBox_stdscaler_reg': False, 'checkBox_robscaler_reg': False,
            'checkBox_mnmxscaler_reg': False, 'checkBox_mxabsscaler_reg': False,
        })
    return Research(
        '8', 'Учебный набор', controls['buttonGroup'], classification, controls,
        ('А', 'Б') if classification else (), 0, ('X',), values[:, None],
        np.where(values < 2, 'А', 'Б') if classification else 3 + 2 * values,
        pd.DataFrame({'object_id': objects, 'well_id': wells}), {i: f'Объект {i}' for i in (1, 2, 3)},
        pd.DataFrame([(1, 10, 42., 21.)], columns=['object_id', 'well_id', 'x', 'y']),
        np.array([f'{object_id}_{well_id}_{i}' for i, (object_id, well_id) in enumerate(zip(objects, wells))]),
    )


def test_restart_resumes_saved_object_and_same_request_opens_history(tmp_path, monkeypatch):
    from training_pipelines import RegressionPipeline

    path = tmp_path / 'cov.sqlite'
    original = research()
    store = CovStore(path)
    job_id = store.add(original)
    assert store.status(job_id) == 'queued'
    assert store.claim() is None
    store.start_queue()
    _, token = store.claim()
    store.checkpoint(job_id, token, 1, original.target[:4])
    store.update_progress(job_id, token, 1)
    store.interrupt(job_id, token, 'Пауза')

    store = CovStore(path)
    assert store.status(job_id) == 'paused'
    assert store.add(original, ready=True) == job_id
    resumed_id, resumed_token = store.claim()
    assert resumed_id == job_id
    calls = []
    old = RegressionPipeline.build

    def record(self, x, **options):
        calls.append(len(x))
        return old(self, x, **options)

    monkeypatch.setattr(RegressionPipeline, 'build', record)
    assert run_job(store, job_id, resumed_token, lambda *_args, **_options: None) == 0
    assert calls == [8, 8]
    assert store.status(job_id) == 'done'
    info, result, saved_at = store.report(job_id)
    assert saved_at and info['locations'][0]['well_id'] == 10
    np.testing.assert_allclose(result.regression_predictions.predicted, original.target)
    assert store.add(original, ready=True) == job_id
    assert store.claim() is None

    original.controls['checkBox_fit_intercept'] = False
    other = store.add(original)
    assert other != job_id
    with store.connect() as db:
        assert db.execute('SELECT count(*) FROM cov_inputs').fetchone()[0] == 1
    original.target[0] += 1
    edited = store.add(original)
    assert edited not in (job_id, other)
    repeat = store.repeat(job_id)
    repeated_job, repeated_token = store.claim()
    assert repeated_job == repeat
    settings, inputs = store.get_input(repeat, repeated_token)
    assert settings['controls']['checkBox_fit_intercept']
    assert inputs['y'][0] == 3
    assert store.status(job_id) == 'done'


def test_classification_worker_runs_as_a_separate_process(tmp_path):
    store = CovStore(tmp_path / 'cov.sqlite')
    job = store.add(research(True), ready=True)
    first, token = store.claim()
    assert job == first
    assert store.claim() is None
    worker = Path(__file__).resolve().parents[1] / 'cov_worker.py'
    process = subprocess.run(
        [sys.executable, str(worker), str(store.path), str(job), token],
        capture_output=True, text=True, timeout=40,
        env=dict(os.environ, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1'),
    )
    assert process.returncode == 0, process.stderr
    events = [json.loads(line.split(' ', 1)[1]) for line in process.stdout.splitlines()
              if line.startswith('GEOVEL_COV ')]
    assert [event['number'] for event in events] == [1, 2, 3]
    _, result, _ = store.report(job)
    assert result.score == 1
    assert result.wells_checked == 6


def test_queue_recovers_a_lost_worker_and_keeps_its_checkpoint(tmp_path):
    path = tmp_path / 'cov.sqlite'
    store = CovStore(path)
    original = research()
    job = store.add(original, ready=True)
    _, token = store.claim()
    store.checkpoint(job, token, 1, original.target[:4])
    with store.connect() as db:
        db.execute('UPDATE cov_jobs SET heartbeat=? WHERE id=?', (time.time() - store.STALE_SECONDS - 1, job))

    reopened = CovStore(path)
    assert reopened.claim() is None
    assert reopened.status(job) == 'paused'
    reopened.start_queue()
    recovered, new_token = reopened.claim()
    assert recovered == job and new_token != token
    assert not store.pulse(job, token)
    np.testing.assert_array_equal(reopened.read_checkpoint(job, 1), original.target[:4])


def test_removed_jobs_stay_out_of_queue_and_keep_saved_reports(tmp_path):
    path = tmp_path / 'cov.sqlite'
    store = CovStore(path)
    original = research()
    partial = store.add(original, ready=True)
    _, token = store.claim()
    assert not store.remove_from_queue(partial)
    store.checkpoint(partial, token, 1, original.target[:4])
    report = CrossObjectResult([], 0., 2, 6, 0, 0, ())
    store.finish(partial, token, report, partial=True)

    waiting = store.add(research(True), ready=True)
    assert store.remove_from_queue(waiting)
    assert store.remove_from_queue(partial)
    assert not store.remove_from_queue(partial)

    reopened = CovStore(path)
    reopened.start_queue()
    reopened.retry(waiting)
    assert reopened.claim() is None
    assert reopened.status(waiting) == 'removed'
    assert reopened.report(partial)[1] == report

    assert reopened.add(original) == partial
    assert reopened.status(partial) == 'queued'
    assert reopened.claim() is None
    assert reopened.add(original, ready=True) == partial
    running, token = reopened.claim()
    assert running == partial
    np.testing.assert_array_equal(reopened.read_checkpoint(partial, 1), original.target[:4])
    reopened.finish(partial, token, report)
    assert not reopened.remove_from_queue(partial)


def test_history_opens_saved_model_settings_and_feature_mask(tmp_path, monkeypatch):
    os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
    qt = pytest.importorskip('PyQt5.QtWidgets')
    from qt.cross_object_report import CrossObjectReport
    from qt.cov_research_window import CovController

    app = qt.QApplication.instance() or qt.QApplication([])
    owner = qt.QMainWindow()
    controller = CovController(owner, tmp_path / 'local.sqlite', lambda *_: None, qt.QTextEdit(owner))
    store = controller.store
    try:
        task = research()
        task.minimum_well_share = 0.10
        old_metadata = task.metadata()
        del old_metadata['mask_id'], old_metadata['row_count']
        with monkeypatch.context() as legacy:
            legacy.setattr(task, 'metadata', lambda: old_metadata)
            older = store.add(task, ready=True)
        assert store.add(task) == older

        task.minimum_well_share = 0.15
        unmasked = store.add(task, ready=True)
        task.minimum_well_share = 0.10
        task.mask_id = '7'
        masked = store.add(task, ready=True)
        assert masked not in {older, unmasked}
        assert store.add(task) == masked
        task.mask_id = '8'
        assert store.add(task) not in {older, masked}
        task.controls['checkBox_fit_intercept'] = False
        task.features = ('Отредактированный признак',)
        for expected in [older, unmasked, masked]:
            job_id, token = store.claim()
            assert job_id == expected
            assert run_job(store, job_id, token, lambda *_args, **_kwargs: None) == 0

        controller.poll()
        controller.show_window()
        for job_id, mask_hint, minimum in [
            (older, 'Сведения о маске не сохранены', '10.00%'),
            (unmasked, 'Не использовалась', '15.00%'),
            (masked, 'Использовалась · ID 7', '10.00%'),
        ]:
            controller.window.select_history(job_id)
            history = controller.window.history_table
            history.cellDoubleClicked.emit(history.currentRow(), 0)
            report = owner.findChildren(CrossObjectReport)[-1]
            tabs = report.findChild(qt.QTabWidget)
            page = tabs.widget(tabs.count() - 1)
            assert tabs.tabText(tabs.count() - 1) == 'Настройки исследования'
            assert mask_hint in [label.text() for label in page.findChildren(qt.QLabel)]
            assert 'Линейная регрессия (LR)' in [label.text() for label in page.findChildren(qt.QLabel)]
            assert page.findChild(qt.QPlainTextEdit, 'covReportFeatures').toPlainText() == 'X'
            assert page.findChild(qt.QTabWidget).tabText(1) == 'Признаки (1)'
            tree = page.findChild(qt.QTreeWidget, 'covReportParameters')
            values = {}
            for index in range(tree.topLevelItemCount()):
                group = tree.topLevelItem(index)
                values.update((group.child(row).text(0), group.child(row).text(1))
                              for row in range(group.childCount()))
            assert values['Свободный член'] == 'Да'
            assert values['Минимальная доля скважин на объекте'] == minimum
            if job_id != older:
                assert values['Строк в исходной выборке'] == '12'
            report.close()
    finally:
        controller.shutdown()
        owner.close()
        app.processEvents()
