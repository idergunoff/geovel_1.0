"""Execute a COV research job without constructing any GeoVel windows."""

import argparse
from dataclasses import asdict
import json
import logging
import random
from threading import Event, Thread

import numpy as np
import pandas as pd

from cov_research import CovStore, engine_signature
from cross_object_validation import evaluate_cross_object
from spatial_lgbm import SpatialLGBMClassifier, SpatialLGBMRegressor, classifier_spatial_fit_params
from training_pipelines import ClassifierPipeline, FrozenControls, RegressionPipeline


EVENT_PREFIX = 'GEOVEL_COV '


def emit(event, **values):
    try:
        print(EVENT_PREFIX + json.dumps(dict(event=event, **values)), flush=True)
    except BrokenPipeError:
        pass


def run_job(store, job_id, token, emit_event=emit):
    stop = Event()

    def heartbeat():
        while not stop.wait(4):
            try:
                if not store.pulse(job_id, token):
                    return
            except Exception:
                logging.exception('Could not refresh the COV job heartbeat')

    timer = Thread(target=heartbeat, daemon=True)
    timer.start()
    try:
        settings, inputs = store.get_input(job_id, token)
        if settings['engine'] != engine_signature():
            raise ValueError('Изменилась версия расчёта. Добавьте исследование с текущими настройками.')
        classification = settings['classification']
        controls = FrozenControls(settings['controls'])
        labels = tuple(settings['labels']) if classification else None
        binary = {label: index for index, label in enumerate(labels or ())}
        selected_torch = (controls.buttonGroup.checkedButton().text() == 'TORCH'
                          and not controls.checkBox_stack_vote.isChecked())
        torch_used = controls.buttonGroup.checkedButton().text() == 'TORCH'
        torch = None
        if torch_used:
            import torch
        if classification:
            builder = ClassifierPipeline(controls, notify=lambda text, _: emit_event('message', text=text))
        else:
            builder = RegressionPipeline(controls)
        coords = inputs.get('spatial')

        def predict_fold(X, y, train, test):
            seed = settings['seed']
            random.seed(seed)
            np.random.seed(seed)
            if torch is not None:
                torch.manual_seed(seed)
            x_train = X[train]
            if classification:
                y_train, model, _, pipe, _, x_train = builder.build(y[train], x_train)
                if selected_torch:
                    dtype = np.int64 if controls.comboBox_loss_torch.currentText() == 'CrossEntropy' else np.float32
                    y_train = np.asarray([binary[label] for label in y_train], dtype=dtype)
            else:
                pipe, _, _ = builder.build(x_train)
                model = pipe.named_steps['model']
                y_train = y[train].astype(np.float32)
            fit_params = {}
            if isinstance(model, SpatialLGBMClassifier):
                fit_params = classifier_spatial_fit_params(coords[train], len(x_train))
            elif isinstance(model, SpatialLGBMRegressor):
                fit_params = {'model__spatial_coordinates': coords[train]}
            pipe.fit(x_train, y_train, **fit_params)
            prediction = pipe.predict(X[test])
            return np.asarray(labels)[prediction.astype(int)] if classification and selected_torch else prediction

        def object_complete(number, total, row, elapsed):
            store.update_progress(job_id, token, number)
            emit_event('object', number=number, total=total, row=asdict(row), elapsed=elapsed)

        result = evaluate_cross_object(
            inputs['X'], inputs['y'], pd.DataFrame({'object_id': inputs['objects'], 'well_id': inputs['wells']}),
            {int(key): label for key, label in settings['titles'].items()}, predict_fold,
            labels=labels, minimum_well_share=settings['minimum_well_share'],
            on_object_complete=object_complete,
            load_prediction=lambda object_id: store.read_checkpoint(job_id, object_id),
            on_prediction=lambda object_id, prediction: store.checkpoint(job_id, token, object_id, prediction),
        )
        partial = any(row.note.startswith('Ошибка фолда') for row in result.objects)
        store.finish(job_id, token, result, partial=partial)
    except Exception as error:
        logging.exception('COV job %s failed', job_id)
        store.interrupt(job_id, token, str(error), failed=True)
        return 1
    finally:
        stop.set()
        timer.join()
    return 0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('database')
    parser.add_argument('job_id', type=int)
    parser.add_argument('token')
    args = parser.parse_args()
    return run_job(CovStore(args.database), args.job_id, args.token)


if __name__ == '__main__':
    raise SystemExit(main())
