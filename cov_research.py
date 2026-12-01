"""Persistent jobs, immutable inputs and reports for cross-object validation."""

from contextlib import contextmanager
from dataclasses import asdict, dataclass
from functools import lru_cache
from hashlib import sha256
from importlib.metadata import PackageNotFoundError, version
from io import BytesIO
import json
from pathlib import Path
import sqlite3
import time
from uuid import uuid4

import numpy as np
import pandas as pd

from cross_object_validation import ClassResult, CrossObjectResult, ObjectResult, RegressionPredictions


def _json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False)


def archive_arrays(**arrays):
    buffer = BytesIO()
    np.savez_compressed(buffer, **arrays)
    return buffer.getvalue()


def read_arrays(payload):
    with np.load(BytesIO(payload), allow_pickle=False) as archive:
        return {name: archive[name] for name in archive.files}


@lru_cache(maxsize=1)
def engine_signature():
    digest = sha256(b'GeoVel COV v1')
    for name in ('cov_worker.py', 'cross_object_validation.py', 'training_pipelines.py', 'training_torch.py',
                 'spatial_lgbm.py', 'geochem_preprocessing.py'):
        digest.update(Path(__file__).with_name(name).read_bytes())
    for package in ('numpy', 'scipy', 'pandas', 'scikit-learn', 'imbalanced-learn', 'lightgbm',
                    'xgboost', 'torch', 'skorch'):
        try:
            current = version(package)
        except PackageNotFoundError:
            current = ''
        digest.update(_json((package, current)).encode())
    return digest.hexdigest()


@dataclass
class Research:
    analysis_id: str
    title: str
    model: str
    classification: bool
    controls: dict
    labels: tuple
    minimum_well_share: float
    features: tuple
    values: np.ndarray
    target: np.ndarray
    samples: pd.DataFrame
    titles: dict
    locations: pd.DataFrame
    row_keys: np.ndarray
    spatial: np.ndarray | None = None
    seed: int = 0
    description: str = ''
    mask_id: str | None = None

    def inputs(self):
        arrays = dict(
            X=np.asarray(self.values), y=np.asarray(self.target, dtype=str if self.classification else float),
            objects=self.samples['object_id'].to_numpy(dtype=np.int64, na_value=0),
            wells=self.samples['well_id'].to_numpy(dtype=np.int64, na_value=0),
            rows=np.asarray(self.row_keys, dtype=str),
        )
        if self.spatial is not None:
            arrays['spatial'] = np.asarray(self.spatial)
        return arrays

    def metadata(self):
        return dict(
            analysis=str(self.analysis_id), title=self.title, model=self.model,
            classification=self.classification, controls=self.controls, labels=self.labels,
            minimum_well_share=self.minimum_well_share, features=self.features, seed=self.seed,
            titles={str(key): value for key, value in self.titles.items()},
            locations=self.locations.to_dict(orient='records'),
            engine=engine_signature(), description=self.description, mask_id=self.mask_id, row_count=len(self.values),
        )


def _array_signature(arrays):
    digest = sha256()
    for name, array in arrays.items():
        array = np.ascontiguousarray(array)
        digest.update(_json((name, array.shape, array.dtype.str)).encode())
        digest.update(memoryview(array).cast('B') if array.size else b'')
    return digest.hexdigest()


def serialize_result(result):
    metadata = dict(
        objects=[asdict(row) for row in result.objects], score=result.score,
        wells_checked=int(result.wells_checked), wells_total=int(result.wells_total),
        rows_without_object=result.rows_without_object, rows_without_well=result.rows_without_well,
        classes=[asdict(row) for row in result.classes],
    )
    predictions = result.regression_predictions
    archive = archive_arrays(**vars(predictions)) if predictions is not None else None
    return _json(metadata), archive


def load_result(metadata, archive):
    info = json.loads(metadata)
    info['classes'] = tuple(ClassResult(**row) for row in info['classes'])
    for row in info['objects']:
        row['classes'] = tuple(ClassResult(**item) for item in row['classes'])
    info['objects'] = [ObjectResult(**row) for row in info['objects']]
    if archive is not None:
        info['regression_predictions'] = RegressionPredictions(**read_arrays(archive))
    return CrossObjectResult(**info)


class CovStore:
    STALE_SECONDS = 35

    def __init__(self, path):
        self.path = Path(path).resolve()
        with self.connect() as db:
            db.execute('PRAGMA journal_mode=WAL')
            db.executescript('''
                CREATE TABLE IF NOT EXISTS cov_inputs (
                    signature TEXT PRIMARY KEY, payload BLOB NOT NULL
                );
                CREATE TABLE IF NOT EXISTS cov_jobs (
                    id INTEGER PRIMARY KEY, signature TEXT NOT NULL,
                    input_signature TEXT NOT NULL REFERENCES cov_inputs(signature),
                    metadata TEXT NOT NULL, summary TEXT NOT NULL, status TEXT NOT NULL, token TEXT,
                    heartbeat REAL, created REAL NOT NULL, ended REAL,
                    progress INTEGER NOT NULL DEFAULT 0, total INTEGER NOT NULL,
                    message TEXT NOT NULL DEFAULT '', result TEXT, predictions BLOB, result_at REAL
                );
                CREATE INDEX IF NOT EXISTS cov_jobs_by_signature
                    ON cov_jobs(signature, status, id);
                CREATE TABLE IF NOT EXISTS cov_checkpoints (
                    job_id INTEGER NOT NULL REFERENCES cov_jobs(id),
                    object_id INTEGER NOT NULL, prediction BLOB NOT NULL,
                    PRIMARY KEY (job_id, object_id)
                );
            ''')

    @contextmanager
    def connect(self):
        db = sqlite3.connect(self.path, timeout=8)
        db.row_factory = sqlite3.Row
        db.execute('PRAGMA foreign_keys=ON')
        try:
            with db:
                yield db
        finally:
            db.close()

    def add(self, research, *, ready=False):
        arrays = research.inputs()
        metadata = research.metadata()
        summary = {key: metadata[key] for key in (
            'title', 'model', 'classification', 'features', 'description', 'minimum_well_share',
        )}
        input_key = _array_signature(arrays)
        identity = {key: value for key, value in metadata.items()
                    if key not in ('title', 'description', 'mask_id', 'row_count')}
        # Keep legacy lookups for unmasked requests while recording the identity of each selected mask.
        if research.mask_id is not None:
            identity['mask_id'] = research.mask_id
        signature = sha256(_json((input_key, identity)).encode()).hexdigest()
        with self.connect() as db:
            existing = db.execute('SELECT 1 FROM cov_inputs WHERE signature=?', (input_key,)).fetchone()
        payload = archive_arrays(**arrays) if existing is None else None
        with self.connect() as db:
            db.execute('BEGIN IMMEDIATE')
            match = db.execute('''
                SELECT id, status FROM cov_jobs WHERE signature=?
                ORDER BY CASE status WHEN 'done' THEN 0 WHEN 'running' THEN 1 WHEN 'removed' THEN 3 ELSE 2 END,
                         id DESC LIMIT 1
            ''', (signature,)).fetchone()
            if match is not None:
                if match['status'] == 'removed':
                    db.execute("UPDATE cov_jobs SET status=?, ended=NULL, message='' WHERE id=?",
                               ('ready' if ready else 'queued', match['id']))
                elif ready and match['status'] in ('queued', 'paused', 'partial', 'failed'):
                    db.execute("UPDATE cov_jobs SET status='ready', message='' WHERE id=?", (match['id'],))
                return match['id']
            if payload is not None:
                db.execute('INSERT OR IGNORE INTO cov_inputs VALUES (?, ?)', (input_key, payload))
            total = int(np.count_nonzero(np.unique(arrays['objects'])))
            return db.execute('''
                INSERT INTO cov_jobs(signature, input_signature, metadata, summary, status, created, total)
                VALUES (?, ?, ?, ?, ?, ?, ?)
            ''', (signature, input_key, _json(metadata), _json(summary),
                  'ready' if ready else 'queued', time.time(), total)).lastrowid

    def status(self, job_id):
        with self.connect() as db:
            return db.execute('SELECT status FROM cov_jobs WHERE id=?', (job_id,)).fetchone()['status']

    def jobs(self):
        with self.connect() as db:
            return db.execute('''
                SELECT id, summary, status, created, ended, progress, total, message, result_at,
                       result_at IS NOT NULL AS has_result
                FROM cov_jobs ORDER BY id
            ''').fetchall()

    def start_queue(self):
        with self.connect() as db:
            db.execute("UPDATE cov_jobs SET status='ready' WHERE status IN ('queued','paused')")

    def retry(self, job_id):
        with self.connect() as db:
            db.execute("""
                UPDATE cov_jobs SET status='ready', message=''
                WHERE id=? AND status IN ('failed','partial','paused','queued')
            """, (job_id,))

    def pause_pending(self):
        with self.connect() as db:
            db.execute("UPDATE cov_jobs SET status='queued' WHERE status='ready'")

    def remove_from_queue(self, job_id):
        """Hide a job from the queue and retain its report and checkpoints."""
        with self.connect() as db:
            cursor = db.execute("""
                UPDATE cov_jobs SET status='removed', message=''
                WHERE id=? AND status IN ('queued','ready','paused','partial','failed')
            """, (job_id,))
            return cursor.rowcount == 1

    def repeat(self, job_id):
        with self.connect() as db:
            job = db.execute('SELECT signature, input_signature, metadata, summary, total FROM cov_jobs WHERE id=?',
                             (job_id,)).fetchone()
            if job is None or json.loads(job['metadata'])['engine'] != engine_signature():
                raise ValueError('Добавьте новое исследование с текущими настройками расчёта.')
            return db.execute('''
                INSERT INTO cov_jobs(signature, input_signature, metadata, summary, status, created, total)
                VALUES (?, ?, ?, ?, 'ready', ?, ?)
            ''', (job['signature'], job['input_signature'], job['metadata'], job['summary'],
                  time.time(), job['total'])).lastrowid

    def claim(self, *, resume=False):
        now = time.time()
        with self.connect() as db:
            db.execute('BEGIN IMMEDIATE')
            db.execute("""
                UPDATE cov_jobs SET status=?, token=NULL, message=?
                WHERE status='running' AND heartbeat < ?
            """, ('ready' if resume else 'paused', 'Прервано. Можно продолжить с сохранённых объектов.',
                  now - self.STALE_SECONDS))
            if db.execute("SELECT 1 FROM cov_jobs WHERE status='running'").fetchone():
                return None
            row = db.execute("SELECT id FROM cov_jobs WHERE status='ready' ORDER BY id LIMIT 1").fetchone()
            if row is None:
                return None
            token = uuid4().hex
            db.execute("UPDATE cov_jobs SET status='running', token=?, heartbeat=? WHERE id=?",
                       (token, now, row['id']))
            return row['id'], token

    def pulse(self, job_id, token):
        with self.connect() as db:
            return db.execute('UPDATE cov_jobs SET heartbeat=? WHERE id=? AND token=?',
                              (time.time(), job_id, token)).rowcount == 1

    def get_input(self, job_id, token):
        with self.connect() as db:
            job = db.execute('''
                SELECT job.metadata, data.payload FROM cov_jobs job
                JOIN cov_inputs data ON job.input_signature=data.signature
                WHERE job.id=? AND job.token=?
            ''', (job_id, token)).fetchone()
        if job is None:
            raise RuntimeError('Задание больше не выполняется.')
        return json.loads(job['metadata']), read_arrays(job['payload'])

    def read_checkpoint(self, job_id, object_id):
        with self.connect() as db:
            row = db.execute('SELECT prediction FROM cov_checkpoints WHERE job_id=? AND object_id=?',
                             (job_id, object_id)).fetchone()
        return None if row is None else read_arrays(row[0])['value']

    def checkpoint(self, job_id, token, object_id, predictions):
        values = np.asarray(predictions)
        if values.dtype.hasobject:
            values = values.astype(str)
        payload = archive_arrays(value=values)
        with self.connect() as db:
            cursor = db.execute('''
                INSERT OR REPLACE INTO cov_checkpoints
                SELECT id, ?, ? FROM cov_jobs WHERE id=? AND token=?
            ''', (object_id, payload, job_id, token))
            if not cursor.rowcount:
                raise RuntimeError('Задание больше не выполняется.')

    def update_progress(self, job_id, token, number):
        with self.connect() as db:
            db.execute('UPDATE cov_jobs SET progress=max(progress, ?) WHERE id=? AND token=?',
                       (number, job_id, token))

    def finish(self, job_id, token, result, *, partial=False):
        metadata, predictions = serialize_result(result)
        finished = time.time()
        with self.connect() as db:
            cursor = db.execute('''
                UPDATE cov_jobs SET status=?, token=NULL, ended=?, progress=total, result=?, predictions=?, message=?,
                                    result_at=?
                WHERE id=? AND token=?
            ''', ('partial' if partial else 'done', finished, metadata, predictions,
                  'Ошибки отдельных объектов. Можно продолжить расчёт.' if partial else '', finished, job_id, token))
            if cursor.rowcount and not partial:
                db.execute('DELETE FROM cov_checkpoints WHERE job_id=?', (job_id,))

    def interrupt(self, job_id, token, message, *, failed=False):
        with self.connect() as db:
            db.execute('''
                UPDATE cov_jobs SET status=?, token=NULL, ended=?, message=? WHERE id=? AND token=?
            ''', ('failed' if failed else 'paused', time.time(), message, job_id, token))

    def report(self, job_id):
        with self.connect() as db:
            row = db.execute('SELECT metadata, result, predictions, result_at FROM cov_jobs WHERE id=?',
                             (job_id,)).fetchone()
        if row is None or row['result'] is None:
            return None
        return json.loads(row['metadata']), load_result(row['result'], row['predictions']), row['result_at']
