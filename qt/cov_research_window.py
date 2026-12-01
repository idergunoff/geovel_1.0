"""Qt frontend for the persistent COV research queue."""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from html import escape
import json
from pathlib import Path
import sqlite3
import sys

import pandas as pd
from PyQt5 import QtCore, QtWidgets

from cov_research import CovStore
from cross_object_validation import ClassResult, ObjectResult
from qt.cross_object_report import CrossObjectReport, cross_object_info_progress
from qt.work_windows import show_work_window


STATUS_NAMES = {
    'queued': 'В очереди', 'ready': 'Запланировано', 'running': 'Выполняется',
    'paused': 'Прервано', 'done': 'Готово', 'partial': 'Есть ошибки в объектах', 'failed': 'Ошибка',
    'removed': 'Снято с очереди',
}
EVENT_PREFIX = b'GEOVEL_COV '


def _time_label(timestamp):
    return datetime.fromtimestamp(timestamp).strftime('%d.%m.%Y %H:%M') if timestamp else '—'


class CovController(QtCore.QObject):
    changed = QtCore.pyqtSignal()

    def __init__(self, owner, database, notify, info_widget):
        super().__init__(owner)
        self.owner = owner
        database = Path(database).resolve()
        self.store = CovStore(database.with_name(f'{database.stem}_cov.sqlite'))
        self.notify = notify
        self.info_widget = info_widget
        self.window = None
        self.active = None
        self.batch_started = False
        self.open_when_ready = set()
        self.writer = None
        self.pending = []
        self.snapshot_writer = ThreadPoolExecutor(max_workers=1, thread_name_prefix='cov-snapshot')
        self._closing = False
        self._stdout = b''
        self._stderr = b''
        self._rows = ()
        self.process = QtCore.QProcess(self)
        self.process.readyReadStandardOutput.connect(self._read_output)
        self.process.readyReadStandardError.connect(self._read_error)
        self.process.finished.connect(self._completed)
        self.process.errorOccurred.connect(self._process_error)
        self.timer = QtCore.QTimer(self, interval=700)
        self.timer.timeout.connect(self.poll)
        self.timer.start()
        QtWidgets.QApplication.instance().aboutToQuit.connect(self.shutdown)
        self.poll()

    def submit(self, research, *, immediate=False):
        if not immediate:
            self.show_window()
        self.notify(f'COV · Подготовка исследования «{escape(research.title)}»', 'blue')
        future = self.snapshot_writer.submit(self.store.add, research, ready=immediate)
        self.pending.append((future, immediate))

    def start_queue(self):
        self.batch_started = True
        self.store.start_queue()
        self.poll()

    def pause_queue(self):
        self.batch_started = False
        self.store.pause_pending()
        self.poll()

    def retry(self, job_id):
        self.store.retry(job_id)
        self.poll()

    def remove_from_queue(self, job_id):
        try:
            removed = self.store.remove_from_queue(job_id)
        except sqlite3.Error as error:
            self.notify(f'COV · {escape(str(error))}', 'red')
            return
        if not removed:
            self.notify('COV · Очередь изменилась. Проверьте статус исследования.', 'darkorange')
        self.poll()

    def repeat(self, job_id):
        try:
            self.store.repeat(job_id)
        except ValueError as error:
            QtWidgets.QMessageBox.information(self.window, 'COV', str(error))
        self.poll()

    def show_window(self):
        if self.window is None:
            self.window = CovResearchWindow(self)
            self.window.destroyed.connect(self._window_closed)
            show_work_window(self.window)
        else:
            self.window.showNormal()
            self.window.raise_()
            self.window.activateWindow()

    def _window_closed(self, *_):
        self.window = None

    def open_report(self, job_id):
        saved = self.store.report(job_id)
        if saved is None:
            return
        settings, result, timestamp = saved
        locations = pd.DataFrame(settings['locations'], columns=['object_id', 'well_id', 'x', 'y'])
        report = CrossObjectReport(
            result, settings['model'], classification=settings['classification'], well_locations=locations,
            uses_saved_predictions=any(name.startswith('model_') for name in settings['features']),
            saved_at=_time_label(timestamp), research_settings=settings, parent=self.owner,
        )
        report.setWindowTitle(f'{report.windowTitle()} · {settings["title"]}')
        show_work_window(report)

    def _submissions(self):
        for future, immediate in self.pending[:]:
            if not future.done():
                continue
            self.pending.remove((future, immediate))
            try:
                job_id = future.result()
            except Exception as error:
                self.notify(f'COV · {escape(str(error))}', 'red')
                continue
            status = self.store.status(job_id)
            if status == 'removed':
                continue
            if status == 'done':
                self.notify('COV · Найден сохранённый результат.', 'green')
                if immediate:
                    self.open_report(job_id)
                elif self.window is not None:
                    self.window.select_history(job_id)
            else:
                if self.batch_started:
                    self.store.retry(job_id)
                if immediate:
                    self.open_when_ready.add(job_id)
                    self.show_window()

    def poll(self):
        if self._closing:
            return
        try:
            self._poll()
        except (OSError, RuntimeError, ValueError, sqlite3.Error) as error:
            self.notify(f'COV · {escape(str(error))}', 'red')

    def _poll(self):
        self._submissions()
        rows = tuple(self.store.jobs())
        if self.active is None and any(row['status'] in ('ready', 'running') for row in rows):
            claim = self.store.claim(resume=self.batch_started)
            rows = tuple(self.store.jobs())
            if claim is not None:
                self._start_worker(*claim, rows)
        if self.batch_started and not self.pending and not any(
            row['status'] in ('ready', 'running') for row in rows
        ):
            self.batch_started = False
        for row in rows:
            job_id = row['id']
            if job_id in self.open_when_ready and row['status'] in ('done', 'partial', 'failed', 'paused', 'removed'):
                self.open_when_ready.remove(job_id)
                if row['has_result'] and row['status'] != 'removed':
                    self.open_report(job_id)
        if rows != self._rows:
            self._rows = rows
            self.changed.emit()

    def _start_worker(self, job_id, token, rows):
        self.active = (job_id, token)
        self._stdout = self._stderr = b''
        settings = json.loads(next(row['summary'] for row in rows if row['id'] == job_id))
        self.notify(f'COV · Начало «{escape(settings["title"])}» · {escape(settings["model"])}', 'blue')
        self.writer = cross_object_info_progress(
            self.notify, self.info_widget, classification=settings['classification'],
        )
        worker = Path(__file__).resolve().parents[1] / 'cov_worker.py'
        self.process.start(sys.executable, ['-u', str(worker), str(self.store.path), str(job_id), token])

    def _read_output(self):
        self._stdout += bytes(self.process.readAllStandardOutput())
        while b'\n' in self._stdout:
            line, self._stdout = self._stdout.split(b'\n', 1)
            if not line.startswith(EVENT_PREFIX):
                continue
            message = json.loads(line[len(EVENT_PREFIX):])
            if message['event'] == 'object' and self.writer:
                row = message['row']
                row['classes'] = tuple(ClassResult(**item) for item in row['classes'])
                self.writer(message['number'], message['total'], ObjectResult(**row), message['elapsed'])
            elif message['event'] == 'message':
                self.notify(escape(message['text']), 'darkorange')

    def _read_error(self):
        self._stderr = (self._stderr + bytes(self.process.readAllStandardError()))[-8192:]

    def _process_error(self, error):
        if error == QtCore.QProcess.FailedToStart:
            self._completed(1, QtCore.QProcess.CrashExit)

    def _completed(self, code, _exit_status):
        self._read_output()
        self._read_error()
        if self.active is None:
            return
        job_id, token = self.active
        self.active = None
        self.writer = None
        if self.store.status(job_id) == 'running':
            error = self._stderr.decode(errors='replace').strip().splitlines()
            reason = error[-1] if error else self.process.errorString()
            self.store.interrupt(job_id, token, f'Фоновый процесс завершился · {reason}', failed=True)
        status = self.store.status(job_id)
        self.notify(f'COV · {STATUS_NAMES[status]}', 'green' if status == 'done' else 'darkorange')
        self.poll()

    def shutdown(self):
        if self._closing:
            return
        self._closing = True
        self.timer.stop()
        self.snapshot_writer.shutdown(wait=True)
        if self.batch_started or self.active is not None or any(immediate for _, immediate in self.pending):
            self.store.pause_pending()
        if self.active is not None:
            self.store.interrupt(*self.active, 'GeoVel закрыт. Можно продолжить с сохранённых объектов.')
            self.active = None
            self.process.kill()
            self.process.waitForFinished(2500)


class CovResearchWindow(QtWidgets.QDialog):
    def __init__(self, controller):
        super().__init__(controller.owner)
        self.controller = controller
        self.setWindowTitle('Исследования COV')
        self.resize(980, 480)
        layout = QtWidgets.QVBoxLayout(self)
        self.tabs = QtWidgets.QTabWidget()
        layout.addWidget(self.tabs)
        self.remove_button = self._button(
            'Удалить из очереди', lambda: self._act(self.queue_table, controller.remove_from_queue),
        )
        self.remove_button.setToolTip('Сохранённый отчёт останется в истории. Задание можно добавить снова.')
        self.queue_table = self._tab('Очередь', [
            self._button('Запустить очередь', controller.start_queue),
            self._button('Пауза после текущего', controller.pause_queue),
            self._button('Продолжить выбранное', lambda: self._act(self.queue_table, controller.retry)),
            self.remove_button,
        ])
        self.queue_table.itemSelectionChanged.connect(self._update_remove_button)
        self.history_table = self._tab('История', [
            self._button('Открыть отчёт', lambda: self._act(self.history_table, controller.open_report)),
            self._button('Пересчитать', lambda: self._act(self.history_table, controller.repeat)),
        ])
        self.history_table.cellDoubleClicked.connect(
            lambda *_: self._act(self.history_table, controller.open_report)
        )
        self.controller.changed.connect(self.reload)
        self.reload()

    @staticmethod
    def _button(text, callback):
        button = QtWidgets.QPushButton(text)
        button.clicked.connect(callback)
        return button

    def _tab(self, name, actions):
        widget = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(widget)
        table = QtWidgets.QTableWidget(0, 7)
        table.setHorizontalHeaderLabels(['№', 'Исследование', 'Модель', 'Статус', 'Объекты', 'Дата', 'Примечание'])
        table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        table.setSelectionMode(QtWidgets.QAbstractItemView.SingleSelection)
        table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        table.setAlternatingRowColors(True)
        table.verticalHeader().hide()
        header = table.horizontalHeader()
        header.setSectionResizeMode(QtWidgets.QHeaderView.ResizeToContents)
        header.setSectionResizeMode(1, QtWidgets.QHeaderView.Stretch)
        header.setSectionResizeMode(6, QtWidgets.QHeaderView.Stretch)
        layout.addWidget(table)
        row = QtWidgets.QHBoxLayout()
        for button in actions:
            row.addWidget(button)
        row.addStretch(1)
        layout.addLayout(row)
        self.tabs.addTab(widget, name)
        return table

    @staticmethod
    def _selected(table):
        item = table.item(table.currentRow(), 0)
        return item.data(QtCore.Qt.UserRole) if item and item.isSelected() else None

    def _act(self, table, callback):
        job_id = self._selected(table)
        if job_id is not None:
            callback(job_id)

    def select_history(self, job_id):
        self.reload()
        self.tabs.setCurrentIndex(1)
        for index in range(self.history_table.rowCount()):
            if self.history_table.item(index, 0).data(QtCore.Qt.UserRole) == job_id:
                self.history_table.selectRow(index)
                break

    def reload(self):
        rows = self.controller._rows
        self._show_rows(self.queue_table, [row for row in rows if row['status'] not in ('done', 'removed')])
        self._update_remove_button()
        history = [row for row in rows if row['has_result'] or row['status'] == 'failed']
        history.sort(key=lambda row: row['result_at'] or row['ended'] or row['created'], reverse=True)
        self._show_rows(self.history_table, history)

    def _update_remove_button(self):
        selected = self._selected(self.queue_table)
        self.remove_button.setEnabled(any(
            row['id'] == selected and row['status'] not in ('running', 'done', 'removed')
            for row in self.controller._rows
        ))

    def _show_rows(self, table, rows):
        selected = self._selected(table)
        scrollbar = table.verticalScrollBar()
        top = scrollbar.value()
        table.setRowCount(len(rows))
        for index, row in enumerate(rows):
            data = json.loads(row['summary'])
            values = (
                str(row['id']), data['title'],
                f'{data["model"]} · {"классификация" if data["classification"] else "регрессия"}',
                STATUS_NAMES[row['status']], f'{row["progress"]} из {row["total"]}',
                _time_label(row['result_at'] or row['ended'] or row['created']), row['message'],
            )
            for column, value in enumerate(values):
                item = QtWidgets.QTableWidgetItem(value)
                item.setToolTip(value)
                if column == 2:
                    features = ', '.join(data['features'])
                    minimum = data['minimum_well_share']
                    item.setToolTip(f'{value}\n{data["description"].strip()}\nПризнаки · {features}\n'
                                    f'Минимальная доля скважин на объекте · {minimum:.0%}')
                if not column:
                    item.setData(QtCore.Qt.UserRole, row['id'])
                table.setItem(index, column, item)
            if selected == row['id']:
                table.selectRow(index)
        scrollbar.setValue(top)


def cov_controller(owner, notify, info_widget):
    from models_db.model import DATABASE_NAME

    controller = getattr(owner, '_cov_research', None)
    if controller is None:
        try:
            controller = CovController(owner, DATABASE_NAME, notify, info_widget)
        except sqlite3.Error as error:
            raise OSError(f'Не удалось открыть хранилище COV. {error}') from error
        owner._cov_research = controller
    return controller


def add_cov_enqueue_button(layout, callback):
    button = QtWidgets.QPushButton('В очередь COV')
    button.setObjectName('pushButton_cov_enqueue')
    button.setToolTip('Сохранить настройки и набор скважин для пакетного расчёта.')
    button.clicked.connect(callback)
    layout.addWidget(button, layout.rowCount(), 0, 1, layout.columnCount())
