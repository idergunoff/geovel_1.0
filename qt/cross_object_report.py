from collections import Counter
from datetime import timedelta
from html import escape

from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.figure import Figure
from PyQt5 import QtCore, QtGui, QtWidgets

from cov_report_export import SAVED_PREDICTIONS_NOTE
from qt.cross_object_charts import (
    format_score, plot_class_recalls, plot_object_quality, plot_regression_predictions, plot_well_map,
)
from qt.cross_object_export import CrossObjectExportDialog
from qt.cov_report_settings import CovReportSettings
from qt.work_windows import show_work_window


def cross_object_info_progress(set_info, info_widget, *, classification):
    """Return a callback that displays each COV result as soon as it is ready."""
    checked_count = 0
    checked_time = 0.0
    metric = 'Сбалансированная точность' if classification else 'MAE'

    def report(number, total, row, elapsed):
        nonlocal checked_count, checked_time
        details = [f'COV {number}/{total} «{row.title}»', f'{row.wells} скв.']
        if row.score is not None:
            details.append(f'{metric} {format_score(row.score, classification)}')
        if row.note:
            details.append(' '.join(row.note.split()))
        for item in row.classes:
            if item.wells:
                summary = f'{item.label} — {item.wells} скв.'
                if item.recall is not None:
                    summary += f', верно {item.recall:.1%}'
                details.append(summary)

        details.append(f'Время {elapsed:.1f} с')
        if row.checked:
            checked_count += 1
            checked_time += elapsed
        if checked_count and number < total:
            remaining = timedelta(seconds=round(checked_time / checked_count * (total - number)))
            details.append(f'Осталось ≈ {remaining}')

        set_info(escape(' · '.join(details)), 'blue' if row.checked else 'darkorange')
        info_widget.viewport().repaint()

    return report


class _ChartToolbar(NavigationToolbar2QT):
    toolitems = tuple(
        item for item in NavigationToolbar2QT.toolitems if item[0] not in {'Subplots', 'Customize'}
    )


class CrossObjectReport(QtWidgets.QDialog):
    def __init__(
        self, result, model_name, *, classification, well_locations=None, uses_saved_predictions=False, parent=None,
        saved_at=None, research_settings=None,
    ):
        super().__init__(parent)
        self.setWindowTitle(f'Проверка по объектам · {model_name}')
        self.resize(980, 680)
        layout = QtWidgets.QVBoxLayout(self)
        layout.addWidget(self._summary(result, classification))
        if saved_at is not None:
            layout.addWidget(QtWidgets.QLabel(f'Сохранённый расчёт · {saved_at}'))
        if classification and result.wells_checked:
            if result.score is None:
                detail = 'Для общего итога нужны прогнозы по всем классам.'
            else:
                detail = 'Доля верных по классам  ·  ' + '  ·  '.join(
                    f'{item.label} {item.recall:.1%}' for item in result.classes
                )
            label = QtWidgets.QLabel(detail)
            label.setTextFormat(QtCore.Qt.PlainText)
            label.setWordWrap(True)
            layout.addWidget(label)

        duplicates = Counter(row.title for row in result.objects)
        titles = {
            row.object_id: f'{row.title} (ID {row.object_id})' if duplicates[row.title] > 1 else row.title
            for row in result.objects
        }
        tabs = QtWidgets.QTabWidget()
        layout.addWidget(tabs, stretch=1)

        page, canvas = self._chart_page(height=max(340, 85 + 31 * len(result.objects)))
        plot_object_quality(canvas.figure, result, titles, classification=classification)
        tabs.addTab(page, 'По объектам')

        page, canvas = self._chart_page()
        annotations = plot_well_map(
            canvas.figure, result, titles, well_locations, classification=classification,
        )
        if annotations:
            mapped = well_locations['well_id'].nunique()
            if mapped < result.wells_total:
                page.layout().insertWidget(0, QtWidgets.QLabel(
                    f'Координаты доступны для {mapped} из {result.wells_total} скважин'
                ))
            self._map_tooltips(canvas, annotations)
        tabs.addTab(page, 'Карта скважин')

        if classification:
            page, canvas = self._chart_page(height=max(340, 116 + 40 * len(result.objects)))
            plot_class_recalls(canvas.figure, result, titles)
            tabs.addTab(page, 'По классам')
        else:
            tabs.addTab(self._prediction_page(result, titles), 'Факт и прогноз')

        tabs.addTab(self._table(result, titles, classification), 'Таблица')
        if research_settings is not None:
            tabs.addTab(CovReportSettings(research_settings), 'Настройки исследования')

        excluded = []
        if result.rows_without_object:
            excluded.append(f'Измерений без найденного объекта — {result.rows_without_object}')
        if result.rows_without_well:
            excluded.append(f'Измерений вне оценки по скважинам — {result.rows_without_well}')
        if uses_saved_predictions:
            excluded.append(SAVED_PREDICTIONS_NOTE)
        if excluded:
            label = QtWidgets.QLabel('\n'.join(excluded))
            label.setWordWrap(True)
            layout.addWidget(label)

        buttons = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Close)
        export = buttons.addButton('Экспорт для отчёта', QtWidgets.QDialogButtonBox.ActionRole)
        export.setEnabled(bool(result.objects))
        export.clicked.connect(lambda: show_work_window(CrossObjectExportDialog(
            result, titles, well_locations, model_name, classification=classification,
            uses_saved_predictions=uses_saved_predictions, parent=self,
        )))
        buttons.button(QtWidgets.QDialogButtonBox.Close).setText('Закрыть')
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    @staticmethod
    def _summary(result, classification):
        panel = QtWidgets.QFrame()
        panel.setObjectName('covSummary')
        panel.setStyleSheet(
            'QFrame#covSummary { background: palette(base); border: 1px solid palette(midlight); border-radius: 8px; }'
        )
        layout = QtWidgets.QGridLayout(panel)
        layout.setContentsMargins(15, 8, 15, 10)
        layout.setVerticalSpacing(2)
        layout.setHorizontalSpacing(22)
        layout.setColumnStretch(0, 3)
        layout.setColumnStretch(1, 2)
        layout.setColumnStretch(2, 2)
        metric = 'Сбалансированная точность' if classification else 'Средняя абсолютная ошибка (MAE)'
        checked = sum(row.checked for row in result.objects)
        for column, (label, value) in enumerate((
            (metric, format_score(result.score, classification)),
            ('Проверено объектов', f'{checked} из {len(result.objects)}'),
            ('Проверено скважин', f'{result.wells_checked} из {result.wells_total}'),
        )):
            name = QtWidgets.QLabel(label)
            name.setWordWrap(True)
            layout.addWidget(name, 0, column, alignment=QtCore.Qt.AlignTop)
            number = QtWidgets.QLabel(value)
            font = number.font()
            font.setPointSize(font.pointSize() + (11 if column == 0 else 6))
            font.setBold(True)
            number.setFont(font)
            layout.addWidget(number, 1, column)
        return panel

    @staticmethod
    def _chart_page(*, height=None):
        page = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(page)
        layout.setContentsMargins(4, 2, 4, 4)
        figure = Figure(layout='constrained')
        canvas = FigureCanvasQTAgg(figure)
        layout.addWidget(_ChartToolbar(canvas, page))
        if height is None:
            layout.addWidget(canvas, stretch=1)
        else:
            canvas.setMinimumHeight(height)
            scroll = QtWidgets.QScrollArea()
            scroll.setFrameShape(QtWidgets.QFrame.NoFrame)
            scroll.setWidgetResizable(True)
            scroll.setWidget(canvas)
            layout.addWidget(scroll, stretch=1)
        return page, canvas

    @staticmethod
    def _map_tooltips(canvas, annotations):
        def show_tooltip(event):
            for artist, label in annotations.items():
                if event.inaxes is artist.axes and artist.contains(event)[0]:
                    tooltip = escape(label).replace('\n', '<br>')
                    QtWidgets.QToolTip.showText(QtGui.QCursor.pos(), tooltip, canvas)
                    return
            QtWidgets.QToolTip.hideText()

        canvas.mpl_connect('motion_notify_event', show_tooltip)
        canvas.mpl_connect('figure_leave_event', lambda _: QtWidgets.QToolTip.hideText())

    def _prediction_page(self, result, titles):
        page, canvas = self._chart_page()
        selector = QtWidgets.QComboBox()
        selector.addItem('Все проверенные объекты', None)
        for row in result.objects:
            if row.checked:
                selector.addItem(titles[row.object_id], row.object_id)
        if selector.count() > 1:
            page.layout().insertWidget(0, selector)

        def redraw():
            plot_regression_predictions(canvas.figure, result.regression_predictions, selector.currentData())
            canvas.toolbar.update()
            canvas.draw_idle()

        selector.currentIndexChanged.connect(redraw)
        redraw()
        return page

    @staticmethod
    def _table(result, titles, classification):
        table = QtWidgets.QTableWidget(len(result.objects), 4)
        table.setHorizontalHeaderLabels(['Объект', 'Скважин', 'Качество', 'Примечание'])
        table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        table.setAlternatingRowColors(True)
        table.setWordWrap(True)
        table.verticalHeader().hide()
        header = table.horizontalHeader()
        header.setSectionResizeMode(QtWidgets.QHeaderView.ResizeToContents)
        header.setSectionResizeMode(0, QtWidgets.QHeaderView.Interactive)
        header.resizeSection(0, 180)
        header.setSectionResizeMode(3, QtWidgets.QHeaderView.Stretch)
        for index, row in enumerate(result.objects):
            present = [item for item in row.classes if item.wells]
            notes = []
            if row.note:
                notes.append(row.note)
            if len(present) == 1 and row.checked:
                item = present[0]
                notes.append(f'Только класс {item.label} · верно {item.recall:.1%}')
            elif present and row.checked and row.score is None:
                notes.append('В объекте только часть классов')
            if present:
                notes.append(' · '.join(f'{item.label} — {item.wells} скв.' for item in present))
            if row.wells == 1:
                notes.append('Одна скважина')
            for column, value in enumerate((
                titles[row.object_id], str(row.wells), format_score(row.score, classification), '\n'.join(notes),
            )):
                item = QtWidgets.QTableWidgetItem(value)
                item.setToolTip(value)
                table.setItem(index, column, item)
        table.resizeRowsToContents()
        return table
