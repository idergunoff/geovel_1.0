from io import BytesIO
from pathlib import Path

from PyQt5 import QtCore, QtGui, QtWidgets

from app_settings import save_file_in_window
from cov_report_export import DPI, GRAPH_TITLES, REPORT_SIZES, build_report_figure, plan_report, save_report
from qt.work_windows import confirm_in_window


class CrossObjectExportDialog(QtWidgets.QDialog):
    def __init__(
        self, result, titles, locations, model_name, *, classification, uses_saved_predictions=False, parent=None,
    ):
        super().__init__(parent)
        self.setWindowTitle('Экспорт COV для отчёта')
        self.resize(1100, 745)
        self.result = result
        self.titles = titles
        self.locations = locations
        self.model_name = model_name
        self.classification = classification
        self.uses_saved_predictions = uses_saved_predictions
        self._plan = None
        self._preview_size = None

        layout = QtWidgets.QVBoxLayout(self)
        content = QtWidgets.QHBoxLayout()
        layout.addLayout(content, stretch=1)
        controls = QtWidgets.QWidget()
        controls.setMaximumWidth(330)
        column = QtWidgets.QVBoxLayout(controls)
        column.setContentsMargins(0, 0, 0, 0)
        content.addWidget(controls)

        charts = QtWidgets.QGroupBox('Рисунки')
        chart_layout = QtWidgets.QVBoxLayout(charts)
        kinds = ('quality', 'map', 'classes' if classification else 'predictions')
        self.charts = {}
        for kind in kinds:
            check = QtWidgets.QCheckBox(GRAPH_TITLES[kind])
            check.setChecked(kind == 'quality')
            self.charts[kind] = check
            chart_layout.addWidget(check)
        column.addWidget(charts)

        objects = QtWidgets.QGroupBox('Объекты на рисунках')
        object_layout = QtWidgets.QVBoxLayout(objects)
        filter_row = QtWidgets.QFormLayout()
        self.minimum = QtWidgets.QSpinBox()
        self.minimum.setRange(0, max((row.wells for row in result.objects), default=0))
        self.minimum.setSpecialValueText('Все')
        filter_row.addRow('Минимум скважин', self.minimum)
        object_layout.addLayout(filter_row)
        self.objects = QtWidgets.QListWidget()
        self.objects.setToolTip('Снимите отметки с объектов, которые нужно скрыть на рисунках.')
        self.objects.setMinimumHeight(145)
        self.objects.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        self.objects.setTextElideMode(QtCore.Qt.ElideRight)
        for row in result.objects:
            item = QtWidgets.QListWidgetItem(f'{row.wells} скв. · {titles[row.object_id]}')
            item.setData(QtCore.Qt.UserRole, row.object_id)
            item.setData(QtCore.Qt.UserRole + 1, row.wells)
            item.setFlags(item.flags() | QtCore.Qt.ItemIsUserCheckable)
            item.setCheckState(QtCore.Qt.Checked)
            item.setToolTip(item.text())
            self.objects.addItem(item)
        object_layout.addWidget(self.objects)
        actions = QtWidgets.QHBoxLayout()
        select_all = QtWidgets.QPushButton('Выбрать все')
        clear = QtWidgets.QPushButton('Снять выбор')
        select_all.clicked.connect(lambda: self._select_objects(QtCore.Qt.Checked))
        clear.clicked.connect(lambda: self._select_objects(QtCore.Qt.Unchecked))
        actions.addWidget(select_all)
        actions.addWidget(clear)
        object_layout.addLayout(actions)
        self.selection_summary = QtWidgets.QLabel()
        self.selection_summary.setWordWrap(True)
        object_layout.addWidget(self.selection_summary)
        column.addWidget(objects, stretch=1)

        output = QtWidgets.QGroupBox('Файл')
        output_layout = QtWidgets.QFormLayout(output)
        self.size_selector = QtWidgets.QComboBox()
        for size in REPORT_SIZES:
            self.size_selector.addItem(size.label, size)
        output_layout.addRow('Ширина рисунка', self.size_selector)
        self.file_format = QtWidgets.QComboBox()
        self.file_format.addItem('PNG', 'png')
        self.file_format.addItem('PDF · один файл', 'pdf')
        output_layout.addRow('Формат', self.file_format)
        self.resolution = QtWidgets.QComboBox()
        for dpi in (150, DPI, 450, 600):
            self.resolution.addItem(f'{dpi} dpi', dpi)
        self.resolution.setCurrentIndex(self.resolution.findData(DPI))
        self.resolution.setToolTip('Для детальной карты или печати выберите большее разрешение PNG.')
        output_layout.addRow('Разрешение PNG', self.resolution)
        column.addWidget(output)

        preview = QtWidgets.QVBoxLayout()
        content.addLayout(preview, stretch=1)
        self.figure_selector = QtWidgets.QComboBox()
        self.figure_selector.setToolTip('Выберите рисунок для предпросмотра.')
        preview.addWidget(self.figure_selector)
        self.dimensions = QtWidgets.QLabel()
        preview.addWidget(self.dimensions)
        scroll = QtWidgets.QScrollArea()
        scroll.setAlignment(QtCore.Qt.AlignCenter)
        self.image = QtWidgets.QLabel()
        self.image.setAlignment(QtCore.Qt.AlignCenter)
        scroll.setWidget(self.image)
        preview.addWidget(scroll, stretch=1)

        self.status = QtWidgets.QLabel()
        self.status.setTextFormat(QtCore.Qt.PlainText)
        self.status.setWordWrap(True)
        self.status.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
        layout.addWidget(self.status)
        buttons = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Save | QtWidgets.QDialogButtonBox.Close)
        self.save_button = buttons.button(QtWidgets.QDialogButtonBox.Save)
        self.save_button.setText('Сохранить')
        buttons.button(QtWidgets.QDialogButtonBox.Close).setText('Закрыть')
        buttons.accepted.connect(self._save)
        buttons.rejected.connect(self.close)
        layout.addWidget(buttons)

        self._timer = QtCore.QTimer(self, singleShot=True, interval=100)
        self._timer.timeout.connect(self._refresh)
        for check in self.charts.values():
            check.toggled.connect(self._schedule_refresh)
        self.minimum.valueChanged.connect(self._apply_minimum)
        self.objects.itemChanged.connect(self._schedule_refresh)
        self.size_selector.currentIndexChanged.connect(self._schedule_refresh)
        self.file_format.currentIndexChanged.connect(self._update_status)
        self.resolution.currentIndexChanged.connect(self._update_dimensions)
        self.figure_selector.currentIndexChanged.connect(self._draw_preview)
        self._refresh()

    def _items(self):
        return (self.objects.item(index) for index in range(self.objects.count()))

    def _select_objects(self, state):
        with QtCore.QSignalBlocker(self.objects):
            for item in self._items():
                if item.flags() & QtCore.Qt.ItemIsEnabled:
                    item.setCheckState(state)
        self._schedule_refresh()

    def _apply_minimum(self, minimum):
        with QtCore.QSignalBlocker(self.objects):
            for item in self._items():
                flags = item.flags()
                enabled = item.data(QtCore.Qt.UserRole + 1) >= minimum
                item.setFlags(flags | QtCore.Qt.ItemIsEnabled if enabled else flags & ~QtCore.Qt.ItemIsEnabled)
        self._schedule_refresh()

    def _schedule_refresh(self):
        self.save_button.setEnabled(False)
        self._timer.start()

    def _refresh(self):
        current_chart = self.figure_selector.currentData()
        self._plan = plan_report(
            self.result, self.locations, [kind for kind, button in self.charts.items() if button.isChecked()],
            [item.data(QtCore.Qt.UserRole) for item in self._items() if item.checkState() == QtCore.Qt.Checked],
            self.minimum.value(),
        )
        self.selection_summary.setText(
            f'Выбрано {len(self._plan.selected)} из {len(self.result.objects)} объектов'
        )
        with QtCore.QSignalBlocker(self.figure_selector):
            self.figure_selector.clear()
            for index, chart in enumerate(self._plan.figures):
                self.figure_selector.addItem(chart.caption, chart)
                if current_chart and current_chart.kind == chart.kind:
                    self.figure_selector.setCurrentIndex(index)
        self.save_button.setEnabled(bool(self._plan.figures))
        self._update_status()
        self._draw_preview()

    def _update_status(self):
        png = self.file_format.currentData() == 'png'
        self.resolution.setEnabled(png)
        self._update_dimensions()
        if self._plan is None:
            return
        if self._plan.unavailable:
            names = ', '.join(GRAPH_TITLES[kind] for kind in self._plan.unavailable)
            self.status.setText(f'Нет данных для выбранных рисунков · {names}')
        elif len(self._plan.figures) > 1 and png:
            self.status.setText(f'В отдельную папку будут сохранены {len(self._plan.figures)} рисунков PNG.')
        else:
            self.status.clear()

    def _update_dimensions(self):
        if self._preview_size is None:
            self.dimensions.clear()
            return
        width, height = self._preview_size
        text = f'{width * 2.54:.1f} × {height * 2.54:.1f} см'
        if self.file_format.currentData() == 'png':
            dpi = self.resolution.currentData()
            text += f' · {int(width * dpi)} × {int(height * dpi)} px'
        self.dimensions.setText(text)

    def _build_figure(self, chart):
        return build_report_figure(
            self.result, self.titles, self.locations, self._plan, chart, self.size_selector.currentData(),
            classification=self.classification, model_name=self.model_name, minimum_wells=self.minimum.value(),
            uses_saved_predictions=self.uses_saved_predictions,
        )

    def _draw_preview(self):
        chart = self.figure_selector.currentData()
        if chart is None:
            self._preview_size = None
            self._update_dimensions()
            self.image.setText('Выберите рисунки и объекты с данными')
            self.image.adjustSize()
            return
        figure = self._build_figure(chart)
        self._preview_size = figure.get_size_inches()
        self._update_dimensions()
        buffer = BytesIO()
        figure.savefig(buffer, format='png', dpi=min(100, 16000 / max(self._preview_size)), facecolor='white')
        pixmap = QtGui.QPixmap()
        pixmap.loadFromData(buffer.getvalue(), 'PNG')
        self.image.setPixmap(pixmap)
        self.image.resize(pixmap.size())

    def _save(self):
        file_format = self.file_format.currentData()
        if file_format == 'png' and len(self._plan.figures) > 1:
            chosen = QtWidgets.QFileDialog.getExistingDirectory(self, 'Папка для рисунков COV')
            if not chosen:
                return
            path = Path(chosen)
        else:
            chosen, _ = save_file_in_window(
                self, 'Сохранить рисунки COV', f'COV.{file_format}', f'{file_format.upper()} (*.{file_format})',
            )
            if not chosen:
                return
            path = Path(chosen)
            if path.suffix.lower() != f'.{file_format}':
                path = path.with_name(f'{path.name}.{file_format}')
                if path.exists() and not confirm_in_window(self, 'Сохранение COV', f'Заменить файл «{path.name}»?'):
                    return

        QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.WaitCursor)
        try:
            output = save_report(path, file_format, self._plan.figures, self._build_figure,
                                 dpi=self.resolution.currentData())
        except (ValueError, OSError, RuntimeError) as error:
            QtWidgets.QMessageBox.warning(self, 'Сохранение COV', str(error))
        else:
            self.status.setText(f'Сохранено в {output}')
        finally:
            QtWidgets.QApplication.restoreOverrideCursor()
