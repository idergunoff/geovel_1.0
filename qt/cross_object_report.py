from collections import Counter
from datetime import timedelta
from html import escape

from PyQt5 import QtCore, QtWidgets


def _format_score(score, classification):
    if score is None:
        return 'н/д'
    return f'{score:.1%}' if classification else f'{score:.4g}'


def cross_object_info_progress(set_info, info_widget, *, classification):
    """Return a callback that displays each COV result as soon as it is ready."""
    checked_count = 0
    checked_time = 0.0
    metric = 'Сбалансированная точность' if classification else 'MAE'

    def report(number, total, row, elapsed):
        nonlocal checked_count, checked_time
        details = [f'COV {number}/{total} «{row.title}»', f'{row.wells} скв.']
        if row.score is not None:
            details.append(f'{metric} {_format_score(row.score, classification)}')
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


class CrossObjectReport(QtWidgets.QDialog):
    def __init__(self, result, model_name, *, classification, uses_saved_predictions=False, parent=None):
        super().__init__(parent)
        self.setWindowTitle(f'Проверка по объектам · {model_name}')
        self.resize(820, 430)
        layout = QtWidgets.QVBoxLayout(self)

        metric = 'Сбалансированная точность' if classification else 'Средняя абсолютная ошибка (MAE)'
        headline = QtWidgets.QLabel(f'{metric}  ·  {_format_score(result.score, classification)}')
        font = headline.font()
        font.setPointSize(font.pointSize() + 6)
        font.setBold(True)
        headline.setFont(font)
        layout.addWidget(headline)

        checked = sum(row.checked for row in result.objects)
        layout.addWidget(QtWidgets.QLabel(
            f'Проверено {checked} из {len(result.objects)} объектов · '
            f'{result.wells_checked} из {result.wells_total} скважин'
        ))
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
        titles = Counter(row.title for row in result.objects)
        for index, row in enumerate(result.objects):
            title = f'{row.title} (ID {row.object_id})' if titles[row.title] > 1 else row.title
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
                title, str(row.wells), _format_score(row.score, classification), '\n'.join(notes),
            )):
                item = QtWidgets.QTableWidgetItem(value)
                item.setToolTip(value)
                table.setItem(index, column, item)
        layout.addWidget(table)
        table.resizeRowsToContents()

        excluded = []
        if result.rows_without_object:
            excluded.append(f'Измерений без найденного объекта — {result.rows_without_object}')
        if result.rows_without_well:
            excluded.append(f'Измерений вне оценки по скважинам — {result.rows_without_well}')
        if uses_saved_predictions:
            excluded.append('Признаки включают прогнозы сохранённых моделей, рассчитанные вне COV.')
        if excluded:
            label = QtWidgets.QLabel('\n'.join(excluded))
            label.setWordWrap(True)
            layout.addWidget(label)

        buttons = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Close)
        buttons.button(QtWidgets.QDialogButtonBox.Close).setText('Закрыть')
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
