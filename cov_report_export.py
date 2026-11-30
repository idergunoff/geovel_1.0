"""Build and save report figures from an already computed COV result."""

from dataclasses import dataclass, replace
from itertools import count
from pathlib import Path
from tempfile import TemporaryDirectory
from textwrap import fill

import numpy as np
from matplotlib import rc_context
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure

from qt.cross_object_charts import (
    format_score, plot_class_recalls, plot_object_quality, plot_regression_predictions, plot_well_map,
    well_map_margin,
)


DPI = 300
SAVED_PREDICTIONS_NOTE = 'Признаки включают прогнозы сохранённых моделей, рассчитанные вне COV.'
GRAPH_TITLES = {
    'quality': 'Качество по объектам',
    'map': 'Карта объектов',
    'classes': 'Результаты по классам',
    'predictions': 'Факт и прогноз',
}


@dataclass(frozen=True)
class ReportSize:
    label: str
    width_cm: float
    label_width: int


REPORT_SIZES = (
    ReportSize('На ширину текста · 16 см', 16, 24),
    ReportSize('Широкий формат · 27 см', 27, 34),
)


@dataclass(frozen=True)
class ReportFigure:
    kind: str
    object_ids: tuple[int, ...]

    @property
    def caption(self):
        return GRAPH_TITLES[self.kind]


@dataclass(frozen=True)
class ReportPlan:
    selected: tuple[int, ...]
    figures: tuple[ReportFigure, ...]
    below_minimum: int
    manually_removed: int
    unavailable: tuple[str, ...]


def plan_report(result, locations, kinds, selected_ids, minimum_wells):
    selected_ids = set(selected_ids)
    eligible = [row for row in result.objects if row.wells >= minimum_wells]
    selected = tuple(row.object_id for row in eligible if row.object_id in selected_ids)
    mapped = set(locations['object_id']) if locations is not None else set()
    predicted = {row.object_id for row in result.objects if row.checked} if result.regression_predictions else set()
    figures, unavailable = [], []
    for kind in kinds:
        ids = selected
        if kind == 'map':
            ids = tuple(object_id for object_id in selected if object_id in mapped)
        elif kind == 'classes':
            ids = selected if result.classes else ()
        elif kind == 'predictions':
            ids = tuple(object_id for object_id in selected if object_id in predicted)
        if ids:
            figures.append(ReportFigure(kind, ids))
        else:
            unavailable.append(kind)

    return ReportPlan(
        selected, tuple(figures), len(result.objects) - len(eligible),
        len(eligible) - len(selected), tuple(unavailable),
    )


def _report_caption(result, plan, chart, minimum_wells, model_name, classification):
    shown = len(chart.object_ids)
    lines = [f'На рисунке {shown} из {len(result.objects)} объектов.']
    reasons = []
    if plan.below_minimum:
        reasons.append(f'меньше {minimum_wells} скв. — {plan.below_minimum}')
    if plan.manually_removed:
        reasons.append(f'снято вручную — {plan.manually_removed}')
    if reasons:
        lines.append('Скрыто при отборе · ' + ', '.join(reasons) + '.')
    if chart.kind in ('map', 'predictions'):
        if shown < len(plan.selected):
            missing = 'координаты' if chart.kind == 'map' else 'отложенные прогнозы'
            lines.append(f'Из выбранных объектов {missing} доступны для {shown} из {len(plan.selected)}.')
    metric = 'сбалансированная точность' if classification else 'MAE'
    checked = sum(row.checked for row in result.objects)
    lines.append(f'Итог COV ({model_name}) · {metric} {format_score(result.score, classification)}.')
    lines.append(f'Проверено {checked} из {len(result.objects)} объектов, '
                 f'{result.wells_checked} из {result.wells_total} скважин.')
    return '\n'.join(lines)


def _map_key_title(title):
    title = ' '.join(title.split())
    return f'{title[:43].rstrip()}…{title[-23:]}' if len(title) > 67 else title


def build_report_figure(
    result, titles, locations, plan, chart, size, *, classification, model_name, minimum_wells,
    uses_saved_predictions=False,
):
    rows_by_id = {row.object_id: row for row in result.objects}
    shown = [rows_by_id[object_id] for object_id in chart.object_ids]
    display_result = replace(result, objects=shown)
    scores = [rows_by_id[object_id].score for object_id in plan.selected]
    high = max([score for score in scores if score is not None] + [result.score or 0])
    caption = _report_caption(result, plan, chart, minimum_wells, model_name, classification)
    if chart.kind == 'map':
        locations = locations[locations['object_id'].isin(chart.object_ids)]
        map_labels = {object_id: str(number) for number, object_id in enumerate(chart.object_ids, 1)}
        names = ' · '.join(f'{number} — {_map_key_title(titles[object_id])}'
                           for object_id, number in map_labels.items())
        caption = f'{names}\n{caption}'
    if uses_saved_predictions:
        caption += f'\n{SAVED_PREDICTIONS_NOTE}'
    width = round(size.width_cm * 5.1)
    caption = '\n'.join(fill(line, width) for line in caption.splitlines())
    caption_height = 0.38 * len(caption.splitlines())

    if chart.kind == 'quality':
        height = max(9, 2.7 + 0.76 * len(shown) + caption_height)
    elif chart.kind == 'classes':
        height = max(10, 3.4 + 0.90 * len(shown) + caption_height)
    elif chart.kind == 'map':
        dx, dy = np.ptp(locations[['x', 'y']].to_numpy(), axis=0)
        margin = 2 * well_map_margin(dx, dy)
        map_aspect = (dy + margin) / (dx + margin)
        height = 2.7 + (size.width_cm - 4.5) * np.clip(map_aspect, 0.48, 2.4) + caption_height
    else:
        height = size.width_cm * 0.74 + caption_height
    figure = Figure(figsize=(size.width_cm / 2.54, height / 2.54), layout='constrained')

    if chart.kind == 'quality':
        plot_object_quality(
            figure, display_result, titles, classification=classification,
            axis_max=high * 1.1 if high else 1, label_width=size.label_width,
        )
    elif chart.kind == 'classes':
        plot_class_recalls(figure, display_result, titles, label_width=size.label_width)
    elif chart.kind == 'map':
        plot_well_map(
            figure, display_result, titles, locations,
            classification=classification, axis_max=high or 1, map_labels=map_labels,
        )
    else:
        predictions = result.regression_predictions
        mask = np.isin(predictions.object_ids, chart.object_ids)
        plot_regression_predictions(
            figure, replace(predictions, object_ids=predictions.object_ids[mask],
                            actual=predictions.actual[mask], predicted=predictions.predicted[mask]),
            rasterized=False,
        )

    figure.suptitle(chart.caption, fontsize=13, fontweight='bold', x=0.02, ha='left')
    figure.supxlabel(caption, fontsize=8, x=0.02, ha='left')
    return figure


def save_report(path, file_format, figures, build_figure, *, dpi=DPI):
    """Render into temporary files before publishing the complete report."""
    path = Path(path)
    if not figures:
        raise ValueError('Нет рисунков для сохранения.')
    if file_format == 'png' and len(figures) > 1:
        with TemporaryDirectory(dir=path) as temporary:
            bundle = Path(temporary) / 'COV'
            bundle.mkdir()
            for index, chart in enumerate(figures, 1):
                figure = build_figure(chart)
                figure.savefig(bundle / f'{index:02d}-{chart.kind}.png', dpi=dpi, facecolor='white')
            for suffix in count(1):
                destination = path / ('COV' if suffix == 1 else f'COV-{suffix}')
                if not destination.exists():
                    bundle.rename(destination)
                    return destination

    with TemporaryDirectory(dir=path.parent) as temporary:
        rendered = Path(temporary) / path.name
        if file_format == 'pdf':
            with rc_context({'pdf.fonttype': 42}), PdfPages(rendered) as pdf:
                for chart in figures:
                    pdf.savefig(build_figure(chart), dpi=DPI, facecolor='white')
        else:
            figure = build_figure(figures[0])
            figure.savefig(rendered, dpi=dpi, facecolor='white')
        rendered.replace(path)
    return path
