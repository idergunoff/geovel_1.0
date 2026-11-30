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
)


DPI = 300
SAVED_PREDICTIONS_NOTE = 'Признаки включают прогнозы сохранённых моделей, рассчитанные вне COV.'
GRAPH_TITLES = {
    'quality': 'Качество по объектам',
    'map': 'Карта скважин',
    'classes': 'Результаты по классам',
    'predictions': 'Факт и прогноз',
}


@dataclass(frozen=True)
class ReportSize:
    label: str
    width_cm: float
    height_cm: float
    quality_rows: int
    class_rows: int
    map_objects: int
    label_width: int


REPORT_SIZES = (
    ReportSize('На ширину текста · 16 × 13 см', 16, 13, 11, 8, 5, 24),
    ReportSize('Альбомная A4 · 27 × 17 см', 27, 17, 16, 12, 8, 34),
)


@dataclass(frozen=True)
class ReportPage:
    kind: str
    object_ids: tuple[int, ...]
    number: int
    total: int

    @property
    def caption(self):
        title = GRAPH_TITLES[self.kind]
        return f'{title} · {self.number}/{self.total}' if self.total > 1 else title


@dataclass(frozen=True)
class ReportPlan:
    selected: tuple[int, ...]
    pages: tuple[ReportPage, ...]
    below_minimum: int
    manually_removed: int
    unavailable: tuple[str, ...]


def plan_report(result, locations, kinds, selected_ids, minimum_wells, size):
    selected_ids = set(selected_ids)
    eligible = [row for row in result.objects if row.wells >= minimum_wells]
    selected = tuple(row.object_id for row in eligible if row.object_id in selected_ids)
    mapped = set(locations['object_id']) if locations is not None else set()
    predicted = {row.object_id for row in result.objects if row.checked} if result.regression_predictions else set()
    pages, unavailable = [], []
    for kind in kinds:
        ids = selected
        if kind == 'map':
            ids = tuple(object_id for object_id in selected if object_id in mapped)
            limit = size.map_objects
        elif kind == 'classes':
            ids = selected if result.classes else ()
            limit = size.class_rows
        elif kind == 'predictions':
            ids = tuple(object_id for object_id in selected if object_id in predicted)
            limit = max(1, len(ids))
        else:
            limit = size.quality_rows
        if not ids:
            unavailable.append(kind)
            continue
        total = (len(ids) + limit - 1) // limit
        pages.extend(ReportPage(kind, ids[start:start + limit], start // limit + 1, total)
                     for start in range(0, len(ids), limit))

    return ReportPlan(
        selected, tuple(pages), len(result.objects) - len(eligible),
        len(eligible) - len(selected), tuple(unavailable),
    )


def _report_caption(result, plan, page, minimum_wells, model_name, classification):
    lines = [f'На рисунке {len(page.object_ids)} из {len(result.objects)} объектов.']
    reasons = []
    if plan.below_minimum:
        reasons.append(f'меньше {minimum_wells} скв. — {plan.below_minimum}')
    if plan.manually_removed:
        reasons.append(f'снято вручную — {plan.manually_removed}')
    if reasons:
        lines.append('Скрыто при отборе · ' + ', '.join(reasons) + '.')
    if page.kind in ('map', 'predictions'):
        shown = len({object_id for item in plan.pages if item.kind == page.kind for object_id in item.object_ids})
        if shown < len(plan.selected):
            missing = 'координаты' if page.kind == 'map' else 'отложенные прогнозы'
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
    result, titles, locations, plan, page, size, *, classification, model_name, minimum_wells,
    uses_saved_predictions=False,
):
    rows_by_id = {row.object_id: row for row in result.objects}
    shown = [rows_by_id[object_id] for object_id in page.object_ids]
    display_result = replace(result, objects=shown)
    scores = [rows_by_id[object_id].score for object_id in plan.selected]
    high = max([score for score in scores if score is not None] + [result.score or 0])
    figure = Figure(figsize=(size.width_cm / 2.54, size.height_cm / 2.54), layout='constrained')
    caption = _report_caption(result, plan, page, minimum_wells, model_name, classification)
    if page.kind == 'quality':
        plot_object_quality(
            figure, display_result, titles, classification=classification,
            axis_max=high * 1.1 if high else 1, label_width=size.label_width,
        )
    elif page.kind == 'classes':
        plot_class_recalls(figure, display_result, titles, label_width=size.label_width)
    elif page.kind == 'map':
        map_labels = {object_id: str(number) for number, object_id in enumerate(page.object_ids, 1)}
        plot_well_map(
            figure, display_result, titles, locations,
            classification=classification, axis_max=high or 1, map_labels=map_labels,
        )
        names = ' · '.join(f'{number} — {_map_key_title(titles[object_id])}'
                           for object_id, number in map_labels.items())
        caption = f'{names}\n{caption}'
    else:
        predictions = result.regression_predictions
        mask = np.isin(predictions.object_ids, page.object_ids)
        plot_regression_predictions(
            figure, replace(predictions, object_ids=predictions.object_ids[mask],
                            actual=predictions.actual[mask], predicted=predictions.predicted[mask]),
            rasterized=False,
        )

    if uses_saved_predictions:
        caption += f'\n{SAVED_PREDICTIONS_NOTE}'
    figure.suptitle(page.caption, fontsize=13, fontweight='bold', x=0.02, ha='left')
    width = round(size.width_cm * 5.1)
    figure.supxlabel('\n'.join(fill(line, width) for line in caption.splitlines()), fontsize=8,
                     x=0.02, ha='left')
    return figure


def save_report(path, file_format, pages, build_figure):
    """Render into temporary files before publishing the complete report."""
    path = Path(path)
    if not pages:
        raise ValueError('Нет рисунков для сохранения.')
    if file_format == 'png' and len(pages) > 1:
        with TemporaryDirectory(dir=path) as temporary:
            bundle = Path(temporary) / 'COV'
            bundle.mkdir()
            for index, page in enumerate(pages, 1):
                figure = build_figure(page)
                figure.savefig(bundle / f'{index:02d}-{page.kind}.png', dpi=DPI, facecolor='white')
            for suffix in count(1):
                destination = path / ('COV' if suffix == 1 else f'COV-{suffix}')
                if not destination.exists():
                    bundle.rename(destination)
                    return destination

    with TemporaryDirectory(dir=path.parent) as temporary:
        rendered = Path(temporary) / path.name
        if file_format == 'pdf':
            with rc_context({'pdf.fonttype': 42}), PdfPages(rendered) as pdf:
                for page in pages:
                    pdf.savefig(build_figure(page), dpi=DPI, facecolor='white')
        else:
            figure = build_figure(pages[0])
            figure.savefig(rendered, dpi=DPI, facecolor='white')
        rendered.replace(path)
    return path
