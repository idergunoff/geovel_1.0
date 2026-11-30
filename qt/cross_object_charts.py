from textwrap import wrap

import numpy as np
from matplotlib import colormaps
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter
from scipy.spatial import ConvexHull, QhullError


TEXT = '#172b42'
MUTED = '#53677d'
TEAL = '#087f83'
BLUE = '#374e95'
ORANGE = '#9c570c'
GRAY = '#8a98a8'
GRID = '#dce5ef'
BAND = '#f1f6fa'
MAX_SCATTER_POINTS = 20_000


def format_score(score, classification):
    if score is None:
        return 'н/д'
    return f'{score:.1%}' if classification else f'{score:.4g}'


def _metric(classification):
    return 'Сбалансированная точность' if classification else 'MAE'


def _status(row):
    if not row.checked:
        return 'Нет оценки'
    return 'Один класс' if sum(item.wells > 0 for item in row.classes) == 1 else 'Часть классов'


def _axes(figure):
    figure.clear()
    figure.set_facecolor('#ffffff')
    axis = figure.subplots()
    axis.tick_params(axis='both', colors=MUTED, length=0)
    axis.xaxis.label.set_color(TEXT)
    axis.yaxis.label.set_color(TEXT)
    for spine in axis.spines.values():
        spine.set_visible(False)
    axis.set_axisbelow(True)
    return axis


def _compact_label(label, width, suffix=''):
    label = ' '.join(label.split())
    available = width - len(suffix)
    if len(label) > available:
        label = label[:available - 1].rstrip() + '…'
    return label + suffix


def _object_label(row, titles, width):
    suffix = '' if titles[row.object_id] == row.title else f' (ID {row.object_id})'
    return _compact_label(row.title, width, suffix)


def _report_label(title, width):
    lines = wrap(title, width)
    if len(lines) > 2:
        lines = [f'{lines[0]}…', f'…{lines[-1]}']
    return '\n'.join(lines)


def _empty(axis, message):
    axis.set_axis_off()
    axis.text(0.5, 0.5, message, ha='center', va='center', color=MUTED,
              fontsize=12, transform=axis.transAxes)


def plot_object_quality(figure, result, titles, *, classification, axis_max=None, label_width=None):
    axis = _axes(figure)
    if not result.objects:
        _empty(axis, 'Нет объектов для сравнения')
        return
    labels = [
        _object_label(row, titles, 34) if label_width is None else _report_label(titles[row.object_id], label_width)
        for row in result.objects
    ]
    axis.set_yticks(range(len(labels)), [
        f'{name}  ·  {row.wells} скв.' for name, row in zip(labels, result.objects)
    ])
    axis.set_ylim(len(labels) - 0.48, -0.52)
    axis.grid(axis='x', color=GRID, linewidth=0.8)
    axis.set_xlabel(f'{_metric(classification)}  ·  {"выше лучше" if classification else "ниже лучше"}')
    for index, row in enumerate(result.objects):
        if index % 2 == 0:
            axis.axhspan(index - 0.5, index + 0.5, color=BAND, zorder=0)
        if row.score is None:
            value, color = _status(row), ORANGE if row.checked else MUTED
        else:
            axis.barh(index, row.score, height=0.53, color=TEAL, zorder=2)
            if row.score == 0:
                axis.plot(0, index, 'o', color=TEAL, markersize=5, clip_on=False, zorder=3)
            value, color = format_score(row.score, classification), TEXT
        axis.text(1.025, index, value, transform=axis.get_yaxis_transform(), va='center',
                  color=color, fontsize=9, clip_on=False)
    if result.score is not None:
        label = f'Итог COV  {format_score(result.score, classification)}'
        axis.axvline(result.score, color=BLUE, linewidth=1.6, linestyle='--', label=label, zorder=4)
        axis.legend(loc='lower left', bbox_to_anchor=(0, 1.01), frameon=False, labelcolor=TEXT, borderaxespad=0)
    if classification:
        axis.set_xlim(0, 1)
        axis.xaxis.set_major_formatter(PercentFormatter(1))
    elif axis_max is not None:
        axis.set_xlim(0, axis_max)
    else:
        high = max([row.score for row in result.objects if row.score is not None] + [result.score or 0])
        axis.set_xlim(0, high * 1.1 if high else 1)


def plot_class_recalls(figure, result, titles, *, label_width=None):
    axis = _axes(figure)
    if not result.objects or not result.classes:
        _empty(axis, 'Нет данных по классам')
        return
    values = np.full((len(result.objects), len(result.classes)), np.nan)
    cmap = colormaps['YlGnBu'].with_extremes(bad=BAND)
    for row_index, row in enumerate(result.objects):
        for column, item in enumerate(row.classes):
            if item.recall is not None:
                values[row_index, column] = item.recall
            text = '—' if item.wells == 0 else f'{format_score(item.recall, True)}\n{item.wells} скв.'
            axis.text(column, row_index, text, ha='center', va='center', fontsize=9,
                      color='white' if item.recall is not None and item.recall >= 0.63 else TEXT)
    if label_width is None:
        image = axis.imshow(values, cmap=cmap, vmin=0, vmax=1, aspect='auto', interpolation='nearest', zorder=0)
    else:
        image = axis.pcolormesh(
            np.arange(len(result.classes) + 1) - 0.5, np.arange(len(result.objects) + 1) - 0.5,
            values, cmap=cmap, vmin=0, vmax=1, zorder=0,
        )
        axis.invert_yaxis()
    axis.set_yticks(range(len(result.objects)), [
        _object_label(row, titles, 34) if label_width is None else
        _report_label(titles[row.object_id], label_width)
        for row in result.objects
    ])
    axis.set_xticks(range(len(result.classes)), [
        _compact_label(item.label, 23) for item in result.classes
    ])
    axis.xaxis.tick_top()
    axis.tick_params(axis='x', labelrotation=25, pad=7)
    axis.set_xticks(np.arange(len(result.classes) + 1) - 0.5, minor=True)
    axis.set_yticks(np.arange(len(result.objects) + 1) - 0.5, minor=True)
    axis.grid(which='minor', color='#ffffff', linewidth=1.8)
    axis.tick_params(which='minor', length=0)
    legend = figure.colorbar(image, ax=axis, format=PercentFormatter(1), pad=0.025)
    legend.set_label('Доля верных прогнозов')
    legend.outline.set_visible(False)


def well_map_margin(dx, dy):
    return max(1, 0.1 * max(dx, dy))


def _label_contours(axis, labels):
    occupied = []
    figure = axis.figure
    scale = figure.dpi / 72
    axis.apply_aspect()
    transform = axis.transData
    offsets = [(0, 0)]
    for distance in (14, 27, 40):
        offsets.extend((x * distance, y * distance) for x, y in (
            (1, 0), (0, 1), (-1, 0), (0, -1), (1, 1), (-1, 1), (-1, -1), (1, -1),
        ))
    for center, label, color in labels:
        position = transform.transform(center) / scale
        half_width = 3.6 * len(label) + 3
        for offset in offsets:
            x, y = position + offset
            if all(abs(x - cx) > half_width + width or abs(y - cy) > 16 for cx, cy, width in occupied):
                break
        occupied.append((x, y, half_width))
        axis.annotate(
            label, center, xytext=offset, textcoords='offset points', ha='center', va='center',
            color=TEXT, fontsize=9, weight='bold', zorder=5,
            bbox=dict(facecolor='white', edgecolor=color, boxstyle='round,pad=0.18'),
            arrowprops=dict(arrowstyle='-', color=TEXT, linewidth=0.7) if offset != (0, 0) else None,
        )


def plot_well_map(figure, result, titles, locations, *, classification, axis_max=None, map_labels=None):
    axis = _axes(figure)
    if locations is None or locations.empty:
        _empty(axis, 'Нет координат скважин для карты')
        return {}
    rows = {row.object_id: row for row in result.objects}
    cmap = colormaps['viridis' if classification else 'viridis_r']
    locations = locations[locations['object_id'].isin(rows)]
    if locations.empty:
        _empty(axis, 'Нет координат скважин для карты')
        return {}
    groups = list(locations.groupby('object_id', sort=False))
    scores = [rows[object_id].score for object_id, _ in groups if rows[object_id].score is not None]
    norm = Normalize(0, 1 if classification else (axis_max or max(scores, default=0) or 1))
    annotations = {}
    statuses = {}
    contour_labels = []
    for object_id, group in groups:
        points = group[['x', 'y']].drop_duplicates().to_numpy()
        row = rows[object_id]
        if row.score is None:
            status, color = _status(row), ORANGE if row.checked else GRAY
            statuses[status] = color
            face = 'none'
            detail = status
        else:
            color = face = cmap(norm(row.score))
            detail = f'{_metric(classification)} {format_score(row.score, classification)}'
        outline = None
        if len(points) >= 3:
            try:
                outline = points[ConvexHull(points).vertices]
            except QhullError:
                pass
        if map_labels is not None:
            if outline is not None:
                axis.fill(outline[:, 0], outline[:, 1], facecolor=face, edgecolor=TEXT if row.score is not None else color,
                          linewidth=0.9, linestyle='-' if row.score is not None else '--')
            elif len(points) >= 2:
                # Collinear wells describe the extent of the object along a line.
                direction = np.ptp(points, axis=0).argmax()
                ends = points[[points[:, direction].argmin(), points[:, direction].argmax()]]
                axis.plot(ends[:, 0], ends[:, 1], color=color, linewidth=2.2,
                          linestyle='-' if row.score is not None else '--')
            contour_labels.append((points.mean(axis=0), map_labels[object_id], color))
        else:
            if outline is not None:
                axis.fill(outline[:, 0], outline[:, 1], facecolor=color, alpha=0.12,
                          edgecolor=color, linewidth=1)
            artist = axis.scatter(points[:, 0], points[:, 1], s=30, facecolors=face,
                                  edgecolors=color, linewidths=1.2, picker=6)
            title = titles[object_id]
            annotations[artist] = f'{title}\n{detail}\nКоординаты у {len(group)} из {row.wells} скв.'
            if len(groups) <= 10:
                center = points.mean(axis=0)
                axis.annotate(_object_label(row, titles, 22), center,
                              xytext=(4, 6), textcoords='offset points', color=TEXT, fontsize=8)
    if scores:
        legend = figure.colorbar(ScalarMappable(norm=norm, cmap=cmap), ax=axis,
                                 format=PercentFormatter(1) if classification else None)
        legend.set_label(_metric(classification))
        legend.outline.set_visible(False)
    if statuses:
        handles = [Line2D([], [], color=color, marker='s' if map_labels is not None else 'o', markerfacecolor='none',
                          linestyle='none', label=status) for status, color in statuses.items()]
        axis.legend(handles=handles, loc='lower left', frameon=True, framealpha=0.96, labelcolor=TEXT)
    axis.set(xlabel='X, м', ylabel='Y, м')
    axis.ticklabel_format(style='plain', useOffset=False)
    axis.grid(color=GRID, linewidth=0.8)
    axis.set_aspect('equal', adjustable='box')
    points = locations[['x', 'y']].to_numpy()
    lower, upper = points.min(axis=0), points.max(axis=0)
    margin = well_map_margin(*(upper - lower))
    axis.set(xlim=(lower[0] - margin, upper[0] + margin), ylim=(lower[1] - margin, upper[1] + margin))
    if contour_labels:
        _label_contours(axis, contour_labels)
    return annotations


def plot_regression_predictions(figure, predictions, object_id=None, *, rasterized=True):
    axis = _axes(figure)
    if predictions is None:
        _empty(axis, 'Нет отложенных прогнозов для сравнения')
        return
    actual, predicted = predictions.actual, predictions.predicted
    if object_id is not None:
        mask = predictions.object_ids == object_id
        actual, predicted = actual[mask], predicted[mask]
    if not actual.size:
        _empty(axis, 'Нет отложенных прогнозов для сравнения')
        return
    low = min(actual.min(), predicted.min())
    high = max(actual.max(), predicted.max())
    padding = (high - low) * 0.06 or max(abs(low) * 0.06, 0.5)
    lower, upper = low - padding, high + padding
    points = actual.size
    if points > MAX_SCATTER_POINTS:
        subset = np.linspace(0, points - 1, MAX_SCATTER_POINTS, dtype=int)
        actual, predicted = actual[subset], predicted[subset]
    axis.plot([lower, upper], [lower, upper], linestyle='--', color=BLUE, linewidth=1.4,
              label='Точное совпадение')
    axis.scatter(actual, predicted, s=19, alpha=0.46, color=TEAL, edgecolors='none', rasterized=rasterized)
    axis.set(xlabel='Факт', ylabel='Прогноз', xlim=(lower, upper), ylim=(lower, upper))
    axis.grid(color=GRID, linewidth=0.8)
    axis.set_aspect('equal', adjustable='box')
    axis.legend(loc='upper left', frameon=False, labelcolor=TEXT)
    if points > MAX_SCATTER_POINTS:
        axis.text(0.99, 0.02, f'Показано {MAX_SCATTER_POINTS} из {points} измерений',
                  transform=axis.transAxes, ha='right', va='bottom', color=MUTED)
