import re

import numpy as np
import pandas as pd
import pytest
from matplotlib import colormaps
from PIL import Image

from cov_report_export import REPORT_SIZES, build_report_figure, plan_report, save_report
from cross_object_validation import CrossObjectResult, ObjectResult


def make_result():
    rows = [
        ObjectResult(1, 'Одна скважина', 1, True, 100),
        *[ObjectResult(number, f'Объект {number}', 3, True, number / 4) for number in range(2, 16)],
    ]
    return CrossObjectResult(rows, 25.0, 43, 43, 0, 0, ())


def test_report_filters_grow_one_figure_and_keep_the_full_cov_reference():
    result = make_result()
    titles = {row.object_id: row.title for row in result.objects}
    size = REPORT_SIZES[0]
    plan = plan_report(result, None, ['quality', 'map'], range(1, 15), 3)

    assert plan.selected == tuple(range(2, 15))
    assert plan.below_minimum == plan.manually_removed == 1
    assert plan.unavailable == ('map',)
    assert len(plan.figures) == 1
    assert plan.figures[0].object_ids == plan.selected

    def figure_for(report):
        return build_report_figure(result, titles, None, report, report.figures[0], size,
                                   classification=False, model_name='LR', minimum_wells=3)

    figure = figure_for(plan)
    short = figure_for(plan_report(result, None, ['quality'], [2, 3, 4], 3))
    assert figure.get_figwidth() == short.get_figwidth()
    assert figure.get_figheight() > short.get_figheight()
    assert len(figure.axes[0].get_yticklabels()) == 13
    assert figure.axes[0].get_xlim() == pytest.approx((0, 27.5))
    assert 25 in figure.axes[0].lines[-1].get_xdata()
    caption = ' '.join(figure._supxlabel.get_text().split())
    assert 'меньше 3 скв. — 1' in caption
    assert 'снято вручную — 1' in caption
    assert 'MAE 25' in caption and '43 из 43 скважин' in caption


def test_report_map_groups_all_objects_and_draws_filled_contours_without_well_markers():
    result = make_result()
    titles = {row.object_id: row.title for row in result.objects}
    records = []
    for object_id in range(2, 16):
        offsets = [(0, 0)] if object_id == 2 else [(0, 0), (2, 0), (4, 0 if object_id == 3 else 2)]
        records.extend((object_id, object_id * 10 + i, object_id * 10. + dx, dy)
                       for i, (dx, dy) in enumerate(offsets))
    locations = pd.DataFrame(records, columns=['object_id', 'well_id', 'x', 'y'])
    plan = plan_report(result, locations, ['map'], range(1, 16), 0)
    assert len(plan.figures) == 1
    chart = plan.figures[0]
    assert chart.object_ids == tuple(range(2, 16))
    figure = build_report_figure(result, titles, locations, plan, chart, REPORT_SIZES[0],
                                 classification=False, model_name='LR', minimum_wells=0)
    axis = figure.axes[0]
    assert not axis.collections
    assert len(axis.texts) == 14
    assert len(axis.lines) == 1
    assert len(axis.patches) == 12
    np.testing.assert_allclose(axis.patches[0].get_facecolor(), colormaps['viridis_r'](1 / 100))


def test_export_writes_vector_pdf_and_numbered_pngs(tmp_path):
    result = make_result()
    titles = {row.object_id: row.title for row in result.objects}
    locations = pd.DataFrame([(2, 30, 10., 20.)], columns=['object_id', 'well_id', 'x', 'y'])
    size = REPORT_SIZES[0]
    plan = plan_report(result, locations, ['quality', 'map'], [2, 3], 0)

    def figure(page):
        return build_report_figure(result, titles, locations, plan, page, size,
                                   classification=False, model_name='LR', minimum_wells=0)

    pdf = save_report(tmp_path / 'report.pdf', 'pdf', plan.figures, figure)
    assert len(re.findall(rb'/Type /Page\b', pdf.read_bytes())) == 2

    (tmp_path / 'COV').mkdir()
    dpi = 450
    bundle = save_report(tmp_path, 'png', plan.figures, figure, dpi=dpi)
    assert bundle.name == 'COV-2'
    assert sorted(file.name for file in bundle.iterdir()) == ['01-quality.png', '02-map.png']
    with Image.open(bundle / '01-quality.png') as image:
        assert image.size == tuple(int(length * dpi) for length in figure(plan.figures[0]).get_size_inches())
        # PNG stores integer pixels per metre, giving up to 0.0127 dpi rounding.
        assert image.info['dpi'] == pytest.approx((dpi, dpi), abs=0.013)
        assert image.getpixel((0, 0))[:3] == (255, 255, 255)
