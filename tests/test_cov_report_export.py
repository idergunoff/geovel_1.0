import re

import pandas as pd
import pytest
from PIL import Image

from cov_report_export import DPI, REPORT_SIZES, build_report_figure, plan_report, save_report
from cross_object_validation import CrossObjectResult, ObjectResult


def make_result():
    rows = [
        ObjectResult(1, 'Одна скважина', 1, True, 100),
        *[ObjectResult(number, f'Объект {number}', 3, True, number / 4) for number in range(2, 16)],
    ]
    return CrossObjectResult(rows, 25.0, 43, 43, 0, 0, ())


def test_report_filters_and_pages_keep_the_full_cov_reference():
    result = make_result()
    titles = {row.object_id: row.title for row in result.objects}
    size = REPORT_SIZES[0]
    plan = plan_report(result, None, ['quality', 'map'], range(1, 15), 3, size)

    assert plan.selected == tuple(range(2, 15))
    assert plan.below_minimum == plan.manually_removed == 1
    assert plan.unavailable == ('map',)
    assert [len(page.object_ids) for page in plan.pages] == [11, 2]

    figures = [
        build_report_figure(result, titles, None, plan, page, size,
                            classification=False, model_name='LR', minimum_wells=3)
        for page in plan.pages
    ]
    for figure in figures:
        assert figure.axes[0].get_xlim() == pytest.approx((0, 27.5))
        assert 25 in figure.axes[0].lines[-1].get_xdata()
        caption = ' '.join(figure._supxlabel.get_text().split())
        assert 'меньше 3 скв. — 1' in caption
        assert 'снято вручную — 1' in caption
        assert 'MAE 25' in caption and '43 из 43 скважин' in caption


def test_export_writes_vector_pdf_and_numbered_pngs(tmp_path):
    result = make_result()
    titles = {row.object_id: row.title for row in result.objects}
    locations = pd.DataFrame([(2, 30, 10., 20.)], columns=['object_id', 'well_id', 'x', 'y'])
    size = REPORT_SIZES[0]
    plan = plan_report(result, locations, ['quality', 'map'], [2, 3], 0, size)

    def figure(page):
        return build_report_figure(result, titles, locations, plan, page, size,
                                   classification=False, model_name='LR', minimum_wells=0)

    pdf = save_report(tmp_path / 'report.pdf', 'pdf', plan.pages, figure)
    assert len(re.findall(rb'/Type /Page\b', pdf.read_bytes())) == 2

    (tmp_path / 'COV').mkdir()
    bundle = save_report(tmp_path, 'png', plan.pages, figure)
    assert bundle.name == 'COV-2'
    assert sorted(file.name for file in bundle.iterdir()) == ['01-quality.png', '02-map.png']
    with Image.open(bundle / '01-quality.png') as image:
        assert image.size == (int(size.width_cm / 2.54 * DPI), int(size.height_cm / 2.54 * DPI))
        assert image.info['dpi'] == pytest.approx((DPI, DPI), abs=0.01)
        assert image.getpixel((0, 0))[:3] == (255, 255, 255)
