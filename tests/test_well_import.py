import datetime
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from well_import import (
    WellGroups,
    WellLookupIndex,
    detect_group_column,
    group_key,
    is_confident_match,
    parse_number,
    rank_well_candidates,
    requires_confirmation,
    text_similarity,
)


class Well:
    def __init__(self, ident, name, x, y):
        self.id, self.name, self.x_coord, self.y_coord = ident, name, x, y


def test_parse_number_rejects_excel_dates_with_clear_error():
    with pytest.raises(ValueError, match="вместо числа указана дата"):
        parse_number(datetime.datetime(2025, 1, 2), field="Альтитуда")


def test_parse_number_accepts_decimal_comma_and_rejects_non_finite():
    assert parse_number(" 1 234,50 ") == 1234.5
    with pytest.raises(ValueError, match="конечное"):
        parse_number(float("nan"))


def test_candidate_ranking_combines_name_area_and_coordinate_tolerance():
    wells = [Well(1, "Скв. 124", 1000, 2000), Well(2, "Другая 9", 5000, 6000)]
    ranked = rank_well_candidates(
        wells, "скв. 124", 1003, 2004, "Северная площадь", {1: ["пл. Северная"]}
    )
    assert [item.well.id for item in ranked] == [1]
    assert ranked[0].distance == 5
    assert ranked[0].area_similarity > 0.7
    assert ranked[0].matched_area == "пл. Северная"
    assert is_confident_match(ranked[0], "Северная площадь")


def test_exact_nearby_well_is_confident_and_text_is_normalized():
    candidate = rank_well_candidates([Well(1, "Ёлка-12", 10, 20)], "елка-12", 10.2, 20.2)[0]
    assert text_similarity("Ёлка-12", "елка 12") == 1
    assert is_confident_match(candidate)


def test_numeric_excel_well_name_matches_database_integer_name():
    well = Well(1, "124", 10, 20)
    index = WellLookupIndex([well])

    candidates = rank_well_candidates(index.candidates("124.0", 10, 20), "124.0", 10, 20)

    assert [candidate.well.id for candidate in candidates] == [1]
    assert is_confident_match(candidates[0])


def test_uncertain_candidates_require_confirmation():
    near = rank_well_candidates([Well(1, "124", 0, 0)], "124", 30, 0)[0]
    far = rank_well_candidates([Well(1, "124", 0, 0)], "124", 70, 0)[0]
    wrong_area = rank_well_candidates(
        [Well(1, "124", 0, 0)], "124", 70, 0, "Южная", {1: ["Северная"]}
    )[0]
    assert is_confident_match(near)
    assert not requires_confirmation(near)
    assert requires_confirmation(far)
    assert requires_confirmation(wrong_area, "Южная")


def test_nearby_plausible_candidate_with_different_name_requires_confirmation():
    candidate = rank_well_candidates([Well(1, "124-A", 0, 0)], "124", 1, 1)[0]

    assert not is_confident_match(candidate)
    assert requires_confirmation(candidate)


def test_lookup_index_excludes_far_exact_number():
    nearby = Well(1, "124-Б", 10, 10)
    far_same_number = Well(2, "124", 5000, 5000)
    unrelated = Well(3, "Другая", 5000, 5000)
    index = WellLookupIndex([nearby, far_same_number, unrelated])
    assert {well.id for well in index.candidates("124", 0, 0)} == {1}


@pytest.mark.parametrize('radius, distance, expected', [
    (500, 50, 'auto'), (500, 50.01, 'ask'), (500, 500, 'ask'), (500, 500.01, 'new'),
    (500, 10000, 'new'), (25, 26, 'new'), (1000, 900, 'ask'),
])
def test_search_radius_is_a_hard_limit_before_review(radius, distance, expected):
    well = Well(1, '124', -distance, 0)
    index = WellLookupIndex([well], max_distance=radius)
    found = list(index.candidates('124.0', 0, 0))
    ranked = rank_well_candidates([well], '124.0', 0, 0, max_distance=radius)
    assert found == [c.well for c in ranked]
    assert ('new' if not ranked else 'ask' if requires_confirmation(ranked[0]) else 'auto') == expected


def test_radius_is_circular_and_new_rows_are_indexed():
    index = WellLookupIndex()
    index.add(Well(1, '124', 300, 400))
    index.add(Well(2, '124', 301, 400))
    index.add(Well(3, '124', None, 400))
    index.add(Well(4, '124', float('nan'), 400))
    assert [w.id for w in index.candidates('124', 0, 0)] == [1]


@pytest.mark.parametrize("source, stored", [
    ("1234567890", "1234567891"), ("124", "125"), ("124", "1240"), ("124", "0124"),
    ("12-3", "123"), ("12-3", "1-23"), ("12/3", "12/4"), ("124А", "124А-1"),
    ("Северная", "Северная"), ("Северная", "Северная-1"), ("124", "Без номера"),
])
def test_different_or_missing_digit_groups_never_match_even_at_same_location(source, stored):
    well = Well(1, stored, 5, 5)
    assert not list(WellLookupIndex([well]).candidates(source, 5, 5))
    assert not rank_well_candidates([well], source, 5, 5, "Северная", {1: ["Северная"]})


@pytest.mark.parametrize("source, stored", [
    ("124", "124-А"), ("124*", "124"), ("124", "№124"), ("124,0", "124Б"),
    ("Скв. 124", "скв 124"), ("Ёлка-12", "елка 12"), ("1", "Разведочная-1"),
    ("12/3", "12-3Б"), ("А124", "124Б"),
])
def test_letter_and_symbol_variants_need_confirmation_within_50m_only(source, stored):
    well = Well(1, stored, 0, 0)
    index = WellLookupIndex([well])
    assert list(index.candidates(source, 50, 0)) == [well]
    candidate, = rank_well_candidates([well], source, 50, 0)
    assert requires_confirmation(candidate)
    assert not list(index.candidates(source, 50.01, 0))
    assert not rank_well_candidates([well], source, 50.01, 0)


def test_wrong_digit_does_not_hide_an_eligible_variant():
    wells = [Well(1, "1234567891", 0, 0), Well(2, "Скв. 1234567890-А", 40, 0)]
    index = WellLookupIndex(wells)
    assert list(index.candidates("1234567890", 0, 0)) == [wells[1]]
    ranked = rank_well_candidates(wells, "1234567890", 0, 0)
    assert [candidate.well.id for candidate in ranked] == [2]


@pytest.mark.parametrize('column', [
    'Площадь', 'пл.', 'ЗАЛЕЖЬ', 'Название залежи', 'Месторождение', 'Поднятие', 'Структура',
    'Участок', 'Объект', 'Area', 'Field', 'Deposit',
])
def test_auto_group_uses_first_recognized_heading(column):
    assert detect_group_column(['X', 'Куст', column, 'Площадь']) == column
    assert detect_group_column(['Куст', 'Скважина']) is None


def test_group_matches_other_area_labels_unless_selected_label_is_present():
    groups = WellGroups('Залежь')
    groups.add(1, 'Площадь', 'пл. Северная')
    well = Well(1, '124', 0, 0)
    candidate = rank_well_candidates([well], '124', 10, 0, 'Северная', groups)[0]
    assert (candidate.matched_category, candidate.matched_area) == ('Площадь', 'пл. Северная')
    assert is_confident_match(candidate, 'Северная')
    groups.add(1, 'Залежь', 'Южная')
    candidate = rank_well_candidates([well], '124', 10, 0, 'Северная', groups)[0]
    assert candidate.matched_category == 'Залежь'
    assert requires_confirmation(candidate, 'Северная')


def test_group_keys_and_numbered_deposits_stay_distinct():
    assert group_key(' пл. СЕВЕРНАЯ ', 'Залежь') == group_key('Северная залежь', 'Залежь')
    assert group_key('Северная 1', 'Залежь') != group_key('Северная 2', 'Залежь')
    groups = WellGroups('Залежь')
    groups.add(1, 'Площадь', 'Северная 1')
    assert groups.best_match(1, 'Северная 2')[0] == 0


def test_custom_column_and_disabled_grouping():
    groups = WellGroups('Куст')
    groups.add(1, 'Площадь', 'А')
    assert groups.best_match(1, 'А') == (0, '', '')
    groups.add(1, 'куст', 'А')
    assert groups.best_match(1, 'А') == (1, 'куст', 'А')
    disabled = WellGroups(None)
    disabled.add(1, 'Площадь', 'А')
    assert disabled.best_match(1, '') == (0, '', '')
