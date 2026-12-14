"""Pure helpers for validating and matching wells imported from spreadsheets."""

from dataclasses import dataclass
from datetime import date, datetime
from difflib import SequenceMatcher
import math
import re
from collections import defaultdict

from core_description.areas import AREA_KIND_RE
from core_description.identity import is_area_label

DEFAULT_SEARCH_RADIUS = 500.0
AUTO_MATCH_DISTANCE = 50.0


def parse_number(value, *, field="значение"):
    """Return a finite float or raise a user-facing ValueError.

    Excel dates must not silently turn into numbers: this was the source of a
    ``round(datetime)`` crash in the old importer.
    """
    if isinstance(value, (date, datetime)):
        raise ValueError(f'{field}: вместо числа указана дата «{value}»')
    if value is None:
        raise ValueError(f'{field}: пустое значение')
    if isinstance(value, str):
        value = value.strip().replace("\u00a0", "").replace(" ", "").replace(",", ".")
        if not value:
            raise ValueError(f'{field}: пустое значение')
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(f'{field}: «{value}» не является числом') from error
    if not math.isfinite(result):
        raise ValueError(f'{field}: требуется конечное число')
    return result


def normalize_text(value):
    text = "" if value is None else str(value).casefold().replace("ё", "е")
    tokens = re.findall(r"[a-zа-я0-9]+", text)
    # Common area prefixes carry no identifying information and often differ
    # between sources ("пл. Северная" / "Северная площадь").
    tokens = [token for token in tokens if token not in {"пл", "площадь", "area"}]
    return " ".join(tokens)


def normalize_well_name(value):
    """Normalize a well identifier, including Excel's integer-as-float form."""
    text = "" if value is None else str(value).strip()
    # An identifier stored as a numeric Excel cell is read by pandas as, for
    # example, ``124.0``.  It is the same well as the database value ``124``.
    numeric_identifier = re.fullmatch(r"([+-]?\d+)[.,]0+", text)
    if numeric_identifier:
        text = numeric_identifier.group(1)
    return normalize_text(text)


def text_similarity(left, right):
    left, right = normalize_text(left), normalize_text(right)
    if not left or not right:
        return 0.0
    return SequenceMatcher(None, left, right).ratio()


def detect_group_column(columns):
    return next((column for column in columns if is_area_label(column)), None)


def group_key(value, column):
    """Use a strict key for repeating decisions, never a fuzzy similarity."""
    text = str(value).strip().casefold().replace("ё", "е")
    if column and is_area_label(column):
        text = AREA_KIND_RE.sub(" ", text)
    return " ".join(text.split())


class WellGroups:
    """Prefer the selected category in the DB, falling back to other area labels."""

    def __init__(self, column):
        self.column = column
        self._selected = defaultdict(list)
        self._fallback = defaultdict(list)

    def add(self, well_id, label, value):
        if not self.column or not label or not value:
            return
        if label.strip().casefold() == self.column.strip().casefold():
            self._selected[well_id].append((label, value))
        elif is_area_label(self.column) and is_area_label(label):
            self._fallback[well_id].append((label, value))

    def best_match(self, well_id, area):
        entries = self._selected.get(well_id) or self._fallback.get(well_id, ())
        key = group_key(area, self.column)

        def similarity(value):
            other = group_key(value, self.column)
            if not key or not other:
                return 0.0
            if key == other:
                return 1.0
            if not is_area_label(self.column) or re.findall(r"\d+", key) != re.findall(r"\d+", other):
                return 0.0
            return text_similarity(key, other)

        return max(((similarity(value), label, value) for label, value in entries),
                   default=(0.0, "", ""), key=lambda item: item[0])


@dataclass(frozen=True)
class WellCandidate:
    well: object
    distance: float
    name_similarity: float
    area_similarity: float
    matched_area: str
    score: float
    matched_category: str = ""


class WellLookupIndex:
    """Small in-memory index that avoids comparing every imported row to every well."""

    def __init__(self, wells=(), *, max_distance=DEFAULT_SEARCH_RADIUS):
        if not math.isfinite(max_distance) or max_distance <= 0:
            raise ValueError("Радиус поиска должен быть положительным числом")
        self.max_distance = max_distance
        self.cell_size = min(max_distance, AUTO_MATCH_DISTANCE)
        self._by_cell = defaultdict(list)
        self._by_name = defaultdict(list)
        for well in wells:
            self.add(well)

    def _cell(self, x, y):
        return math.floor(x / self.cell_size), math.floor(y / self.cell_size)

    def add(self, well):
        if all(v is not None and math.isfinite(v) for v in (well.x_coord, well.y_coord)):
            self._by_cell[self._cell(well.x_coord, well.y_coord)].append(well)
            self._by_name[normalize_well_name(well.name)].append(well)

    def candidates(self, name, x, y):
        """Limit the search to a circle even for wells with identical names."""
        # Only exact names need to be searched outside the small review area.
        result = {well.id: well for well in self._by_name.get(normalize_well_name(name), ())
                  if math.hypot(well.x_coord - x, well.y_coord - y) <= self.max_distance}
        cell_x, cell_y = self._cell(x, y)
        for offset_x in (-1, 0, 1):
            for offset_y in (-1, 0, 1):
                for well in self._by_cell.get((cell_x + offset_x, cell_y + offset_y), ()):
                    if math.hypot(well.x_coord - x, well.y_coord - y) <= self.cell_size:
                        result[well.id] = well
        return result.values()


def rank_well_candidates(wells, name, x, y, area="", areas_by_well=None, *, max_distance=DEFAULT_SEARCH_RADIUS):
    """A wider search radius must not make unrelated identifiers more plausible."""
    if isinstance(areas_by_well, dict):
        # Older callers supply only area values, without their column labels.
        groups = WellGroups("Площадь")
        for well_id, values in areas_by_well.items():
            for value in values:
                groups.add(well_id, "Площадь", value)
        areas_by_well = groups
    ranked = []
    imported_name = normalize_well_name(name)
    for well in wells:
        if well.x_coord is None or well.y_coord is None:
            continue
        distance = math.hypot(well.x_coord - x, well.y_coord - y)
        if not math.isfinite(distance) or distance > max_distance:
            continue
        db_name = normalize_well_name(well.name)
        if distance > AUTO_MATCH_DISTANCE and (not imported_name or db_name != imported_name):
            continue
        name_similarity = text_similarity(db_name, imported_name)
        area_similarity, category, matched_area = (
            areas_by_well.best_match(well.id, area) if areas_by_well else (0.0, "", "")
        )
        # Preserve the original 100 m scoring scale independently of the search radius.
        coordinate_score = max(0.0, 1.0 - distance / 100.0)
        available = [(name_similarity, 0.5), (coordinate_score, 0.35)]
        if area:
            available.append((area_similarity, 0.15))
        score = sum(value * weight for value, weight in available) / sum(weight for _, weight in available)
        if score >= 0.45:
            ranked.append(WellCandidate(well, distance, name_similarity, area_similarity, matched_area, score, category))
    return sorted(ranked, key=lambda item: (-item.score, item.distance))


def other_fields_match(candidate, area=""):
    """Check the well number/name and, when supplied, the area."""
    return candidate.name_similarity == 1.0 and (
        not area or candidate.area_similarity >= 0.8
    )


def is_confident_match(candidate, area=""):
    """Matching fields and coordinates within 50 m are safe to merge automatically."""
    return candidate.distance <= AUTO_MATCH_DISTANCE and other_fields_match(candidate, area)


def requires_confirmation(candidate, area=""):
    """Ask about every plausible candidate that is unsafe to merge automatically.

    Candidate ranking has already discarded unrelated records.  Previously a
    nearby record with a spelling or area discrepancy fell between the two
    decisions: it was neither merged nor shown for confirmation and therefore
    got inserted as a duplicate.
    """
    return not is_confident_match(candidate, area)
