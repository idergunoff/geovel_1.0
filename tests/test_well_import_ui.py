"""Drive the actual Add Wells form and duplicate prompts against an isolated database."""
import importlib.util
import os
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PyQt5")
pytest.importorskip("sqlalchemy")
pd = pytest.importorskip("pandas")

from PyQt5 import QtCore, QtWidgets
from PyQt5.QtWidgets import QMessageBox
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from models_db.model import Base, Boundary, Well, WellOptionally
import models_db.model_cluster  # noqa: F401
import models_db.model_profile_features  # noqa: F401


@pytest.fixture
def importer(monkeypatch, tmp_path):
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    db = sessionmaker(bind=engine)()
    window = QtWidgets.QMainWindow()
    source = tmp_path / "import.txt"
    # Avoid loading the main application, which creates its own QApplication and database.
    func = ModuleType("func")
    vars(func).update(
        MainWindow=window, ui=SimpleNamespace(progressBar=QtWidgets.QProgressBar()),
        session=db, Well=Well, WellOptionally=WellOptionally, Boundary=Boundary,
        Qt=QtCore.Qt, QApplication=QtWidgets.QApplication, QMessageBox=QMessageBox, pd=pd,
        QFileDialog=SimpleNamespace(getOpenFileName=lambda **kwargs: (str(source), "")),
        clean_dataframe=lambda df: df.fillna(""), set_info=lambda *args: None,
        update_list_well=lambda **kwargs: None,
    )
    monkeypatch.setitem(sys.modules, "func", func)
    monkeypatch.setitem(sys.modules, "monitoring", SimpleNamespace(update_list_h_well=None))
    monkeypatch.setitem(sys.modules, "velocity_model", SimpleNamespace(update_list_binding=None))
    spec = importlib.util.spec_from_file_location("well_under_test", Path(__file__).parents[1] / "well.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    def open_form(rows, file_format="utf-8"):
        nonlocal source
        header = "Номер;X;Y;Alt;Залежь;Куст"
        if file_format == "xlsx":
            pytest.importorskip("openpyxl")
            source = source.with_suffix(".xlsx")
            data = [row.split(";") for row in rows.splitlines()]
            pd.DataFrame(data, columns=header.split(";")).to_excel(source, index=False)
        else:
            source.write_text(header + "\n" + rows, encoding=file_format)
        module.add_wells()
        form = window.findChild(QtWidgets.QDialog, "WellLoader")
        for field, column in zip(("name", "x", "y", "alt"), ("Номер", "X", "Y", "Alt")):
            form.findChild(QtWidgets.QComboBox, "comboBox_" + field).setCurrentText(column)
        return form

    yield db, open_form
    window.close()
    app.processEvents()
    db.close()
    engine.dispose()


def review(form, answers):
    prompts = []

    def respond():
        for box in form.findChildren(QMessageBox):
            if box.isVisible():
                checkbox = box.checkBox()
                index = len(prompts)
                prompts.append((box.text(), checkbox.text() if checkbox else None))
                action, repeat = answers[index] if index < len(answers) else (QMessageBox.Cancel, False)
                if checkbox:
                    checkbox.setChecked(repeat)
                box.button(action).click()

    timer = QtCore.QTimer()
    timer.timeout.connect(respond)
    timer.start(5)
    buttons = form.findChild(QtWidgets.QDialogButtonBox)
    buttons.button(QtWidgets.QDialogButtonBox.Ok).click()
    timer.stop()
    return prompts


def test_bulk_decisions_are_local_to_exact_numbers_and_nonempty_group(importer):
    db, open_form = importer
    for i, name in enumerate(("11", "12", "13-А", "14", "15", "16", "17", "18")):
        well = Well(name=name, x_coord=i * 2000, y_coord=0, alt=1)
        db.add(well)
        db.flush()
        db.add(WellOptionally(well_id=well.id, option="Площадь", value="Северная"))
    db.commit()

    form = open_form(
        "11;100;0;11;Северная;А\n12;2500;0;12;северная;А\n13;4001;0;13;Северная;А\n"
        "14;6501;0;14;Северная;А\n15;8050;0;15;Северная;А\n16;10100;0;16;Южная;А\n"
        "17;12100;0;17;Южная;А\n18;14100;0;18;;А\n"
    )
    assert form.findChild(QtWidgets.QSpinBox, "spinBox_radius").value() == 500
    assert form.findChild(QtWidgets.QComboBox, "comboBox_group").currentData() == "Залежь"
    form.findChild(QtWidgets.QLineEdit, "lineEdit_opt").setText("Залежь")
    prompts = review(form, [(QMessageBox.Yes, True), (QMessageBox.Cancel, False),
                            (QMessageBox.No, True), (QMessageBox.Cancel, False)])
    assert [bool(label) for _, label in prompts] == [True, False, True, False]
    assert "Площадь" in prompts[0][0] and "Залежь" in prompts[0][1]
    assert "13-А" in prompts[1][0] and "Южная" in prompts[2][1]
    assert [w.alt for w in db.query(Well).order_by(Well.id)] == [11, 12, 1, 1, 15, 1, 1, 1, 14, 16, 17]
    assert db.query(WellOptionally).filter_by(option="Залежь").count() == 6

    # Starting another import from the same form must ask again.
    assert "100.0 м" in review(form, [])[0][0]


@pytest.mark.parametrize("column", ["Куст", "Без группировки"])
def test_manual_group_and_custom_radius(importer, column):
    db, open_form = importer
    db.add_all([Well(name="11", x_coord=0, y_coord=0), Well(name="12", x_coord=2000, y_coord=0)])
    db.commit()
    form = open_form("11;90;0;1;Северная;А\n12;2091;0;2;Северная;А\n")
    form.findChild(QtWidgets.QComboBox, "comboBox_group").setCurrentText(column)
    form.findChild(QtWidgets.QSpinBox, "spinBox_radius").setValue(90)
    prompts = review(form, [(QMessageBox.Yes, True)])
    assert len(prompts) == 1
    assert bool(prompts[0][1]) == (column == "Куст")
    assert db.query(Well).count() == 3
    assert db.query(WellOptionally).count() == 0


@pytest.mark.parametrize("file_format", ["utf-8", "cp1251", "xlsx"])
def test_numeric_mismatch_creates_new_wells_and_symbols_bypass_bulk_update(importer, file_format):
    db, open_form = importer
    for i, name in enumerate(("124", "125", "126*", "127")):
        db.add(Well(name=name, x_coord=i * 1000, y_coord=0, alt=1))
    db.commit()
    form = open_form(
        "124;100;0;10;Северная;А\n0125;1000;0;11;Северная;А\n"
        "126;2000;0;12;Северная;А\n128;3000;0;13;Северная;А\n", file_format,
    )
    prompts = review(form, [(QMessageBox.Yes, True), (QMessageBox.Cancel, False)])
    assert len(prompts) == 2
    assert "126*" in prompts[1][0] and prompts[1][1] is None
    assert [(w.name, w.alt) for w in db.query(Well).order_by(Well.id)] == [
        ("124", 10), ("125", 1), ("126*", 1), ("127", 1), ("0125", 11), ("128", 13),
    ]
