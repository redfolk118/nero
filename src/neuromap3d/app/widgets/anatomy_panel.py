"""Right panel: the anatomical structures and the list of EEG electrodes."""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QColorDialog,
    QDoubleSpinBox,
    QHBoxLayout,
    QHeaderView,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from .qc_panel import QCPanel

__all__ = ["AnatomyPanel"]


def _quality_color(confidence: float) -> QColor:
    """Colour of the quality value: green, amber or red."""
    if confidence >= 0.7:
        return QColor(0, 140, 60)
    if confidence >= 0.4:
        return QColor(190, 120, 0)
    return QColor(200, 40, 40)


class AnatomyPanel(QWidget):
    """Shows the reconstructed structures and the electrodes."""

    structure_visibility_changed = Signal(str, bool)
    structure_opacity_changed = Signal(str, float)
    structure_color_changed = Signal(str, object)
    electrode_selected = Signal(str)
    electrode_visibility_changed = Signal(str, bool)
    electrode_visibility_all = Signal(bool)
    electrode_delete_requested = Signal(str)
    electrode_lock_toggled = Signal(str, bool)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)

        self.tabs = QTabWidget()
        layout.addWidget(self.tabs)

        # -- anatomy ------------------------------------------------------
        anatomy_page = QWidget()
        anatomy_layout = QVBoxLayout(anatomy_page)
        self.tree = QTreeWidget()
        self.tree.setHeaderLabels(["Структура", "Качество"])
        self.tree.setColumnWidth(0, 220)
        self.tree.headerItem().setToolTip(
            1,
            "Оценка качества сегментации структуры (эвристика, не точность измерений).\n"
            "Она показывает, насколько правдоподобно выделена структура:\n"
            "доля объёма в поле зрения, отношение объёмов и т. п.\n\n"
            "Как повысить:\n"
            "• T1-взвешенная 3D-последовательность с тонкими срезами;\n"
            "• корректно выбранная серия и правильная ориентация;\n"
            "• для черепа — данные КТ (в МРТ кость не видна);\n"
            "• для мозга — FreeSurfer/SynthStrip вместо порогового метода.",
        )
        self.tree.currentItemChanged.connect(self._on_tree_selection)
        self.tree.itemChanged.connect(self._on_item_changed)
        anatomy_layout.addWidget(self.tree)

        self.opacity_spin = QDoubleSpinBox()
        self.opacity_spin.setRange(0.0, 1.0)
        self.opacity_spin.setSingleStep(0.05)
        self.opacity_spin.setValue(1.0)
        self.opacity_spin.valueChanged.connect(self._on_opacity_changed)
        self.color_button = QPushButton("Цвет…")
        self.color_button.clicked.connect(self._on_color_clicked)
        row = QHBoxLayout()
        row.addWidget(self.opacity_spin)
        row.addWidget(self.color_button)
        anatomy_layout.addLayout(row)
        self.tabs.addTab(anatomy_page, "Анатомия")

        # -- electrodes ---------------------------------------------------
        electrode_page = QWidget()
        electrode_layout = QVBoxLayout(electrode_page)
        self.table = QTableWidget(0, 7)
        self.table.setHorizontalHeaderLabels(
            ["Электрод", "X", "Y", "Z", "Полушарие", "Тип", "Источник"]
        )
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.table.setSelectionBehavior(QTableWidget.SelectRows)
        self.table.setSelectionMode(QTableWidget.SingleSelection)
        self.table.itemSelectionChanged.connect(self._on_electrode_selected)
        self.table.itemChanged.connect(self._on_electrode_edited)
        electrode_layout.addWidget(self.table)

        buttons = QHBoxLayout()
        self.show_all_button = QPushButton("Показать все")
        self.show_all_button.clicked.connect(lambda: self.electrode_visibility_all.emit(True))
        self.hide_all_button = QPushButton("Скрыть все")
        self.hide_all_button.clicked.connect(lambda: self.electrode_visibility_all.emit(False))
        self.delete_button = QPushButton("Удалить")
        self.delete_button.clicked.connect(self._on_delete_clicked)
        for button in (self.show_all_button, self.hide_all_button, self.delete_button):
            buttons.addWidget(button)
        electrode_layout.addLayout(buttons)
        self.tabs.addTab(electrode_page, "Электроды")

        # -- control of the segmentation ----------------------------------
        self.qc_panel = QCPanel()
        self.tabs.addTab(self.qc_panel, "Контроль качества")

        self._visible_column = None
        self._updating = False
        self._items: dict[str, QTreeWidgetItem] = {}

    # -- anatomy ---------------------------------------------------------
    def set_structures(self, structures) -> None:
        """Fill the tree with the structures of the project."""
        self._updating = True
        self.tree.clear()
        self._items.clear()
        for structure in structures:
            confidence = (
                f"{structure.confidence * 100:.0f} %"
                if structure.confidence is not None
                else "—"
            )
            status = getattr(structure, "status", "actual")
            status_note = {
                "actual": "Сегментация по данным МРТ",
                "estimated": "Расчётная анатомическая оценка — требует проверки",
                "unavailable": "Недоступно по качеству исходных данных",
            }.get(status, status)
            item = QTreeWidgetItem([structure.label, confidence])
            item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
            item.setCheckState(0, Qt.Checked if structure.visible else Qt.Unchecked)
            item.setData(0, Qt.UserRole, structure.key)
            color = QColor(*[int(255 * c) for c in structure.color])
            item.setForeground(0, color)
            if structure.confidence is not None:
                item.setForeground(1, _quality_color(structure.confidence))
            if status != "actual":
                item.setForeground(1, QColor(190, 120, 0))
            quality_note = (
                "Оценка качества сегментации (эвристика):\n"
                "доля объёма структуры в поле зрения, отношение объёмов и т. п.\n"
                "Это не точность измерений, а признак того, что сегментация "
                "выглядит правдоподобно."
            )
            item.setToolTip(
                0,
                f"{structure.label}\nКлюч: {structure.key}\n"
                f"Качество: {confidence}\nСтатус: {status_note}\n{structure.notes}",
            )
            item.setToolTip(1, f"{structure.label}\n{status_note}\n{quality_note}")
            self.tree.addTopLevelItem(item)
            self._items[structure.key] = item
        self._updating = False

    def set_qc_report(self, report: dict | None) -> None:
        """Show the control report of the segmentation."""
        self.qc_panel.set_report(report)

    def _on_tree_selection(self, current, _previous) -> None:
        if current is None:
            return
        structure = self._current_structure()
        if structure is None:
            return
        self.opacity_spin.blockSignals(True)
        self.opacity_spin.setValue(structure.opacity)
        self.opacity_spin.blockSignals(False)
        self._show_color_on_button(structure.color)

    def _current_structure(self):
        item = self.tree.currentItem()
        if item is None:
            return None
        key = item.data(0, Qt.UserRole)
        return getattr(self, "_structure_lookup", {}).get(key)

    def _on_item_changed(self, item, column) -> None:
        if self._updating or column != 0:
            return
        key = item.data(0, Qt.UserRole)
        visible = item.checkState(0) == Qt.Checked
        self.structure_visibility_changed.emit(key, visible)

    def _on_opacity_changed(self, value: float) -> None:
        if self._updating:
            return
        item = self.tree.currentItem()
        if item is None:
            return
        key = item.data(0, Qt.UserRole)
        self.structure_opacity_changed.emit(key, float(value))

    def _on_color_clicked(self) -> None:
        structure = self._current_structure()
        if structure is None:
            return
        color = QColor(*[int(255 * c) for c in structure.color])
        chosen = QColorDialog.getColor(color, self, "Цвет структуры")
        if chosen.isValid():
            self.structure_color_changed.emit(
                structure.key, (chosen.redF(), chosen.greenF(), chosen.blueF())
            )

    def _show_color_on_button(self, color) -> None:
        """Show the current colour of the structure on the colour button."""
        try:
            channels = [int(255 * float(c)) for c in color]
        except (TypeError, ValueError):
            return
        if len(channels) != 3:
            return
        qcolor = QColor(*channels)
        self.color_button.setStyleSheet(
            f"QPushButton {{ background-color: {qcolor.name()}; color: "
            f"{'black' if qcolor.lightness() > 127 else 'white'}; }}"
        )

    def refresh_structure_color(self, key: str, color) -> None:
        """Reflect the new colour of a structure in the tree and the button."""
        item = self._items.get(key)
        if item is not None:
            channels = [int(255 * float(c)) for c in color]
            item.setForeground(0, QColor(*channels))
        structure = getattr(self, "_structure_lookup", {}).get(key)
        if structure is not None and structure.key == key:
            self._show_color_on_button(color)

    def set_structure_lookup(self, lookup: dict) -> None:
        """Provide access to the project structures by key."""
        self._structure_lookup = lookup

    # -- electrodes ------------------------------------------------------
    def set_electrodes(self, electrodes) -> None:
        self._updating = True
        self.table.setRowCount(0)
        for electrode in electrodes:
            row = self.table.rowCount()
            self.table.insertRow(row)
            name_item = QTableWidgetItem(electrode.name)
            name_item.setData(Qt.UserRole, electrode.name)
            name_item.setFlags(
                name_item.flags() | Qt.ItemIsUserCheckable | Qt.ItemIsEnabled
            )
            name_item.setCheckState(
                Qt.Checked if not electrode.locked else Qt.Unchecked
            )
            self.table.setItem(row, 0, name_item)
            for column, value in enumerate(electrode.position, start=1):
                self.table.setItem(row, column, QTableWidgetItem(f"{value:.1f}"))
            self.table.setItem(row, 4, QTableWidgetItem(electrode.hemisphere))
            self.table.setItem(row, 5, QTableWidgetItem(electrode.kind))
            self.table.setItem(row, 6, QTableWidgetItem(electrode.source))
        self._updating = False

    def update_electrode(self, electrode) -> None:
        for row in range(self.table.rowCount()):
            item = self.table.item(row, 0)
            if item is not None and item.data(Qt.UserRole) == electrode.name:
                self._updating = True
                for column, value in enumerate(electrode.position, start=1):
                    self.table.setItem(row, column, QTableWidgetItem(f"{value:.1f}"))
                self.table.setItem(row, 6, QTableWidgetItem(electrode.source))
                self._updating = False
                return

    def select_electrode(self, name: str) -> None:
        for row in range(self.table.rowCount()):
            item = self.table.item(row, 0)
            if item is not None and item.data(Qt.UserRole) == name:
                self.table.selectRow(row)
                return

    def _on_electrode_selected(self) -> None:
        if self._updating:
            return
        row = self.table.currentRow()
        if row < 0:
            return
        item = self.table.item(row, 0)
        if item is None:
            return
        name = item.data(Qt.UserRole)
        if name:
            self.electrode_selected.emit(name)

    def _on_electrode_edited(self, item: QTableWidgetItem) -> None:
        if self._updating or item.column() != 0:
            return
        name = item.data(Qt.UserRole)
        if not name:
            return
        locked = item.checkState(0) != Qt.Checked
        self.electrode_lock_toggled.emit(name, locked)

    def _on_delete_clicked(self) -> None:
        row = self.table.currentRow()
        if row < 0:
            return
        item = self.table.item(row, 0)
        if item is None:
            return
        name = item.data(Qt.UserRole)
        if name:
            self.electrode_delete_requested.emit(name)
