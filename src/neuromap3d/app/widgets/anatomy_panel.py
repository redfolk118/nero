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

__all__ = ["AnatomyPanel"]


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
        self.tree.setHeaderLabels(["Структура", "Достоверность"])
        self.tree.setColumnWidth(0, 220)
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
            item = QTreeWidgetItem([structure.label, confidence])
            item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
            item.setCheckState(0, Qt.Checked if structure.visible else Qt.Unchecked)
            item.setData(0, Qt.UserRole, structure.key)
            color = QColor(*[int(255 * c) for c in structure.color])
            item.setForeground(0, color)
            item.setToolTip(
                0,
                f"{structure.label}\nКлюч: {structure.key}\n"
                f"Достоверность: {confidence}\n{structure.notes}",
            )
            self.tree.addTopLevelItem(item)
            self._items[structure.key] = item
        self._updating = False

    def _on_tree_selection(self, current, _previous) -> None:
        if current is None:
            return
        structure = self._current_structure()
        if structure is None:
            return
        self.opacity_spin.blockSignals(True)
        self.opacity_spin.setValue(structure.opacity)
        self.opacity_spin.blockSignals(False)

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
