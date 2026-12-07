"""Right panel: the anatomical structures and the list of EEG electrodes."""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QColorDialog,
    QDoubleSpinBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QHeaderView,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QToolButton,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ...visualization.anatomy import group_path, source_name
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
    structure_selected = Signal(object)
    isolate_toggled = Signal(bool)
    focus_requested = Signal(str)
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
        self.search = QLineEdit()
        self.search.setPlaceholderText("Поиск структуры")
        self.search.setClearButtonEnabled(True)
        self.search.textChanged.connect(self._filter_tree)
        anatomy_layout.addWidget(self.search)
        self.tree = QTreeWidget()
        self.tree.setHeaderLabels(["Структура", "Источник", "Качество"])
        self.tree.setUniformRowHeights(True)
        self.tree.setIndentation(12)
        header = self.tree.header()
        header.setStretchLastSection(False)
        header.setSectionResizeMode(0, QHeaderView.Stretch)
        header.setSectionResizeMode(1, QHeaderView.ResizeToContents)
        header.setSectionResizeMode(2, QHeaderView.ResizeToContents)
        self.tree.headerItem().setToolTip(
            2,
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
        self.opacity_spin.setAccessibleName("Непрозрачность структуры")
        self.opacity_spin.setToolTip("Непрозрачность структуры")
        row.addWidget(self.opacity_spin)
        row.addWidget(self.color_button)
        anatomy_layout.addLayout(row)
        operations = QHBoxLayout()
        self.isolate_button = QPushButton("Изолировать")
        self.isolate_button.setCheckable(True)
        self.isolate_button.toggled.connect(self.isolate_toggled)
        operations.addWidget(self.isolate_button)
        self.focus_button = QPushButton("К структуре")
        self.focus_button.clicked.connect(self._focus)
        operations.addWidget(self.focus_button)
        anatomy_layout.addLayout(operations)
        self.details = QLabel()
        self.details.setTextFormat(Qt.PlainText)
        self.details.setWordWrap(True)
        self.details.setMaximumHeight(76)
        anatomy_layout.addWidget(self.details)
        self.tabs.addTab(anatomy_page, "Анатомия")

        # -- electrodes ---------------------------------------------------
        electrode_page = QWidget()
        electrode_layout = QVBoxLayout(electrode_page)
        self.table = QTableWidget(0, 7)
        self.table.setHorizontalHeaderLabels(
            ["Электрод", "X", "Y", "Z", "Полушарие", "Тип", "Источник"]
        )
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.table.setSelectionBehavior(QTableWidget.SelectRows)
        self.table.setSelectionMode(QTableWidget.SingleSelection)
        self.table.itemSelectionChanged.connect(self._on_electrode_selected)
        self.table.itemChanged.connect(self._on_electrode_edited)
        electrode_layout.addWidget(self.table)

        buttons = QHBoxLayout()
        self.show_all_button = QToolButton()
        self.show_all_button.setText("Показать все")
        self.show_all_button.clicked.connect(lambda: self.electrode_visibility_all.emit(True))
        self.hide_all_button = QToolButton()
        self.hide_all_button.setText("Скрыть все")
        self.hide_all_button.clicked.connect(lambda: self.electrode_visibility_all.emit(False))
        self.delete_button = QToolButton()
        self.delete_button.setText("Удалить")
        self.delete_button.clicked.connect(self._on_delete_clicked)
        buttons.addWidget(self.show_all_button)
        buttons.addWidget(self.hide_all_button)
        buttons.addStretch(1)
        electrode_layout.addLayout(buttons)
        electrode_layout.addWidget(self.delete_button, alignment=Qt.AlignRight)
        electrodes_tab = self.tabs.addTab(electrode_page, "ЭЭГ")
        self.tabs.setTabToolTip(electrodes_tab, "Электроды ЭЭГ")

        # -- control of the segmentation ----------------------------------
        self.qc_panel = QCPanel()
        quality_tab = self.tabs.addTab(self.qc_panel, "Качество")
        self.tabs.setTabToolTip(quality_tab, "Контроль качества сегментации")

        self._visible_column = None
        self._updating = False
        self._items: dict[str, QTreeWidgetItem] = {}
        self._structure_lookup = {}
        self._on_tree_selection(None, None)

    # -- anatomy ---------------------------------------------------------
    def set_structures(self, structures, algorithm="") -> None:
        """Rebuild the hierarchy from the result's structures and label IDs."""
        current = self._current_structure()
        current_key = current.key if current else None
        self._updating = True
        self.tree.clear()
        self._items.clear()
        self._structure_lookup = {item.key: item for item in structures}
        groups = {}
        for structure in structures:
            confidence = f"{structure.confidence * 100:.0f} %" if structure.confidence is not None else "—"
            source = source_name(structure, algorithm)
            path = group_path(structure, source)
            parent = None
            for depth, name in enumerate(path, 1):
                prefix = path[:depth]
                if prefix not in groups:
                    group = QTreeWidgetItem(parent or self.tree, [name])
                    group.setFlags(group.flags() | Qt.ItemIsAutoTristate | Qt.ItemIsUserCheckable)
                    group.setData(0, Qt.AccessibleDescriptionRole, name)
                    group.setCheckState(0, Qt.Unchecked)
                    group.setExpanded(depth == 1)
                    groups[prefix] = group
                parent = groups[prefix]
            item = QTreeWidgetItem(parent, [structure.label, source, confidence])
            item.setData(0, Qt.UserRole, structure.key)
            item.setCheckState(0, Qt.Checked if structure.visible else Qt.Unchecked)
            item.setData(0, Qt.DecorationRole, QColor.fromRgbF(*structure.color))
            if structure.confidence is not None:
                item.setForeground(2, _quality_color(structure.confidence))
            status = {
                "estimated": "Расчётная анатомическая оценка",
                "unavailable": "Структура недоступна по качеству данных",
            }.get(structure.status, "")
            item.setToolTip(0, "\n".join(filter(None, (f"{structure.label} • {source}",
                                                        status, structure.notes))))
            self._items[structure.key] = item
        if current_key in self._items:
            self.tree.setCurrentItem(self._items[current_key])
        self._updating = False
        self._filter_tree(self.search.text())
        self._on_tree_selection(self.tree.currentItem(), None)

    def set_visibility(self) -> None:
        self._updating = True
        for key, item in self._items.items():
            item.setCheckState(0, Qt.Checked if self._structure_lookup[key].visible else Qt.Unchecked)
        self._updating = False
        self._on_tree_selection(self.tree.currentItem(), None)

    def select_structure(self, key: str) -> None:
        item = self._items.get(key)
        if item is not None:
            self.tabs.setCurrentIndex(0)
            if item.isHidden():
                self.search.clear()
            parent = item.parent()
            while parent is not None:
                parent.setExpanded(True)
                parent = parent.parent()
            self.tree.setCurrentItem(item)
            self.tree.scrollToItem(item)

    def _filter_tree(self, text: str) -> None:
        query = text.strip().casefold()

        def apply(item):
            if item.childCount():
                matches = [apply(item.child(i)) for i in range(item.childCount())]
                visible = any(matches)
                if visible and query:
                    item.setExpanded(True)
            else:
                visible = query in item.text(0).casefold()
            item.setHidden(not visible)
            return visible

        for i in range(self.tree.topLevelItemCount()):
            apply(self.tree.topLevelItem(i))

    def set_qc_report(self, report: dict | None) -> None:
        """Show the control report of the segmentation."""
        self.qc_panel.set_report(report)

    def _on_tree_selection(self, current, _previous) -> None:
        if self._updating:
            return
        structure = self._current_structure()
        group = current is not None and current.childCount() > 0
        self.opacity_spin.setEnabled(structure is not None or group)
        self.color_button.setEnabled(structure is not None)
        self.focus_button.setEnabled(structure is not None)
        self.isolate_button.setEnabled(structure is not None or self.isolate_button.isChecked())
        if current is None:
            self.color_button.setStyleSheet("")
        if structure is not None:
            self.opacity_spin.blockSignals(True)
            self.opacity_spin.setValue(structure.opacity)
            self.opacity_spin.blockSignals(False)
            self._show_color_on_button(structure.color)
        elif group:
            self.opacity_spin.blockSignals(True)
            self.opacity_spin.setValue(self._structure_lookup[next(self._keys(current))].opacity)
            self.opacity_spin.blockSignals(False)
        self.structure_selected.emit(structure.key if structure else None)

    def _focus(self) -> None:
        structure = self._current_structure()
        if structure:
            self.focus_requested.emit(structure.key)

    def _keys(self, item):
        key = item.data(0, Qt.UserRole)
        if key is not None:
            yield key
        for i in range(item.childCount()):
            yield from self._keys(item.child(i))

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
        if key is not None:
            self.structure_visibility_changed.emit(key, item.checkState(0) == Qt.Checked)

    def _on_opacity_changed(self, value: float) -> None:
        if self._updating:
            return
        item = self.tree.currentItem()
        if item is not None:
            for key in self._keys(item):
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
            item.setData(0, Qt.DecorationRole, QColor(*channels))
        structure = getattr(self, "_structure_lookup", {}).get(key)
        if structure is not None and structure.key == key:
            self._show_color_on_button(color)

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
