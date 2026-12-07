"""The main window of NeuroMap 3D."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PySide6.QtCore import QObject, QPoint, QRunnable, Qt, QThread, QThreadPool, QTimer, Signal, Slot
from PySide6.QtGui import QAction, QKeySequence
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDockWidget,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMenu,
    QMessageBox,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QStatusBar,
    QSplitter,
    QStyle,
    QToolBar,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from ...core.configuration import AppConfig
from ...core.project import Project, Structure, StructureKind
from ...core.project_manager import (
    create_project,
    open_project,
    project_cache_dir,
    save_project,
    user_data_dir,
)
from ...core.task_runner import ProcessTask
from ...eeg.electrode_placement import (
    LANDMARK_LABELS,
    compare_methods,
    missing_landmarks,
    place_electrodes,
)
from ...eeg.electrode_system import get_system
from ...eeg.electrode_validation import validate_electrodes
from ...editing.electrode_editor import ElectrodeEditor
from ...editing.history import History
from ...editing.landmark_editor import LandmarkEditor
from ...export.project_export import export_project
from ...mri.pipeline import load_surface_npz
from ...segmentation.combined import COMBINED_MODE, FULL_HEAD_MODES
from ...segmentation.backend_process import log_tail
from ...visualization.anatomy import (
    add_charm_tissues, group_path, hemisphere, load_surface, measure_volume, native_volume_source,
    prepare_mri, source_name, structure_label_values, volume_paths,
)
from ...visualization.scene_3d import VIEW_PRESETS
from ...visualization.slicing import PLANE_AXES, PLANE_NORMALS
from ..dialogs.export_dialog import ExportDialog
from ..dialogs.import_dialog import ImportDialog
from ..dialogs.landmark_dialog import LandmarkDialog
from ..dialogs.settings_dialog import SettingsDialog
from ..widgets.anatomy_panel import AnatomyPanel
from ..widgets.mri_view import MRIView, PLANE_NAMES
from ..widgets.study_panel import StudyPanel
from ..widgets.viewer import ViewerWidget

__all__ = ["MainWindow"]


class _DisplaySignal(QObject):
    finished = Signal(object)


class _DisplayJob(QRunnable):
    """Prepare display data off the GUI thread. VTK actors stay on the GUI thread."""

    def __init__(self, generation, kind, key, func, args):
        super().__init__()
        self.signal = _DisplaySignal()
        self.generation = generation
        self.kind = kind
        self.key = key
        self.func = func
        self.args = args

    def run(self):
        try:
            result = self.func(*self.args)
        except Exception as error:  # noqa: BLE001 - delivered to the main window
            self.signal.finished.emit((self.generation, self.kind, self.key, None, str(error)))
        else:
            self.signal.finished.emit((self.generation, self.kind, self.key, result, None))


class _Worker(QThread):
    """Runs a pipeline function in a separate process."""

    progress = Signal(float, str)
    completed = Signal(object)
    failed = Signal(str)
    cancelled = Signal()

    def __init__(self, func, args=(), kwargs=None) -> None:
        super().__init__()
        self._func = func
        self._args = args
        self._kwargs = kwargs or {}
        self._task: ProcessTask | None = None
        self._cancel_requested = False

    def run(self) -> None:  # pragma: no cover - runs in the UI thread
        self._task = ProcessTask(self._func, *self._args, **self._kwargs).start()
        if self._cancel_requested:
            # The cancel request arrived before the worker process existed.
            self._task.cancel()
        next_message = 0
        while True:
            state = self._task.poll()
            for value, message in self._task.messages[next_message:]:
                self.progress.emit(value, message)
            next_message = len(self._task.messages)
            if state.status != "running":
                break
            self.msleep(80)
        if state.status == "done":
            self.completed.emit(state.result)
        elif state.status == "cancelled":
            self.cancelled.emit()
        else:
            self.failed.emit(state.error or state.message or "Задача не выполнена")

    def cancel(self) -> None:
        """Request the cancellation of the task.

        The request is remembered, because the worker process may not exist
        yet when the user presses the cancel button.
        """
        self._cancel_requested = True
        if self._task is not None:
            self._task.cancel()


class MainWindow(QMainWindow):
    """The main window of the application."""

    def __init__(self, config: AppConfig | None = None) -> None:
        super().__init__()
        self.setWindowTitle("NeuroMap 3D")
        self.config = config or AppConfig()

        self.project: Project | None = None
        self.surfaces: dict[str, object] = {}
        self.volumes: dict[str, object] = {}
        self._worker: _Worker | None = None
        self._shutting_down = False
        self._show_processing_log = False
        self._loading_project = False
        self._display_pool = QThreadPool(self)
        self._display_pool.setMaxThreadCount(2)
        self._display_generation = 0
        self._slice_revision = 0
        self._saved_slice_positions = {}
        self._mesh_revision = 0
        self._measurement_revision = 0
        self._pending_surfaces = set()
        self._failed_surfaces = set()
        self._display_paths = {}
        self._volume_measurements = {}
        self._pending_measurements = set()
        self._display_defaults = {}
        self._isolation = None
        self._selection = None
        self._focus_when_loaded = None
        self._initial_camera = False
        self._point = None
        self._point_structure = None
        self._split_sizes = [550, 450]
        self._refresh_timer = QTimer(self)
        self._refresh_timer.setSingleShot(True)
        self._refresh_timer.timeout.connect(self._refresh_display)
        # (sender, signal name) of every connection made by this window.  The
        # connections are released when the window is closed: a Qt connection
        # keeps its Python slot alive, and a slot that is a bound method of the
        # window would keep the window itself alive as well.
        self._connections: list[tuple[object, str]] = []

        self.history = History(
            capture=self._capture_state, restore=self._restore_state, limit=200
        )
        self.electrode_editor: ElectrodeEditor | None = None
        self.landmark_editor: LandmarkEditor | None = None

        self._create_central_widget()
        self._create_actions()
        self._create_toolbar()
        self._create_docks()
        self._create_status_bar()
        self._connect_signals()
        self._update_actions()
        self._restore_window_geometry()

    # -- window geometry ---------------------------------------------------
    def _restore_window_geometry(self) -> None:
        """Place and size the window so that it always fits the screen.

        The size and position of the previous session are restored when they
        are stored and still fit the available screen area; otherwise the
        window takes a default size clamped to that area, so that the docks
        and the status bar never fall below the edge of the screen.
        """
        stored = self.config.window_geometry or {}
        position = QPoint(int(stored.get("x", 0)), int(stored.get("y", 0)))
        has_stored_size = bool(stored.get("width") and stored.get("height"))
        screen = QApplication.screenAt(position) if has_stored_size else None
        screen = screen or QApplication.primaryScreen()
        if screen is None:
            self.resize(1440, 900)
            return
        title_height = self.style().pixelMetric(QStyle.PixelMetric.PM_TitleBarHeight)
        area = screen.availableGeometry().adjusted(8, title_height + 8, -8, -8)
        minimum = self.minimumSizeHint()
        width = min(max(int(stored.get("width") or 1440), minimum.width()), area.width())
        height = min(max(int(stored.get("height") or 900), minimum.height()), area.height())

        if has_stored_size:
            x = position.x()
            y = position.y()
            # Keep the whole window on the visible part of the screen.
            x = max(area.x(), min(x, area.x() + area.width() - width))
            y = max(area.y(), min(y, area.y() + area.height() - height))
        else:
            # The first launch centres the window on the available area.
            x = area.x() + (area.width() - width) // 2
            y = area.y() + (area.height() - height) // 2
        self.setGeometry(x, y, width, height)

    def _save_window_geometry(self) -> None:
        """Remember the size and position of the window for the next session."""
        rect = self.geometry()
        self.config.window_geometry = {
            "x": rect.x(),
            "y": rect.y(),
            "width": rect.width(),
            "height": rect.height(),
        }

    # -- connection bookkeeping -------------------------------------------
    def _connect(self, sender, signal_name: str, slot) -> None:
        """Connect a signal and remember it for the clean-up on close."""
        getattr(sender, signal_name).connect(slot)
        self._connections.append((sender, signal_name))

    def _disconnect_sender(self, sender) -> None:
        """Release the connections of a single sender (e.g. a finished worker)."""
        remaining: list[tuple[object, str]] = []
        for known, signal_name in self._connections:
            if known is sender:
                try:
                    getattr(known, signal_name).disconnect()
                except (RuntimeError, TypeError, AttributeError):
                    pass
            else:
                remaining.append((known, signal_name))
        self._connections = remaining

    def _disconnect_all(self) -> None:
        """Release every connection made by this window.

        Without this the Qt connections keep the bound methods (and therefore
        the window itself) alive, so the window could never be collected.
        """
        for sender, signal_name in self._connections:
            try:
                getattr(sender, signal_name).disconnect()
            except (RuntimeError, TypeError, AttributeError):
                pass
        self._connections.clear()

    # -- construction ----------------------------------------------------
    def _create_actions(self) -> None:
        self.new_action = QAction("Новый проект", self)
        self.new_action.setShortcut(QKeySequence.New)
        self._connect(self.new_action, "triggered", self.new_project)

        self.open_action = QAction("Открыть проект…", self)
        self.open_action.setShortcut(QKeySequence.Open)
        self._connect(self.open_action, "triggered", self.open_project_dialog)

        self.save_action = QAction("Сохранить проект", self)
        self.save_action.setShortcut(QKeySequence.Save)
        self._connect(self.save_action, "triggered", self.save_project)

        self.save_as_action = QAction("Сохранить как…", self)
        self.save_as_action.setShortcut(QKeySequence.SaveAs)
        self._connect(self.save_as_action, "triggered", self.save_project_as)

        self.import_action = QAction("Импорт МРТ…", self)
        self._connect(self.import_action, "triggered", self.import_mri)

        self.export_action = QAction("Экспорт…", self)
        self._connect(self.export_action, "triggered", self.export_data)

        self.settings_action = QAction("Настройки…", self)
        self._connect(self.settings_action, "triggered", self.open_settings)

        self.quit_action = QAction("Выход", self)
        self.quit_action.setShortcut(QKeySequence.Quit)
        self._connect(self.quit_action, "triggered", self.close)

        self.undo_action = QAction("Отменить", self)
        self.undo_action.setShortcut(QKeySequence.Undo)
        self._connect(self.undo_action, "triggered", self.undo)

        self.redo_action = QAction("Повторить", self)
        self.redo_action.setShortcut(QKeySequence.Redo)
        self._connect(self.redo_action, "triggered", self.redo)

        self.landmarks_action = QAction("Ориентиры…", self)
        self._connect(self.landmarks_action, "triggered", self.edit_landmarks)

        self.place_action = QAction("Разместить электроды", self)
        self._connect(self.place_action, "triggered", self.place_electrodes)

        self.edit_electrode_action = QAction("Режим перемещения электродов", self)
        self.edit_electrode_action.setCheckable(True)
        self._connect(self.edit_electrode_action, "toggled", self._toggle_edit_electrodes)

        self.labels_action = QAction("Подписи электродов", self)
        self.labels_action.setCheckable(True)
        self._connect(self.labels_action, "toggled", self.viewer.set_labels_visible)

        self.review_action = QAction("Проверка сегментации на МРТ…", self)
        self.review_action.setToolTip(
            "Показать маски на исходном МРТ в трёх проекциях и скорректировать "
            "границу шеи вручную"
        )
        self._connect(self.review_action, "triggered", self.review_segmentation)

    def _menu_button(self, text: str, menu: QMenu) -> None:
        button = QToolButton()
        button.setText(text)
        button.setMenu(menu)
        button.setPopupMode(QToolButton.InstantPopup)
        self.toolbar.addWidget(button)

    def _create_toolbar(self) -> None:
        self.toolbar = QToolBar("Основная панель")
        self.toolbar.setObjectName("main_toolbar")
        self.toolbar.setMovable(False)
        self.addToolBar(self.toolbar)

        file_menu = self.menuBar().addMenu("Проект")
        for action in (self.new_action, self.open_action, self.save_action, self.save_as_action,
                       self.import_action, self.export_action, self.quit_action):
            file_menu.addAction(action)
        self.toolbar.addAction(self.open_action)
        self.toolbar.addAction(self.save_action)

        process = self.menuBar().addMenu("Обработка МРТ")
        process.addAction(self.import_action)
        process.addAction("Предобработка", self.run_preprocessing)
        process.addAction("Сегментация структур", self.run_segmentation)
        process.addAction("Трёхмерная реконструкция", self.run_reconstruction)
        process.addAction(self.review_action)
        process.addSeparator()
        self.cancel_action = process.addAction("Отменить обработку", self.cancel_task)
        self.cancel_action.setEnabled(False)
        self._menu_button("Обработка", process)
        self.processing_menu = process
        self.toolbar.addSeparator()

        self.view_mode_combo = QComboBox()
        self.view_mode_combo.addItem("3D", "3d")
        self.view_mode_combo.addItem("МРТ", "mri")
        self.view_mode_combo.addItem("Совместный просмотр", "joint")
        self.view_mode_combo.setAccessibleName("Режим просмотра")
        self._connect(self.view_mode_combo, "currentIndexChanged", self._on_view_mode_changed)
        self.toolbar.addWidget(self.view_mode_combo)
        self.clip_action = self.toolbar.addAction("Разрез")
        self.clip_action.setCheckable(True)
        self._connect(self.clip_action, "toggled", self._on_clip_toggled)
        self.reset_view_action = self.toolbar.addAction("Сброс камеры")
        self._connect(self.reset_view_action, "triggered", self._on_reset_view)

        self.view_menu = self.menuBar().addMenu("Вид")
        cameras = self.view_menu.addMenu("Камера")
        names = ("Спереди", "Сзади", "Слева", "Справа", "Сверху", "Снизу")
        self.camera_actions = {}
        for label, preset in zip(names, VIEW_PRESETS):
            self.camera_actions[preset] = cameras.addAction(
                label, lambda name=preset: self.viewer.set_view(name)
            )
        cameras.addSeparator()
        cameras.addAction(self.reset_view_action)
        cameras.addAction("Приблизить", self._on_zoom_in)
        cameras.addAction("Отдалить", self._on_zoom_out)

        edit = self.menuBar().addMenu("Правка")
        edit.addAction(self.undo_action)
        edit.addAction(self.redo_action)

        eeg = self.menuBar().addMenu("Электроды")
        for action in (self.landmarks_action, self.place_action, self.edit_electrode_action,
                       self.labels_action):
            eeg.addAction(action)
        self.toolbar.addSeparator()
        self.toolbar.addAction(self.settings_action)

    def _create_docks(self) -> None:
        self.study_panel = StudyPanel()
        self.study_dock = QDockWidget("Данные исследования", self)
        self.study_dock.setObjectName("study_dock")
        study_scroll = QScrollArea()
        study_scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        study_scroll.setWidgetResizable(True)
        study_scroll.setWidget(self.study_panel)
        scrollbar_width = study_scroll.style().pixelMetric(QStyle.PixelMetric.PM_ScrollBarExtent)
        study_scroll.setMinimumWidth(self.study_panel.minimumSizeHint().width() + scrollbar_width + 8)
        self.study_dock.setWidget(study_scroll)
        self.study_dock.setAllowedAreas(Qt.LeftDockWidgetArea | Qt.RightDockWidgetArea)
        self.addDockWidget(Qt.LeftDockWidgetArea, self.study_dock)
        self.study_dock.hide()

        self.anatomy_panel = AnatomyPanel()
        self.anatomy_dock = QDockWidget("Анатомия", self)
        self.anatomy_dock.setObjectName("anatomy_dock")
        self.anatomy_dock.setWidget(self.anatomy_panel)
        self.anatomy_dock.setAllowedAreas(Qt.LeftDockWidgetArea | Qt.RightDockWidgetArea)
        self.addDockWidget(Qt.RightDockWidgetArea, self.anatomy_dock)
        self.resizeDocks([self.study_dock, self.anatomy_dock], [260, 305], Qt.Horizontal)

        self.layer_combo = QComboBox()
        self.layer_combo.setAccessibleName("Предустановка видимости анатомии")
        for label, key in (
            ("Режимы отображения", ""),
            ("Вся голова", "head"), ("Череп", "skull"), ("Только головной мозг", "brain"),
            ("Анатомические области коры", "cortex"), ("Глубокие структуры", "deep"),
            ("Прозрачная голова", "transparent"), ("Сброс отображения", "reset"),
        ):
            self.layer_combo.addItem(label, key)
        self._connect(self.layer_combo, "activated", self._apply_layer_preset)
        self.anatomy_panel.layout().insertWidget(0, self.layer_combo)

        for panel in (self.study_dock, self.anatomy_dock, self.toolbar):
            self.view_menu.addAction(panel.toggleViewAction())
        anatomy_action = self.anatomy_dock.toggleViewAction()
        anatomy_action.setShortcut(QKeySequence("Ctrl+Shift+A"))
        self.toolbar.addAction(anatomy_action)
        self.processing_menu.addAction(self.study_dock.toggleViewAction())

    def _create_central_widget(self) -> None:
        self.viewer = ViewerWidget()
        self.viewer.setMinimumSize(160, 140)
        self.mri_view = MRIView(self.viewer.slices)
        self.slice_sliders = self.mri_view.sliders
        self.slice_checks = self.mri_view.checks
        self.slice_labels = self.mri_view.labels
        self.splitter = QSplitter(Qt.Horizontal)
        self.splitter.setChildrenCollapsible(False)
        self.splitter.addWidget(self.viewer)
        self.splitter.addWidget(self.mri_view)
        self.splitter.setStretchFactor(0, 1)
        self.splitter.setStretchFactor(1, 1)
        self.mri_view.hide()

        self.clip_controls = QWidget()
        row = QHBoxLayout(self.clip_controls)
        row.setContentsMargins(6, 2, 6, 2)
        self.clip_direction = QComboBox()
        for plane, label in PLANE_NAMES.items():
            self.clip_direction.addItem(label, plane)
        self.clip_direction.setAccessibleName("Направление разреза")
        row.addWidget(self.clip_direction)
        self.clip_slider = QSlider(Qt.Horizontal)
        self.clip_slider.setAccessibleName("Положение разреза")
        row.addWidget(self.clip_slider, 1)
        self.clip_mm = QLabel("—")
        row.addWidget(self.clip_mm)
        self.clip_reverse = QToolButton()
        self.clip_reverse.setText("Сторона")
        self.clip_reverse.setCheckable(True)
        self.clip_reverse.setToolTip("Сменить сторону отсечения")
        row.addWidget(self.clip_reverse)
        reset = QToolButton()
        reset.setText("В центр")
        row.addWidget(reset)
        self.clip_colors = QCheckBox("Ткани")
        self.clip_colors.setToolTip("Наложить карту сегментации на плоскость разреза")
        self.clip_colors.setChecked(True)
        row.addWidget(self.clip_colors)
        self.clip_controls.hide()
        self._connect(self.clip_direction, "currentIndexChanged", self._reset_clip)
        self._connect(self.clip_slider, "valueChanged", self._move_clip)
        self._connect(self.clip_reverse, "toggled", self._update_clip)
        self._connect(self.clip_colors, "toggled", self._update_clip)
        self._connect(reset, "clicked", self._reset_clip)

        center = QWidget()
        layout = QVBoxLayout(center)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(self.clip_controls)
        layout.addWidget(self.splitter, 1)
        self.setCentralWidget(center)

    def _create_status_bar(self) -> None:
        status = QStatusBar()
        self.setStatusBar(status)
        self.status_label = QLabel("Готово")
        self.status_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        status.addWidget(self.status_label, 1)
        self.view_label = QLabel("Масштаб: —")
        status.addPermanentWidget(self.view_label)
        self.point_label = QLabel()
        self.point_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        status.addWidget(self.point_label, 1)
        self.point_label.hide()

    def _connect_signals(self) -> None:
        self._connect(self.study_panel, "import_requested", self.import_mri)
        self._connect(self.study_panel, "preprocess_requested", self.run_preprocessing)
        self._connect(self.study_panel, "segment_requested", self.run_segmentation)
        self._connect(self.study_panel, "reconstruct_requested", self.run_reconstruction)
        self._connect(
            self.study_panel, "place_electrodes_requested", self.place_electrodes
        )
        self._connect(self.study_panel, "cancel_requested", self.cancel_task)

        self._connect(
            self.anatomy_panel, "structure_visibility_changed", self._on_structure_visibility
        )
        self._connect(
            self.anatomy_panel, "structure_opacity_changed", self._on_structure_opacity
        )
        self._connect(
            self.anatomy_panel, "structure_color_changed", self._on_structure_color
        )
        self._connect(self.anatomy_panel, "electrode_selected", self._on_electrode_selected)
        self._connect(self.anatomy_panel, "electrode_delete_requested", self._delete_electrode)
        self._connect(self.anatomy_panel, "electrode_lock_toggled", self._lock_electrode)
        self._connect(
            self.anatomy_panel, "electrode_visibility_all", self._set_all_electrodes_visible
        )

        self._connect(self.viewer, "electrode_picked", self._on_electrode_picked)
        self._connect(self.viewer, "electrode_moved", self._on_electrode_moved)
        self._connect(self.viewer, "empty_clicked", self._on_empty_clicked)
        self._connect(self.viewer, "camera_changed", self._on_camera_changed)
        self._connect(self.viewer, "anatomy_picked", self._on_anatomy_picked)
        self._connect(self.anatomy_panel, "structure_selected", self._select_structure)
        self._connect(self.anatomy_panel, "isolate_toggled", self._toggle_isolation)
        self._connect(self.anatomy_panel, "focus_requested", self._focus_structure)
        self._connect(self.mri_view, "point_selected", self._on_mri_point)
        self._connect(self.mri_view, "slice_changed", self._move_mri_slice)
        self._connect(self.mri_view, "plane_toggled", self._show_mri_plane)
        self._connect(self.mri_view, "source_changed", self._refresh_point_label)

        self.history.on_change = self._update_actions

    # -- project management ------------------------------------------------
    def new_project(self) -> None:
        if not self._confirm_discard():
            return
        self._reset_display()
        self.project = create_project("Новый проект")
        self.surfaces.clear()
        self.volumes.clear()
        self.history.clear()
        self.electrode_editor = None
        self.landmark_editor = None
        self.viewer.scene.clear_structures()
        self.viewer.scene.clear_electrodes()
        self.viewer.clear_landmarks()
        self.study_panel.reset_processing_log()
        self.study_panel.update_project_info(self.project)
        self.study_panel.set_buttons_enabled(False)
        self.anatomy_panel.set_structures([])
        self.anatomy_panel.set_electrodes([])
        self.anatomy_panel.set_qc_report(None)
        self._update_actions()
        self.status_label.setText("Создан новый проект")

    def open_project_dialog(self) -> None:
        if not self._confirm_discard():
            return
        path, _ = QFileDialog.getOpenFileName(
            self, "Открыть проект", str(Path.home()), "Проект NeuroMap (*.nm3d)"
        )
        if path:
            target = Path(path)
            self._loading_project = True
            self.status_label.setText(f"Открытие проекта: {target.name}…")
            self._update_actions()
            self._start_display_job("project", target, open_project, target, priority=2)

    def load_project(self, path: Path) -> None:
        if self._loading_project or (self._worker is not None and self._worker.isRunning()):
            return
        try:
            project = open_project(path)
        except Exception as exc:  # noqa: BLE001
            QMessageBox.critical(self, "Ошибка", f"Не удалось открыть проект:\n{exc}")
            return
        self._install_project(project, path)

    def _install_project(self, project: Project, path: Path) -> None:
        self._reset_display()
        self.project = project
        self.electrode_editor = None
        self.landmark_editor = None
        self.surfaces.clear()
        self.volumes.clear()
        self.history.clear()
        self.viewer.scene.clear_structures()
        self.viewer.scene.clear_electrodes()
        self.viewer.clear_landmarks()
        self._reload_surfaces()
        self._load_processing_log()
        self.anatomy_panel.set_qc_report(project.settings.get("qc"))
        self._show_alignment_report()
        self.study_panel.update_project_info(project)
        self.study_panel.set_buttons_enabled(bool(project.study.series))
        self.study_panel.set_series(
            [(s.uid, s.description or s.uid) for s in project.study.series]
        )
        self._refresh_anatomy_panel()
        self._refresh_electrodes()
        self._load_slice_volume()
        self._update_actions()
        self.status_label.setText(f"Проект открыт: {path.name}")

    def save_project(self) -> None:
        if self._loading_project or self.project is None:
            return
        if self.project.path is None:
            self.save_project_as()
            return
        try:
            save_project(self.project)
        except Exception as exc:  # noqa: BLE001
            QMessageBox.critical(self, "Ошибка", f"Не удалось сохранить проект:\n{exc}")
            return
        self.status_label.setText(f"Проект сохранён: {self.project.path}")

    def save_project_as(self) -> None:
        if self._loading_project or self.project is None:
            return
        directory = self.config.last_directory or str(Path.home())
        path, _ = QFileDialog.getSaveFileName(
            self, "Сохранить проект", str(Path(directory) / f"{self.project.name}.nm3d"),
            "Проект NeuroMap (*.nm3d)",
        )
        if not path:
            return
        try:
            save_project(self.project, Path(path))
        except Exception as exc:  # noqa: BLE001
            QMessageBox.critical(self, "Ошибка", f"Не удалось сохранить проект:\n{exc}")
            return
        self.status_label.setText(f"Проект сохранён: {self.project.path}")

    def _confirm_discard(self) -> bool:
        if self._loading_project:
            return False
        if self._worker is not None and self._worker.isRunning():
            QMessageBox.information(self, "Занято", "Дождитесь завершения текущей операции.")
            return False
        if self.project is None:
            return True
        if self.project.path is not None and self.project.path.exists():
            reply = QMessageBox.question(
                self,
                "Сохранить проект?",
                "Сохранить изменения в текущем проекте перед продолжением?",
                QMessageBox.Save | QMessageBox.Discard | QMessageBox.Cancel,
            )
            if reply == QMessageBox.Cancel:
                return False
            if reply == QMessageBox.Save:
                self.save_project()
        return True

    # -- import and processing ---------------------------------------------
    def import_mri(self) -> None:
        if self._loading_project:
            return
        if self._worker is not None and self._worker.isRunning():
            return
        if self.project is None:
            self.new_project()
        dialog = ImportDialog(self)
        if dialog.exec() != ImportDialog.Accepted:
            return
        path = dialog.selected_path()
        if path is None:
            return
        series_uid = dialog.selected_series_uid()

        from ...mri.pipeline import run_import

        cache = self._cache_dir()
        self._run_task(
            "Импорт исследования",
            run_import,
            (str(path), str(cache), series_uid),
            self._on_import_done,
        )

    def _on_import_done(self, result: dict) -> None:
        from ...core.project import SeriesInfo

        info = SeriesInfo.from_dict(result["series"])
        if self.project is None:
            self.project = create_project("Новый проект")
            # The project has to use the directory the data was written to,
            # otherwise the imported volume is lost for the next stage.
            volume = Path(result.get("volume", ""))
            if volume.parent.name:
                self.project.cache_id = volume.parent.name
        if self._combined_model():
            self._clear_segmented_model()
            self.project.settings.pop("segmentation", None)
            self.study_panel.reset_processing_log()
            self._refresh_anatomy_panel()
        existing = [s for s in self.project.study.series if s.uid != info.uid]
        self.project.study.series = [*existing, info]
        self.project.study.active_series_uid = info.uid
        source = self._cache_dir() / "source.nii.gz"
        self.project.source_paths = [str(source)]
        if source.is_file():
            self.project.anatomy_payloads["display/source.nii.gz"] = str(source)
        self._load_slice_volume(preserve_position=False)
        self.study_panel.set_series(
            [(s.uid, s.description or s.uid) for s in self.project.study.series]
        )
        self.study_panel.update_project_info(self.project)
        self.study_panel.set_buttons_enabled(True)
        self.status_label.setText(
            f"Исследование загружено: {info.slice_count} срезов, "
            f"{info.spacing[0]:.2f}×{info.spacing[1]:.2f}×{info.spacing[2]:.2f} мм"
        )

    def run_preprocessing(self) -> None:
        if self.project is None:
            return
        source = self._saved_t1()
        if not source.exists():
            QMessageBox.information(self, "Нет данных", "Сначала импортируйте исследование МРТ.")
            return
        from ...mri.pipeline import run_preprocessing

        self._run_task(
            "Предобработка",
            run_preprocessing,
            (str(source), str(self._cache_dir()), self.config.processing.to_dict()),
            self._on_preprocess_done,
        )

    def _on_preprocess_done(self, result: dict) -> None:
        self.study_panel.set_quality_report(self._format_quality(result.get("quality", {})))
        for record in result.get("records", []):
            self.project.log(
                record.get("stage", "preprocessing"),
                record.get("name", ""),
                parameters=record.get("parameters", {}),
            )
        for warning in result.get("warnings", []):
            self.project.warnings.append(warning)
        self._load_slice_volume()
        self.status_label.setText("Предобработка завершена")

    def _segmentation_metadata(self) -> dict:
        return (self.project.settings.get("segmentation") or {}) if self.project else {}

    def _combined_model(self) -> bool:
        return self._segmentation_metadata().get("algorithm") == COMBINED_MODE

    def _saved_t1(self) -> Path:
        saved = self.project.anatomy_payloads.get(self._segmentation_metadata().get("source"))
        saved = saved or self.project.anatomy_payloads.get("display/source.nii.gz")
        local = self._cache_dir() / "source.nii.gz"
        if saved and Path(saved).is_file():
            return Path(saved)
        return local

    def _load_processing_log(self) -> None:
        enabled = self._combined_model()
        self.study_panel.reset_processing_log(enabled)
        if enabled:
            names = {"recon-all.stdout.log", "charm.log"}
            for key, path in self.project.anatomy_payloads.items():
                if Path(key).name in names and Path(path).is_file():
                    self.study_panel.append_processing_log(f"{key}\n{log_tail(Path(path), 64000)}")

    def _start_display_job(self, kind, key, func, *args, priority=0) -> None:
        job = _DisplayJob(self._display_generation, kind, key, func, args)
        job.signal.finished.connect(self._finish_display_job, Qt.QueuedConnection)
        self._display_pool.start(job, priority)

    @Slot(object)
    def _finish_display_job(self, payload) -> None:
        generation, kind, key, result, error = payload
        if self._shutting_down or generation != self._display_generation:
            return
        if kind == "project":
            self._loading_project = False
            if result is None:
                self._update_actions()
                self.status_label.setText("Ошибка открытия проекта")
                QMessageBox.critical(self, "Ошибка", f"Не удалось открыть проект:\n{error}")
                return
            self._install_project(result, key)
        elif kind == "mri":
            if key != self._slice_revision:
                return
            if result is None:
                self.mri_view.update_volume("МРТ недоступно")
                self.mri_view.setToolTip(error or "")
                return
            self._set_slice_volume(*result)
        elif kind == "surface":
            revision, structure_key = key
            if revision != self._mesh_revision:
                return
            self._pending_surfaces.discard(structure_key)
            if result is None or not result.n_faces:
                self._failed_surfaces.add(structure_key)
                if self._focus_when_loaded == structure_key:
                    self._focus_when_loaded = None
                self.status_label.setText(f"Поверхность недоступна: {structure_key}")
                self.status_label.setToolTip(error or "")
                self._fit_initial_camera()
                return
            self.surfaces[structure_key] = result
            structure = self.project.structure(structure_key)
            if self._display_visibility(structure):
                self._show_surface(structure_key, result, structure)
            if self._focus_when_loaded == structure_key:
                self._focus_structure(structure_key)
            self._fit_initial_camera()
            if self.clip_action.isChecked():
                self._reset_clip_bounds_if_needed()
        elif kind == "volume":
            revision, key = key
            if revision != self._measurement_revision:
                return
            self._pending_measurements.discard(key)
            self._volume_measurements[key] = result
            if self._selection == key:
                self._update_structure_details()

    def _fit_initial_camera(self):
        if self._initial_camera and not self._pending_surfaces:
            if self.viewer.scene.structure_actors:
                self.viewer.reset_camera()
                self._initial_camera = False

    def _invalidate_measurements(self):
        self._measurement_revision += 1
        self._pending_measurements.clear()
        self._volume_measurements.clear()

    def _reset_display(self) -> None:
        self._display_generation += 1
        self._display_pool.clear()
        self._pending_surfaces.clear()
        self._failed_surfaces.clear()
        self._invalidate_measurements()
        self._display_defaults.clear()
        self._display_paths.clear()
        self._selection = None
        self._focus_when_loaded = None
        self._initial_camera = False
        self._isolation = None
        self.anatomy_panel.isolate_button.setChecked(False)
        self.anatomy_panel.search.clear()
        self.viewer.scene.select_structure(None)
        self.viewer.scene.set_clip()
        self.clip_action.setChecked(False)
        for check in self.slice_checks.values():
            check.setChecked(False)
        self.viewer.slices.set_overlay(None)
        self._saved_slice_positions.clear()
        self._point = None
        self._point_structure = None
        self.viewer.scene.mark_point(None)
        self.mri_view.crosshair = None
        self.volumes.clear()
        self.mri_view.update_volume()
        self.viewer.render()

    def _load_slice_volume(self, preserve_position=True) -> None:
        """Prefer the original T1 and fall back to the working MRI for older projects."""
        original = self._saved_t1()
        candidates = [original, self._cache_dir() / "preprocessed.nii.gz"]
        candidates.extend(
            Path(path) for path in self.project.source_paths if Path(path).suffix in {".nii", ".gz"}
        )
        candidates = list(dict.fromkeys(path for path in candidates if path.is_file()))
        old_overlay = self.viewer.slices.overlay
        if preserve_position and old_overlay:
            self._saved_slice_positions = {
                plane: self.viewer.slices.position(plane) for plane in PLANE_AXES
            }
        elif not preserve_position:
            self._saved_slice_positions = {}
            self._point = None
            self._point_structure = None
        self.volumes.pop("slice_source", None)
        self.viewer.slices.set_overlay(None)
        self._display_paths = volume_paths(self.project, self._cache_dir())
        available = candidates or self._display_paths
        self.mri_view.update_volume("Подготовка срезов…" if available else "МРТ недоступно")
        self._slice_revision += 1
        if available:
            self._start_display_job("mri", self._slice_revision, prepare_mri, candidates,
                                    self._display_paths.copy(), tuple(self.project.structures),
                                    priority=1)
        self._refresh_display()

    def _set_slice_volume(self, image, overlay) -> None:
        if image is not None:
            self.volumes["slice_source"] = image
        if add_charm_tissues(self.project, overlay.charm_labels):
            overlay.structures = tuple(self.project.structures)
            self._refresh_anatomy_panel()
        self.viewer.slices.set_overlay(overlay)
        for plane, position in self._saved_slice_positions.items():
            self.viewer.slices.set_position(plane, position)
        self._saved_slice_positions = {}
        for plane, check in self.slice_checks.items():
            self.viewer.slices.set_plane(plane, check.isChecked() and not self.clip_action.isChecked())
        self.mri_view.update_volume()
        if self.clip_action.isChecked():
            for check in self.slice_checks.values():
                check.setEnabled(False)
        warnings = list(overlay.errors)
        if not overlay.has_mri:
            warnings.insert(0, "Исходное МРТ недоступно. Показана карта сегментации.")
        self.mri_view.setToolTip("\n".join(warnings))
        self._reset_clip_bounds_if_needed()
        self._refresh_display()

    def _refresh_slice_sliders(self) -> None:
        self.mri_view.update_volume()

    def _format_quality(self, quality: dict) -> str:
        lines = []
        for check in quality.get("checks", []):
            marker = {"ok": "✓", "warning": "!", "error": "✗"}.get(check.get("status"), "•")
            lines.append(f"{marker} {check.get('name')}: {check.get('message')}")
        return "\n".join(lines)

    def run_segmentation(self) -> None:
        if self.project is None:
            return
        if self._worker is not None and self._worker.isRunning():
            return
        settings = self.config.processing.to_dict()
        combined = settings.get("skull_mode") == COMBINED_MODE
        original = self._saved_t1()
        source = original if combined else self._cache_dir() / "preprocessed.nii.gz"
        if not source.exists():
            source = original
        if not source.exists():
            QMessageBox.information(self, "Нет данных", "Сначала импортируйте исследование МРТ.")
            return
        from ...mri.pipeline import run_segmentation

        # The backend of the automatic mode is checked before the run: the
        # absence of SynthStrip is reported and the user can choose the legacy
        # method explicitly.  The mode is never replaced silently.
        if (settings.get("skull_mode") not in FULL_HEAD_MODES
                and settings.get("brain_extraction_mode", "automatic") == "automatic"):
            from ...segmentation.synthstrip import detect_synthstrip

            info = detect_synthstrip()
            if not info.available:
                answer = QMessageBox.question(
                    self,
                    "SynthStrip недоступен",
                    "Автоматическое выделение мозга требует backend SynthStrip "
                    "(FreeSurfer), который не найден в системе.\n\n"
                    f"{info.message}\n\n"
                    "Использовать классический метод (Legacy)?",
                    QMessageBox.Yes | QMessageBox.No,
                    QMessageBox.No,
                )
                if answer != QMessageBox.Yes:
                    return
                settings["brain_extraction_mode"] = "legacy"
                self.project.log(
                    "segmentation",
                    "Выбран классический метод выделения мозга (Legacy)",
                    parameters={"reason": info.message},
                )

        self._run_task(
            "Сегментация",
            partial(
                run_segmentation,
                study=self.project.study,
                source_path=str(original) if original.is_file() else None,
            ),
            (str(source), str(self._cache_dir()), settings),
            self._on_segmentation_done,
            show_log=combined,
        )

    def _on_segmentation_done(self, result: dict) -> None:
        error = result.get("error")
        if error:
            # The backend was missing: the user is told and the fallback is
            # offered.  Nothing is segmented silently with another algorithm.
            if result.get("algorithm") == COMBINED_MODE:
                self.study_panel.append_processing_log(error)
                hint = "Подробности доступны в журнале обработки."
            elif result.get("available_skull_modes"):
                hint = "В настройках сегментации головы можно выбрать встроенный метод."
            elif result.get("available_regions_modes"):
                hint = (
                    "Выберите геометрическую сегментацию участков мозга в "
                    "настройках или установите SynthSeg."
                )
            else:
                hint = "Выберите режим Legacy в настройках, чтобы продолжить."
            QMessageBox.warning(
                self,
                "Сегментация не выполнена",
                f"{error}\n\n{hint}",
            )
            self.status_label.setText("Сегментация не выполнена")
            return

        metadata = result.get("segmentation") or {}
        combined = metadata.get("algorithm") == COMBINED_MODE
        whole_charm = metadata.get("algorithm") in {"charm", COMBINED_MODE}
        previous = self.project.settings.get("segmentation") or {}
        previous_charm = previous.get("algorithm") in {"charm", COMBINED_MODE}
        masks = result.get("masks", {})
        if previous.get("algorithm") == COMBINED_MODE and not combined:
            from shutil import copyfile

            original = self._saved_t1()
            target = self._cache_dir() / "source.nii.gz"
            if original != target and original.is_file():
                copyfile(original, target)
        if whole_charm or previous_charm:
            self._clear_segmented_model()
        self._invalidate_measurements()
        for key, path in masks.items():
            self.project.register_volume(key, path)

        for data in result.get("structures", []):
            structure = Structure.from_dict(data)
            self.project.add_structure(structure)
            if not whole_charm and structure.key in {"csf", "skull"}:
                key = structure.key
                mask_path = masks.get(key)
                if mask_path:
                    self.project.register_volume(key, mask_path)
                else:
                    self.project._volume_payloads.pop(key, None)
                self.project._mesh_payloads.pop(key, None)
                self.surfaces.pop(key, None)
                self.viewer.remove_surface(key)
                self._mesh_revision += 1
                self._pending_surfaces.clear()
                self._failed_surfaces.clear()
        self.project.warnings.extend(result.get("warnings", []))
        if metadata:
            self.project.settings["segmentation"] = metadata
        if combined:
            self.project.anatomy_payloads.update(result["anatomy_payloads"])
            for key, path in result["meshes"].items():
                self.project.register_mesh(key, path)
            self._reload_surfaces()
            self._show_alignment_report()
        self.project.settings["qc"] = result.get("qc")
        self.anatomy_panel.set_qc_report(result.get("qc"))
        self._refresh_anatomy_panel()
        self._load_slice_volume()
        if not combined and previous.get("algorithm") == COMBINED_MODE:
            self.study_panel.reset_processing_log()
        self.status_label.setText("Сегментация завершена")

    def _clear_segmented_model(self) -> None:
        self.project.structures.clear()
        self.project._volume_payloads.clear()
        self.project._mesh_payloads.clear()
        source = self.project.anatomy_payloads.get("display/source.nii.gz")
        self.project.anatomy_payloads.clear()
        if source:
            self.project.anatomy_payloads["display/source.nii.gz"] = source
        self._mesh_revision += 1
        self._pending_surfaces.clear()
        self._failed_surfaces.clear()
        self._invalidate_measurements()
        self._display_defaults.clear()
        self._focus_when_loaded = None
        self.anatomy_panel.isolate_button.setChecked(False)
        for key in self.surfaces:
            self.viewer.remove_surface(key)
        self.surfaces.clear()

    def _show_alignment_report(self) -> None:
        alignment = self._segmentation_metadata().get("alignment")
        if not alignment:
            return
        cortex = alignment["cortex_in_charm_brain_or_csf_fraction"]
        fem = alignment["fem"]
        self.study_panel.set_quality_report(
            f"Кора FreeSurfer в тканях мозга и ликворе CHARM: {cortex:.1%}\n"
            f"FEM: {fem['tetrahedra']:,} тетраэдров, "
            f"{fem['vertices_in_t1_fraction']:.1%} узлов в поле T1.\n"
            + "\n".join(self.project.warnings)
        )

    def review_segmentation(self) -> None:
        """Show the masks on the MRI and let the user correct the boundary."""
        if self.project is None:
            return
        source = self._cache_dir() / "preprocessed.nii.gz"
        if not source.exists():
            source = self._saved_t1()
        if self._combined_model():
            source = self._saved_t1()
        if not source.exists():
            QMessageBox.information(self, "Нет данных", "Сначала импортируйте исследование МРТ.")
            return

        import SimpleITK as sitk

        from ...segmentation.neck import analyze_neck, apply_cut
        from ..dialogs.segmentation_review_dialog import SegmentationReviewDialog

        image = sitk.ReadImage(str(source))
        masks: dict[str, object] = {}
        mask_dir = self._cache_dir() / "masks"
        combined = self._combined_model()
        for key in ("skin", "skull", "brain", "gray_matter", "white_matter",
                    "cerebellum", "brainstem", "spinal_cord", "csf"):
            if combined:
                saved = self.project._volume_payloads.get(key)
                if not saved:
                    continue
                path = Path(saved)
            else:
                path = mask_dir / f"{key}.nii.gz"
            if not path.exists():
                continue
            try:
                masks[key] = sitk.ReadImage(str(path))
            except RuntimeError:  # pragma: no cover - corrupted cache
                continue

        brain = masks.get("brain")
        cut_position = None
        cut_range = None
        direction = np.array([0.0, 0.0, 1.0])
        whole_charm = self._segmentation_metadata().get("algorithm") in {"charm", COMBINED_MODE}
        if brain is not None and not whole_charm:
            analysis = analyze_neck(brain, image)
            if analysis.cut_position_mm is not None:
                cut_position = analysis.cut_position_mm
                direction = np.asarray(analysis.direction, dtype=float)
                cut_range = (
                    cut_position - 60.0,
                    cut_position + 60.0,
                )

        dialog = SegmentationReviewDialog(
            image,
            masks,
            self,
            cut_position_mm=cut_position,
            cut_range_mm=cut_range,
        )
        dialog.exec()
        chosen = dialog.accepted_cut_mm
        if chosen is None or brain is None or cut_position is None:
            return
        if abs(chosen - cut_position) < 1e-6:
            return

        # The manual correction is applied to the brain mask and written into
        # the history of the project.
        corrected, removed = apply_cut(brain, image, direction, chosen)
        target = mask_dir / "brain.nii.gz"
        sitk.WriteImage(corrected, str(target), True)
        masks["brain"] = corrected
        self.project.register_volume("brain", target)
        self._invalidate_measurements()
        self._load_slice_volume()

        self.project.history.append(
            {
                "action": "brain_mask_correction",
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "previous_cut_mm": cut_position,
                "new_cut_mm": chosen,
                "removed_mm3": removed,
            }
        )
        self.project.log(
            "segmentation",
            "Ручная коррекция нижней границы маски головного мозга",
            parameters={
                "previous_cut_mm": cut_position,
                "new_cut_mm": chosen,
                "removed_mm3": removed,
            },
        )
        self.status_label.setText(
            f"Граница маски мозга изменена на {chosen:.1f} мм "
            f"(удалено {removed / 1000:.0f} см³)"
        )



    def run_reconstruction(self) -> None:
        if self.project is None:
            return
        source = self._cache_dir() / "preprocessed.nii.gz"
        if not source.exists():
            source = self._saved_t1()
        if self._combined_model():
            source = self._saved_t1()
        if not source.exists():
            QMessageBox.information(self, "Нет данных", "Сначала импортируйте исследование МРТ.")
            return
        # The surfaces are built from the masks of the segmentation stage.  When
        # they are missing the run would finish without a single surface, which
        # looks like a failure of the button.
        output = self._cache_dir()
        if self._combined_model():
            skull = self.project._volume_payloads.get("skull")
            if not skull:
                QMessageBox.information(self, "Нет масок", "В проекте отсутствует карта черепа CHARM.")
                return
            output = Path(skull).parent.parent
        masks = output / "masks"
        if not masks.is_dir() or not any(masks.glob("*.nii.gz")):
            QMessageBox.information(
                self,
                "Нет масок",
                "Сначала выполните сегментацию: трёхмерная реконструкция строится "
                "по маскам анатомических структур.",
            )
            return
        from ...mri.pipeline import run_reconstruction

        self._run_task(
            "Трёхмерная реконструкция",
            run_reconstruction,
            (str(source), str(output), self.config.processing.to_dict()),
            self._on_reconstruction_done,
        )

    def _on_reconstruction_done(self, result: dict) -> None:
        meshes = result.get("meshes", {})
        for key, path in meshes.items():
            self.project.register_mesh(key, path)
            self.surfaces.pop(key, None)
            self.viewer.remove_surface(key)
        self._reload_surfaces()
        self._refresh_anatomy_panel()
        self.project.warnings.extend(result.get("warnings", []))
        if not meshes:
            message = "Реконструкция завершена, но ни одной поверхности построить не удалось"
            self.project.warnings.append(message)
        else:
            message = f"Реконструкция завершена: построено {len(meshes)} поверхностей"
        self.status_label.setText(message)

    def _reload_surfaces(self) -> None:
        """Queue visible geometry on open. Hidden layers are loaded on demand."""
        if self.project is None:
            return
        self._mesh_revision += 1
        self._pending_surfaces.clear()
        self._failed_surfaces.clear()
        self._display_paths = volume_paths(self.project, self._cache_dir())
        self._initial_camera = not self.viewer.scene.structure_actors
        self._refresh_surface_visibility()
        # The existing electrode and landmark tools also use the skin mesh
        # while it is hidden.
        if "skin" in self.project._mesh_payloads:
            self._request_surface("skin")

    def _request_surface(self, key: str) -> None:
        if key in self.surfaces or key in self._pending_surfaces or key in self._failed_surfaces:
            return
        structure = self.project.structure(key)
        mesh_key = (structure.mesh_key if structure else None) or key
        mesh = self.project._mesh_payloads.get(mesh_key)
        mask = self._display_paths.get(structure.mask_key) if structure else None
        if mesh is None and (mask is None or structure.status == "unavailable"):
            return
        label = structure.label_value if structure else None
        self._pending_surfaces.add(key)
        self._start_display_job("surface", (self._mesh_revision, key), load_surface,
                                mesh, mask, label, key)

    def _show_surface(self, key, surface, structure):
        actors = self.viewer.scene.structure_actors
        if key not in actors:
            first = not actors
            self.viewer.add_surface(
                key, surface, color=structure.color if structure else surface.color,
                opacity=structure.opacity if structure else surface.opacity,
            )
            if first and self._initial_camera:
                self.viewer.scene.reset_camera()
                self._update_zoom_label()
        else:
            self.viewer.set_surface_visibility(key, True)

    def _display_visibility(self, structure):
        if structure is None:
            return self._isolation is None
        if self._isolation:
            return structure.key == self._isolation
        return structure.visible

    def _refresh_surface_visibility(self) -> None:
        if self.project is None:
            return
        # A vintage project may contain meshes with no corresponding tree item.
        by_mesh = {s.mesh_key or s.key for s in self.project.structures}
        for key in self.project._mesh_payloads.keys() - by_mesh:
            if self._isolation is None:
                self._set_visible_surface(key, None, True)
            else:
                self.viewer.set_surface_visibility(key, False)
        for structure in self.project.structures:
            self._set_visible_surface(structure.key, structure, self._display_visibility(structure))

    def _set_visible_surface(self, key, structure, visible):
        if not visible:
            self.viewer.set_surface_visibility(key, False)
        elif key in self.surfaces:
            self._show_surface(key, self.surfaces[key], structure)
        elif key not in self.viewer.scene.structure_actors:
            self._request_surface(key)
        else:
            self.viewer.set_surface_visibility(key, True)

    # -- landmarks and coordinate system -----------------------------------
    def edit_landmarks(self) -> None:
        if self.project is None:
            QMessageBox.information(self, "Нет проекта", "Создайте или откройте проект.")
            return
        if not self.surfaces.get("skin"):
            QMessageBox.information(
                self, "Нет модели", "Сначала выполните трёхмерную реконструкцию."
            )
            return
        dialog = LandmarkDialog(self.project, self)
        if dialog.exec() != LandmarkDialog.Accepted:
            return
        if dialog.auto_detect_requested:
            self._auto_detect_landmarks()
            return
        positions = dialog.positions()
        editor = self._ensure_landmark_editor()
        for name, position in positions.items():
            editor.set_landmark(name, position, source="manual")
        self._rebuild_coordinate_system()

    def _auto_detect_landmarks(self) -> None:
        surface = self.surfaces.get("skin")
        if surface is None:
            return
        editor = self._ensure_landmark_editor()
        editor.auto_detect(surface, self.project.coordinate_system)
        self._rebuild_coordinate_system()
        self.status_label.setText("Ориентиры определены автоматически - проверьте их в 3D виде")

    def _rebuild_coordinate_system(self) -> None:
        editor = self._ensure_landmark_editor()
        try:
            system = editor.build_coordinate_system()
        except ValueError as exc:
            QMessageBox.warning(self, "Система координат", str(exc))
            return
        self.project.coordinate_system = system
        self.study_panel.update_project_info(self.project)
        for name, landmark in self.project.landmarks.items():
            self.viewer.add_landmark(name, landmark.position)
        self.status_label.setText("Система координат построена")

    # -- electrodes ----------------------------------------------------------
    def place_electrodes(self) -> None:
        if self.project is None:
            return
        surface = self.surfaces.get("skin")
        if surface is None:
            QMessageBox.information(
                self, "Нет модели", "Сначала выполните трёхмерную реконструкцию."
            )
            return

        method = self.config.processing.placement_method
        missing = missing_landmarks(self.project.landmarks, method)
        if missing:
            # The landmarks are estimated automatically; the user is asked to
            # verify them afterwards.
            self._auto_detect_landmarks()
            missing = missing_landmarks(self.project.landmarks, method)
        if missing:
            names = ", ".join(LANDMARK_LABELS.get(name, name) for name in missing)
            QMessageBox.warning(
                self,
                "Не хватает ориентиров",
                f"Для размещения электродов нужны ориентиры: {names}.\n\n"
                "Задайте их вручную: меню «Ориентиры» → «Задать вручную».",
            )
            return
        if self.project.coordinate_system is None:
            self._rebuild_coordinate_system()
        if self.project.coordinate_system is None:
            return

        system_name = self.config.processing.electrode_system
        system = get_system(system_name)
        before = self.history.capture()
        try:
            result = place_electrodes(
                system,
                self.project.landmarks,
                self.project.coordinate_system,
                surface=surface,
                method=method,
                surface_offset_mm=self.config.processing.surface_offset_mm,
                project=self.config.processing.project_onto_surface,
            )
        except Exception as exc:  # noqa: BLE001
            QMessageBox.critical(self, "Ошибка размещения", str(exc))
            return

        self.project.electrode_system = system_name
        self.project.electrodes = result.electrodes
        # The placement is undoable: Cmd+Z restores the previous electrodes and
        # keeps the landmarks.
        self.history.commit("Размещение электродов", before)
        self.project.log(
            "electrodes",
            "Размещение электродов",
            parameters={
                "system": system_name,
                "method": result.method,
                "rms_mm": result.template_rms_mm,
                "scale": result.scale,
            },
        )
        for warning in result.warnings:
            self.project.warnings.append(warning)

        self._warn_about_automatic_landmarks()
        self._refresh_electrodes()
        self.status_label.setText(
            f"Размещено {len(result.electrodes)} электродов (система {system_name})"
        )
        self._validate_electrodes()
        self._report_placement_deviation(surface, system)

    def _warn_about_automatic_landmarks(self) -> None:
        """Warn the user when the placement relies on automatically found landmarks."""
        if self.project is None:
            return
        automatic = [
            name
            for name, landmark in self.project.landmarks.items()
            if landmark.source == "auto"
        ]
        if not automatic:
            return
        message = (
            "Ориентиры определены автоматически ("
            + ", ".join(sorted(automatic))
            + "). Их положение следует проверить и скорректировать вручную: "
            "точность размещения электродов определяется прежде всего назионом "
            "и преаурикулярными точками."
        )
        self.project.warnings.append(message)
        self.status_label.setText(message)

    def _report_placement_deviation(self, surface, system) -> None:
        """Compare the two placement methods and report the deviation.

        The two methods are independent of each other; a large deviation means
        that the landmarks or the surface do not fit together well.
        """
        if self.project is None or self.project.coordinate_system is None:
            return
        try:
            deviations = compare_methods(
                self.project.landmarks,
                self.project.coordinate_system,
                surface,
                system.all_names(),
            )
        except Exception:  # noqa: BLE001 - the report is optional
            return
        if not deviations:
            return
        values = list(deviations.values())
        worst = max(values)
        average = sum(values) / len(values)
        marker = "!" if worst > 15.0 else "✓"
        self._append_quality_line(
            f"{marker} Расхождение методов размещения: в среднем {average:.1f} мм, "
            f"максимум {worst:.1f} мм ({len(values)} электродов)"
        )
        if worst > 15.0:
            self.project.warnings.append(
                f"Расхождение между методами размещения достигает {worst:.1f} мм - "
                "проверьте положение ориентиров"
            )

    def _append_quality_line(self, line: str) -> None:
        """Add a line to the quality control report."""
        current = self.study_panel.qc_text.toPlainText()
        self.study_panel.set_quality_report(
            f"{current}\n{line}" if current else line
        )

    def _validate_electrodes(self) -> None:
        if self.project is None:
            return
        surface = self.surfaces.get("skin")
        system = get_system(self.project.electrode_system)
        report = validate_electrodes(
            self.project.electrodes,
            surface=surface,
            coordinate_system=self.project.coordinate_system,
            system_names=system.all_names(),
        )
        if report.issues:
            self.status_label.setText(
                f"Проверка электродов: {len(report.errors)} ошибок, {len(report.warnings)} предупреждений"
            )

    def _on_electrode_selected(self, name: str) -> None:
        self.viewer.scene.set_electrode_visible(name, True)
        self.viewer.set_selected_electrode(name)
        self.viewer.render()
        electrode = self.project.electrode(name) if self.project else None
        if electrode is not None:
            self.status_label.setText(
                f"{electrode.name}: X={electrode.position[0]:.1f} "
                f"Y={electrode.position[1]:.1f} Z={electrode.position[2]:.1f} мм "
                f"({electrode.hemisphere}, {electrode.source})"
            )

    def _on_empty_clicked(self) -> None:
        """Remove the highlight when the user clicks on the empty space."""
        self.viewer.set_selected_electrode(None)

    def _on_electrode_picked(self, name: str) -> None:
        self.anatomy_panel.select_electrode(name)
        self._on_electrode_selected(name)

    def _on_electrode_moved(self, name: str, position) -> None:
        editor = self._ensure_editors()
        try:
            editor.move_to_point(name, position)
        except PermissionError:
            return
        except Exception:  # noqa: BLE001
            return
        electrode = self.project.electrode(name)
        if electrode is not None:
            self.viewer.update_electrode(electrode)
            self.anatomy_panel.update_electrode(electrode)

    def _delete_electrode(self, name: str) -> None:
        editor = self._ensure_editors()
        try:
            editor.remove_electrode(name)
        except PermissionError:
            QMessageBox.information(self, "Электрод заблокирован", f"Электрод {name} заблокирован.")
            return
        self.viewer.scene.remove_electrode(name)
        self.viewer.render()
        self._refresh_electrodes()

    def _lock_electrode(self, name: str, locked: bool) -> None:
        editor = self._ensure_editors()
        editor.set_locked(name, locked)

    def _set_all_electrodes_visible(self, visible: bool) -> None:
        if self.project is None:
            return
        for electrode in self.project.electrodes:
            self.viewer.set_electrode_visible(electrode.name, visible)
        self.viewer.render()

    def _toggle_edit_electrodes(self, enabled: bool) -> None:
        self.viewer.set_edit_electrodes(enabled)
        self.status_label.setText(
            "Режим перемещения электродов включён" if enabled else "Режим перемещения выключен"
        )

    # -- layers ---------------------------------------------------------------
    def _apply_layer_preset(self, index: int) -> None:
        key = self.layer_combo.itemData(index)
        self.layer_combo.setCurrentIndex(0)
        if self.project is None or not key:
            return
        self.anatomy_panel.isolate_button.setChecked(False)
        outer = {StructureKind.SKIN, StructureKind.SKULL, StructureKind.DURA,
                 StructureKind.ARACHNOID, StructureKind.PIA, StructureKind.CSF}
        algorithm = self._segmentation_metadata().get("algorithm", "")
        for structure in self.project.structures:
            default_visible, default_opacity, default_color = self._display_defaults[structure.key]
            group = group_path(structure, source_name(structure, algorithm))[0]
            structure.opacity = default_opacity
            if key == "reset":
                structure.visible = default_visible
                if structure.color != default_color:
                    self._on_structure_color(structure.key, default_color)
            elif key == "head":
                structure.visible = structure.key in {"skin", "skull", "gray_matter", "white_matter", "csf"}
                structure.visible |= structure.kind in {StructureKind.CEREBELLUM, StructureKind.BRAINSTEM}
            elif key == "skull":
                structure.visible = structure.kind == StructureKind.SKULL
            elif key == "brain":
                structure.visible = structure.kind not in outer | {
                    StructureKind.ANATOMICAL_REGION, StructureKind.CORTICAL_SURFACE, StructureKind.SPINAL_CORD
                }
            elif key == "cortex":
                structure.visible = group.startswith("Кора") and structure.label_value is not None
            elif key == "deep":
                structure.visible = group == "Глубокие структуры мозга"
            elif key == "transparent":
                structure.visible = default_visible or structure.key in {"skin", "skull", "gray_matter"}
                if structure.kind == StructureKind.SKIN:
                    structure.opacity = 0.18
                elif structure.kind == StructureKind.SKULL:
                    structure.opacity = 0.28
            self.viewer.set_surface_opacity(structure.key, structure.opacity)
        self.anatomy_panel.set_visibility()
        self._refresh_surface_visibility()
        self._refresh_slice_overlays()
        self._update_structure_details()

    def _on_view_mode_changed(self, index: int) -> None:
        mode = self.view_mode_combo.itemData(index)
        if not self.viewer.isHidden() and not self.mri_view.isHidden():
            self._split_sizes = self.splitter.sizes()
        self.viewer.setVisible(mode != "mri")
        self.mri_view.setVisible(mode != "3d")
        if mode == "joint":
            self.splitter.setSizes(self._split_sizes)
        self.clip_controls.setVisible(mode != "mri" and self.clip_action.isChecked())
        self.reset_view_action.setEnabled(mode != "mri")

    def _select_structure(self, key: str | None) -> None:
        self._selection = key
        self.viewer.scene.select_structure(key)
        if self._isolation and key and key != self._isolation:
            self._isolation = key
            self._refresh_surface_visibility()
            self._refresh_slice_overlays()
        self._update_structure_details()
        self.viewer.render()

    def _update_structure_details(self) -> None:
        structure = self.project.structure(self._selection) if self.project and self._selection else None
        if structure is None:
            self.anatomy_panel.details.clear()
            return
        algorithm = self._segmentation_metadata().get("algorithm", "")
        source = source_name(structure, algorithm)
        details = [source]
        labels = structure_label_values(structure, source)
        if labels:
            prefix = "метки" if len(labels) > 1 else "метка"
            details.append(f"{prefix} " + ", ".join(str(label) for label in labels))
        side = hemisphere(structure)
        if side:
            details.append(side.lower())
        payload = native_volume_source(structure, self._display_paths, self.project.anatomy_payloads)
        if payload and payload[2]:
            if structure.key in self._volume_measurements:
                volume = self._volume_measurements[structure.key]
                if volume is not None:
                    details.append(f"{volume / 1000:.2f} см³")
            elif structure.key not in self._pending_measurements:
                self._pending_measurements.add(structure.key)
                self._start_display_job("volume", (self._measurement_revision, structure.key),
                                        measure_volume, *payload, priority=1)
        self.anatomy_panel.details.setText(structure.label + "\n" + " · ".join(details))

    def _toggle_isolation(self, enabled: bool) -> None:
        if enabled and self._selection is None:
            self.anatomy_panel.isolate_button.setChecked(False)
            return
        self._isolation = self._selection if enabled else None
        self.anatomy_panel.isolate_button.setText("Выйти из изоляции" if enabled else "Изолировать")
        self.anatomy_panel.isolate_button.setEnabled(enabled or self._selection is not None)
        self._refresh_surface_visibility()
        self._refresh_slice_overlays()

    def _focus_structure(self, key: str) -> None:
        if key not in self.viewer.scene.structure_actors:
            self._request_surface(key)
            if key in self._pending_surfaces:
                self._focus_when_loaded = key
                return
            if key not in self.surfaces:
                self.status_label.setText("Для структуры нет 3D-поверхности")
                return
            self._show_surface(key, self.surfaces[key], self.project.structure(key))
        structure = self.project.structure(key) if self.project else None
        if structure is not None and not self._display_visibility(structure):
            self._on_structure_visibility(key, True)
            self.anatomy_panel.set_visibility()
        self._focus_when_loaded = None
        self._initial_camera = False
        if self.view_mode_combo.currentData() == "mri":
            self.view_mode_combo.setCurrentIndex(self.view_mode_combo.findData("joint"))
        self.viewer.scene.focus_structure(key)
        self.viewer.render()

    def _on_structure_visibility(self, key: str, visible: bool) -> None:
        structure = self.project.structure(key) if self.project else None
        if structure is None:
            return
        structure.visible = visible
        self._set_visible_surface(key, structure, self._display_visibility(structure))
        self._refresh_slice_overlays()

    def _on_structure_opacity(self, key: str, opacity: float) -> None:
        structure = self.project.structure(key) if self.project else None
        if structure is not None:
            structure.opacity = opacity
            self.viewer.set_surface_opacity(key, opacity)
            self._refresh_slice_overlays()

    def _on_structure_color(self, key: str, color) -> None:
        structure = self.project.structure(key) if self.project else None
        if structure is not None:
            structure.color = tuple(float(c) for c in color)
            self.viewer.set_surface_color(key, color)
            self.anatomy_panel.refresh_structure_color(key, color)
            self._refresh_slice_overlays()

    def _refresh_slice_overlays(self) -> None:
        self._refresh_timer.start(0)

    def _refresh_display(self) -> None:
        self.viewer.slices.refresh_overlays()
        self.mri_view.crosshair = (
            self.viewer.slices.point_index(self._point) if self._point is not None else None
        )
        self.viewer.scene.mark_point(self._point)
        self.mri_view.refresh()
        self._refresh_point_label()
        self._update_clip()
        self.viewer.render()

    # -- MRI and physical point selection ----------------------------------

    def _show_mri_plane(self, plane: str, visible: bool) -> None:
        self.viewer.slices.set_plane(plane, visible and not self.clip_action.isChecked())
        self.viewer.render()

    def _move_mri_slice(self, plane: str, index: int) -> None:
        overlay = self.viewer.slices.overlay
        if overlay is None:
            return
        axis = PLANE_AXES[plane]
        origin, spacing = overlay.reference.GetOrigin(), overlay.reference.GetSpacing()
        position = origin[axis] + index * spacing[axis]
        self.viewer.slices.set_position(plane, position)
        if self._point is not None:
            point = list(self._point)
            point[axis] = position
            self._set_point(point)
        else:
            self.mri_view.refresh()
            self.viewer.render()

    def _on_slice_moved(self, plane: str, value: int) -> None:
        """Show a plane in the 3D scene at a normalized position."""
        low, high = self.viewer.slices.range(plane)
        self.viewer.slices.set_position(plane, low + (high - low) * (value + 1000) / 2000)
        self.slice_checks[plane].setChecked(True)
        self._refresh_display()

    def _set_point(self, point) -> None:
        self._point_structure = None
        self._point = tuple(float(v) for v in point)
        for plane, axis in PLANE_AXES.items():
            low, high = self.viewer.slices.range(plane)
            if not np.isclose(self.viewer.slices.position(plane), np.clip(self._point[axis], low, high)):
                self.viewer.slices.set_position(plane, self._point[axis])
        self._refresh_display()

    def _structure_at_point(self, source=None):
        index = self.viewer.slices.point_index(self._point) if self._point is not None else None
        overlay = self.viewer.slices.overlay
        if index is not None and overlay is not None:
            return overlay.label_at(index, source)
        return None

    def _refresh_point_label(self) -> None:
        self.point_label.setVisible(self._point is not None)
        if self._point is None:
            return
        x, y, z = self._point
        structure = self._structure_at_point(self.mri_view.source.currentData())
        if not structure and self._point_structure and self.project:
            structure = self.project.structure(self._point_structure)
        name = f" · {structure.label}" if structure else ""
        text = f"LPS ({x:.1f}, {y:.1f}, {z:.1f}) мм{name}"
        self.point_label.setText(text)
        self.point_label.setToolTip(text)

    def _on_mri_point(self, point) -> None:
        self._set_point(point)
        structure = self._structure_at_point(self.mri_view.source.currentData())
        if structure:
            self.anatomy_panel.select_structure(structure.key)

    def _on_anatomy_picked(self, key: str, point) -> None:
        self._set_point(point)
        section_structure = self._structure_at_point() if not key else None
        picked_key = key or (section_structure.key if section_structure else None)
        if picked_key:
            self._point_structure = picked_key
            self._refresh_point_label()
            self.anatomy_panel.select_structure(picked_key)
        if self.view_mode_combo.currentData() == "3d" and self.viewer.slices.overlay is not None:
            self.view_mode_combo.setCurrentIndex(self.view_mode_combo.findData("joint"))

    # -- interactive clipping ----------------------------------------------

    def _on_clip_toggled(self, checked: bool) -> None:
        if checked and self.view_mode_combo.currentData() == "mri":
            self.view_mode_combo.setCurrentIndex(self.view_mode_combo.findData("joint"))
        self.clip_controls.setVisible(checked and self.view_mode_combo.currentData() != "mri")
        for plane, checkbox in self.slice_checks.items():
            checkbox.setEnabled(not checked and self.viewer.slices.overlay is not None)
            self._show_mri_plane(plane, checkbox.isChecked())
        self._reset_clip_bounds_if_needed()
        self._update_clip()

    def _clip_grid(self):
        plane = self.clip_direction.currentData()
        axis = PLANE_AXES[plane]
        overlay = self.viewer.slices.overlay
        if overlay is not None:
            image = overlay.reference
            return image.GetOrigin()[axis], image.GetSpacing()[axis], image.GetSize()[axis]
        bounds = [actor.GetBounds() for actor in self.viewer.scene.structure_actors.values()]
        if not bounds:
            return 0.0, 1.0, 0
        low = min(bound[axis * 2] for bound in bounds)
        high = max(bound[axis * 2 + 1] for bound in bounds)
        return low, max((high - low) / 1000, 1e-6), 1001

    def _reset_clip_bounds_if_needed(self) -> None:
        grid = self._clip_grid()
        if getattr(self, "_clip_grid_state", None) != grid:
            current_grid = getattr(self, "_clip_grid_state", None)
            old_position = (current_grid[0] + self.clip_slider.value() * current_grid[1]
                            if current_grid and current_grid[2] else None)
            self._configure_clip_slider(grid, old_position)

    def _reset_clip(self) -> None:
        self._configure_clip_slider(self._clip_grid())

    def _configure_clip_slider(self, grid, position=None):
        self._clip_grid_state = grid
        origin, spacing, count = grid
        self.clip_slider.blockSignals(True)
        self.clip_slider.setRange(0, max(0, count - 1))
        self.clip_slider.setEnabled(count > 1)
        self.clip_slider.setValue((count - 1) // 2 if position is None else round((position - origin) / spacing))
        self.clip_slider.blockSignals(False)
        self._update_clip()

    def _move_clip(self, index: int) -> None:
        if self.clip_action.isChecked() and self.viewer.slices.overlay is not None:
            self._move_mri_slice(self.clip_direction.currentData(), index)
            if self._point is not None:
                return
        self._update_clip()

    def _update_clip(self) -> None:
        if not self.clip_action.isChecked():
            self.viewer.scene.set_clip()
            self.viewer.render()
            return
        grid = getattr(self, "_clip_grid_state", (0.0, 1.0, 0))
        low, spacing, count = grid
        if not count:
            self.clip_mm.setText("—")
            self.viewer.scene.set_clip()
            self.viewer.render()
            return
        plane = self.clip_direction.currentData()
        axis = PLANE_AXES[plane]
        position = low + self.clip_slider.value() * spacing
        self.clip_mm.setText(f"{position:.1f} мм")
        origin = np.zeros(3)
        origin[axis] = position
        sign = -1 if self.clip_reverse.isChecked() else 1
        normal = sign * np.asarray(PLANE_NORMALS[plane])
        overlay = self.viewer.slices.overlay
        section = None
        if self.clip_colors.isChecked() and overlay is not None and overlay.maps:
            section = self.viewer.slices.image_data(
                plane, position, anatomy_only=True, visible_only=False, isolated=self._isolation,
            )
        self.viewer.scene.set_clip(normal, origin, section)
        self.viewer.render()

    # -- camera ----------------------------------------------------------------
    def _on_reset_view(self) -> None:
        self.viewer.reset_camera()
        self._update_zoom_label()

    def _on_zoom_in(self) -> None:
        self.viewer.zoom(1.25)
        self._update_zoom_label()

    def _on_zoom_out(self) -> None:
        self.viewer.zoom(1 / 1.25)
        self._update_zoom_label()

    def _on_camera_changed(self) -> None:
        self._initial_camera = False
        self._update_zoom_label()

    def _update_zoom_label(self) -> None:
        factor = self.viewer.zoom_factor()
        self.view_label.setText(f"Масштаб: {factor:.2f}×")

    # -- export ----------------------------------------------------------------
    def export_data(self) -> None:
        if self.project is None:
            return
        dialog = ExportDialog(self)
        if dialog.exec() != ExportDialog.Accepted:
            return
        options = dialog.options()
        directory = dialog.directory()

        meshes = None
        if options["meshes"]:
            meshes = {}
            for key, path in self.project._mesh_payloads.items():
                try:
                    meshes[key] = self.surfaces.get(key) or load_surface_npz(path)
                except (OSError, ValueError, KeyError) as error:
                    QMessageBox.critical(self, "Ошибка экспорта", f"{key}: {error}")
                    return
        volumes = None
        if options["volumes"]:
            volumes = self._collect_volumes()

        try:
            result = export_project(
                self.project,
                directory,
                meshes=meshes,
                volumes=volumes,
                mesh_format=options["mesh_format"],
                electrode_formats=options["electrode_formats"],
                frame=options["frame"],
            )
        except Exception as exc:  # noqa: BLE001
            QMessageBox.critical(self, "Ошибка экспорта", str(exc))
            return
        total = sum(len(v) for v in result.values())
        self.status_label.setText(f"Экспортировано файлов: {total} → {directory}")

    def _collect_volumes(self) -> dict:
        volumes = {}
        for key, path in getattr(self.project, "_volume_payloads", {}).items():
            try:
                import SimpleITK as sitk

                volumes[key] = sitk.ReadImage(str(path))
            except Exception:  # noqa: BLE001
                continue
        return volumes

    # -- settings ---------------------------------------------------------------
    def open_settings(self) -> None:
        dialog = SettingsDialog(self.config.processing, self)
        if dialog.exec() != SettingsDialog.Accepted:
            return
        dialog.apply_to(self.config.processing)

    # -- helpers ------------------------------------------------------------------
    def _cache_dir(self) -> Path:
        """Return the working directory of the current project.

        The directory is bound to the project and not to the name of the file,
        so that saving the project under a new name does not move the
        imported and processed data out of reach.
        """
        if self.project is None:
            path = user_data_dir() / "cache" / "default"
        else:
            path = project_cache_dir(self.project)
        path.mkdir(parents=True, exist_ok=True)
        return path

    def _ensure_electrode_editor(self) -> ElectrodeEditor:
        """Return the electrode editor, keeping it in sync with the project."""
        if self.electrode_editor is None:
            self.electrode_editor = ElectrodeEditor(
                project=self.project,
                history=self.history,
                surface=self.surfaces.get("skin"),
                coordinate_system=self.project.coordinate_system if self.project else None,
                surface_offset_mm=self.config.processing.surface_offset_mm,
            )
        else:
            self.electrode_editor.surface = self.surfaces.get("skin")
            self.electrode_editor.coordinate_system = (
                self.project.coordinate_system if self.project else None
            )
        return self.electrode_editor

    def _ensure_landmark_editor(self) -> LandmarkEditor:
        """Return the landmark editor bound to the current project."""
        if self.landmark_editor is None:
            self.landmark_editor = LandmarkEditor(self.project, self.history)
        else:
            self.landmark_editor.project = self.project
        return self.landmark_editor

    def _ensure_editors(self) -> ElectrodeEditor:
        """Backwards compatible accessor returning the electrode editor."""
        self._ensure_landmark_editor()
        return self._ensure_electrode_editor()

    # -- history -------------------------------------------------------------------
    def _capture_state(self) -> dict:
        if self.project is None:
            return {"electrodes": [], "landmarks": {}, "coordinate_system": None}
        system = self.project.coordinate_system
        return {
            "electrodes": [e.to_dict() for e in self.project.electrodes],
            "landmarks": {k: v.to_dict() for k, v in self.project.landmarks.items()},
            "coordinate_system": system.to_dict() if system is not None else None,
        }

    def _restore_state(self, state: dict) -> None:
        if self.project is None:
            return
        from ...core.project import Electrode as ElectrodeClass
        from ...core.coordinate_system import (
            HeadCoordinateSystem,
            Landmark as LandmarkClass,
        )

        self.project.electrodes = [
            ElectrodeClass.from_dict(data) for data in state.get("electrodes", [])
        ]
        self.project.landmarks = {
            key: LandmarkClass.from_dict(value)
            for key, value in state.get("landmarks", {}).items()
        }
        system_data = state.get("coordinate_system")
        self.project.coordinate_system = (
            HeadCoordinateSystem.from_dict(system_data) if system_data else None
        )
        # The landmarks are drawn in the scene as well; they have to follow the
        # state, otherwise stale markers stay on the model after an undo.
        self.viewer.scene.clear_landmarks()
        for name, landmark in self.project.landmarks.items():
            self.viewer.add_landmark(name, landmark.position)
        self._refresh_electrodes()
        self.study_panel.update_project_info(self.project)

    def undo(self) -> None:
        label = self.history.undo()
        if label:
            self.status_label.setText(f"Отменено: {label}")

    def redo(self) -> None:
        label = self.history.redo()
        if label:
            self.status_label.setText(f"Повторено: {label}")

    # -- refresh ------------------------------------------------------------------
    def _refresh_anatomy_panel(self) -> None:
        if self.project is None:
            return
        algorithm = self._segmentation_metadata().get("algorithm", "")
        for structure in self.project.structures:
            self._display_defaults.setdefault(
                structure.key, (structure.visible, structure.opacity, structure.color)
            )
        self._display_paths = volume_paths(self.project, self._cache_dir())
        self.anatomy_panel.set_structures(self.project.structures, algorithm)
        if self.viewer.scene.structure_actors or self.project._mesh_payloads:
            self._refresh_surface_visibility()
        self._refresh_slice_overlays()

    def _refresh_electrodes(self) -> None:
        if self.project is None:
            return
        self.anatomy_panel.set_electrodes(self.project.electrodes)
        self.viewer.scene.clear_electrodes()
        colors = self.config.electrode_colors
        for electrode in self.project.electrodes:
            color = colors.get(electrode.hemisphere)
            rgb = None
            if color:
                rgb = tuple(int(color[i : i + 2], 16) / 255.0 for i in (1, 3, 5))
            self.viewer.scene.add_electrode(electrode.name, electrode.position, color=rgb)
        self.viewer.render()

    def _update_actions(self) -> None:
        self.undo_action.setEnabled(self.history.can_undo)
        self.redo_action.setEnabled(self.history.can_redo)
        ready = self.project is not None and not self._loading_project
        self.new_action.setEnabled(not self._loading_project)
        self.open_action.setEnabled(not self._loading_project)
        self.save_action.setEnabled(ready)
        self.save_as_action.setEnabled(ready)
        self.export_action.setEnabled(ready)
        self.import_action.setEnabled(not self._loading_project)

    # -- background task ----------------------------------------------------------
    def _run_task(self, title: str, func, args, on_done, *, show_log=False) -> None:
        if self._loading_project:
            return
        if self._worker is not None and self._worker.isRunning():
            QMessageBox.information(self, "Занято", "Дождитесь завершения текущей операции.")
            return
        if self._worker is not None:
            # Release the connections of the previous worker so that the list
            # does not grow with every task.
            self._disconnect_sender(self._worker)
        self._show_processing_log = show_log
        if show_log:
            self.study_panel.reset_processing_log(True)
        self._worker = _Worker(func, args)
        self._connect(self._worker, "progress", self._on_worker_progress)
        self._connect(self._worker, "completed", on_done)
        self._connect(self._worker, "failed", self._on_task_failed)
        self._connect(self._worker, "cancelled", self._on_task_cancelled)
        self._connect(self._worker, "finished", self._on_worker_finished)
        self.study_panel.set_status(f"{title}…")
        self.study_panel.set_processing_active(True)
        self.cancel_action.setEnabled(True)
        self.status_label.setText(f"{title}…")
        self._worker.start()

    def cancel_task(self) -> None:
        """Stop the running background task."""
        worker = self._worker
        if worker is None or not worker.isRunning():
            return
        self.study_panel.set_status("Отмена…")
        self.study_panel.cancel_button.setEnabled(False)
        worker.cancel()

    def _on_worker_progress(self, value: float, message: str) -> None:
        if self._show_processing_log and message:
            self.study_panel.append_processing_log(message)
            self.study_panel.set_progress(value, message if " · " not in message else "")
        else:
            self.study_panel.set_progress(value, message)
        if message:
            self.status_label.setText(f"{value * 100:.0f} % · {message}")

    def _on_worker_finished(self) -> None:
        self.study_panel.set_progress(0.0, "Готово")
        self.study_panel.set_processing_active(False)
        self.cancel_action.setEnabled(False)

    def _on_task_failed(self, message: str) -> None:
        if self._shutting_down:
            return
        self.study_panel.set_status(f"Ошибка: {message}")
        self.status_label.setText("Ошибка обработки")
        QMessageBox.critical(self, "Ошибка обработки", message)

    def _on_task_cancelled(self) -> None:
        """A cancelled task is not an error: report it without a dialog."""
        if self._shutting_down:
            return
        self.study_panel.set_status("Операция отменена")
        self.status_label.setText("Операция отменена")

    # -- closing -------------------------------------------------------------------
    def shutdown(self) -> None:
        """Stop the background worker and wait for it to finish.

        This must be called before the window (and with it the worker thread)
        is destroyed.  A running ``QThread`` may not be destroyed, Qt aborts
        the process in that case.
        """
        self._shutting_down = True
        self._display_pool.clear()
        self._display_pool.waitForDone()
        worker = self._worker
        if worker is None:
            self._disconnect_all()
            return
        if worker.isRunning():
            worker.cancel()
            if not worker.wait(5000):
                # The worker does not react: stop it by force, otherwise the
                # process would abort while the thread is still running.
                worker.terminate()
                worker.wait(2000)
        self._disconnect_sender(worker)
        self._worker = None
        self._disconnect_all()

    def closeEvent(self, event) -> None:  # pragma: no cover - GUI lifecycle
        self._save_window_geometry()
        self.shutdown()
        if self.project is not None and self.project.path is not None:
            try:
                save_project(self.project)
            except Exception:  # noqa: BLE001
                pass
        self._reset_display()
        self.surfaces.clear()
        self.viewer.scene.clear_structures()
        self.viewer.scene.clear_electrodes()
        self.viewer.scene.clear_landmarks()
        self.viewer.close()
        super().closeEvent(event)
