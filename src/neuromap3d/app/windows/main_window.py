"""The main window of NeuroMap 3D."""

from __future__ import annotations

from datetime import datetime, timezone
from functools import partial
from pathlib import Path

import numpy as np
from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtGui import QAction, QKeySequence
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDockWidget,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QSlider,
    QStatusBar,
    QToolBar,
    QVBoxLayout,
    QWidget,
)

from ...core.configuration import AppConfig
from ...core.project import Project, Structure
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
from ...visualization.anatomical_layers import LAYER_PRESETS, VIEW_MODES, ViewMode, apply_view_mode
from ..dialogs.export_dialog import ExportDialog
from ..dialogs.import_dialog import ImportDialog
from ..dialogs.landmark_dialog import LandmarkDialog
from ..dialogs.settings_dialog import SettingsDialog
from ..widgets.anatomy_panel import AnatomyPanel
from ..widgets.study_panel import StudyPanel
from ..widgets.viewer import ViewerWidget

__all__ = ["MainWindow"]


def _apply_view_preset(button, _checked: bool = False) -> None:
    """Show the camera preset stored on the pressed button.

    The function is defined at module level on purpose: a lambda that closes
    over the main window would keep the window alive through a reference
    cycle that the garbage collector cannot break.  The button is bound with
    ``functools.partial`` because the ``clicked`` signal passes the check
    state and not the sender.
    """
    preset = button.property("viewPreset")
    window = button.window()
    if window is not None and preset:
        window.viewer.set_view(str(preset))


def _move_slice(slider, value: int) -> None:
    """Move the slice of the plane stored on the slider.

    The slider is bound with ``functools.partial``: the ``valueChanged``
    signal passes the new value only.
    """
    plane = slider.property("slicePlane")
    window = slider.window()
    if window is not None and plane:
        window._on_slice_moved(str(plane), value)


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
        state = self._task.poll()
        while state.status == "running":
            self.progress.emit(state.progress, state.message)
            self.msleep(80)
            state = self._task.poll()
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
        self.resize(1440, 900)

        self.config = config or AppConfig()
        self.project: Project | None = None
        self.surfaces: dict[str, object] = {}
        self.volumes: dict[str, object] = {}
        self._worker: _Worker | None = None
        self._shutting_down = False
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

    def _create_toolbar(self) -> None:
        toolbar = QToolBar("Основная панель")
        toolbar.setObjectName("main_toolbar")
        toolbar.addAction(self.new_action)
        toolbar.addAction(self.open_action)
        toolbar.addAction(self.save_action)
        toolbar.addSeparator()
        toolbar.addAction(self.import_action)
        toolbar.addAction(self.export_action)
        toolbar.addSeparator()
        toolbar.addAction(self.undo_action)
        toolbar.addAction(self.redo_action)
        toolbar.addSeparator()
        toolbar.addAction(self.landmarks_action)
        toolbar.addAction(self.place_action)
        toolbar.addAction(self.edit_electrode_action)
        toolbar.addAction(self.labels_action)
        toolbar.addSeparator()
        toolbar.addAction(self.review_action)
        toolbar.addSeparator()
        toolbar.addAction(self.settings_action)
        self.addToolBar(toolbar)
        self.toolbar = toolbar

    def _create_docks(self) -> None:
        # -- left: study --------------------------------------------------
        self.study_panel = StudyPanel()
        left = QDockWidget("Данные исследования", self)
        left.setObjectName("study_dock")
        left.setWidget(self.study_panel)
        left.setAllowedAreas(Qt.LeftDockWidgetArea | Qt.RightDockWidgetArea)
        self.addDockWidget(Qt.LeftDockWidgetArea, left)

        # -- right: anatomy and electrodes --------------------------------
        self.anatomy_panel = AnatomyPanel()
        right = QDockWidget("Анатомия и электроды", self)
        right.setObjectName("anatomy_dock")
        right.setWidget(self.anatomy_panel)
        self.addDockWidget(Qt.RightDockWidgetArea, right)

        # -- bottom: view and tools ---------------------------------------
        bottom_widget = QWidget()
        layout = QVBoxLayout(bottom_widget)
        layout.setContentsMargins(8, 4, 8, 4)

        view_row = QHBoxLayout()
        view_row.addWidget(QLabel("Вид:"))
        for label, preset in (
            ("Спереди", "front"),
            ("Сзади", "back"),
            ("Слева", "left"),
            ("Справа", "right"),
            ("Сверху", "top"),
            ("Снизу", "bottom"),
        ):
            button = QPushButton(label)
            button.setProperty("viewPreset", preset)
            self._connect(button, "clicked", partial(_apply_view_preset, button))
            view_row.addWidget(button)

        self.reset_view_button = QPushButton("Сбросить вид")
        self._connect(self.reset_view_button, "clicked", self._on_reset_view)
        view_row.addWidget(self.reset_view_button)

        view_row.addWidget(QLabel("Масштаб:"))
        self.zoom_out_button = QPushButton("−")
        self.zoom_out_button.setToolTip("Отдалить модель")
        self._connect(self.zoom_out_button, "clicked", self._on_zoom_out)
        view_row.addWidget(self.zoom_out_button)
        self.zoom_in_button = QPushButton("+")
        self.zoom_in_button.setToolTip("Приблизить модель")
        self._connect(self.zoom_in_button, "clicked", self._on_zoom_in)
        view_row.addWidget(self.zoom_in_button)

        view_row.addStretch(1)

        view_row.addWidget(QLabel("Система электродов:"))
        self.system_combo = QComboBox()
        self.system_combo.addItems(["10-20", "10-10"])
        self.system_combo.setCurrentText(self.config.processing.electrode_system)
        view_row.addWidget(self.system_combo)

        self.layer_combo = QComboBox()
        for preset in LAYER_PRESETS:
            self.layer_combo.addItem(preset.label, preset.key)
        self._connect(self.layer_combo, "currentIndexChanged", self._apply_layer_preset)
        view_row.addWidget(self.layer_combo)

        self.view_mode_combo = QComboBox()
        for mode in VIEW_MODES:
            self.view_mode_combo.addItem(mode.label, mode.value)
        self.view_mode_combo.setToolTip(
            "Режим просмотра: отдельные структуры, совместная модель, "
            "наложение на МРТ или просмотр срезов"
        )
        self._connect(self.view_mode_combo, "currentIndexChanged", self._on_view_mode_changed)
        view_row.addWidget(self.view_mode_combo)
        layout.addLayout(view_row)

        slice_row = QHBoxLayout()
        self.slice_sliders: dict[str, QSlider] = {}
        self.slice_checks: dict[str, QCheckBox] = {}
        self.slice_labels: dict[str, QLabel] = {}
        for plane, label in (
            ("axial", "Аксиальный"),
            ("coronal", "Корональный"),
            ("sagittal", "Сагиттальный"),
        ):
            check = QCheckBox(label)
            check.setToolTip(f"Показать {label.lower()} срез")
            check.setProperty("slicePlane", plane)
            self._connect(check, "toggled", self._on_slice_visibility_changed)
            slice_row.addWidget(check)
            self.slice_checks[plane] = check

            slider = QSlider(Qt.Horizontal)
            slider.setRange(-1000, 1000)
            slider.setValue(0)
            slider.setProperty("slicePlane", plane)
            self._connect(slider, "valueChanged", partial(_move_slice, slider))
            self.slice_sliders[plane] = slider
            slice_row.addWidget(slider, 1)

            position = QLabel("—")
            position.setMinimumWidth(62)
            position.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
            slice_row.addWidget(position)
            self.slice_labels[plane] = position
        layout.addLayout(slice_row)

        bottom = QDockWidget("Вид и инструменты", self)
        bottom.setObjectName("bottom_dock")
        bottom.setWidget(bottom_widget)
        self.addDockWidget(Qt.BottomDockWidgetArea, bottom)
        self.bottom_dock = bottom

    def _create_central_widget(self) -> None:
        self.viewer = ViewerWidget()
        self.setCentralWidget(self.viewer)

    def _create_status_bar(self) -> None:
        status = QStatusBar()
        self.setStatusBar(status)
        self.status_label = QLabel("Готово")
        status.addWidget(self.status_label)
        self.view_label = QLabel("Масштаб: —")
        status.addPermanentWidget(self.view_label)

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
        self._connect(self.viewer, "camera_changed", self._update_zoom_label)

        self.history.on_change = self._update_actions

    # -- project management ------------------------------------------------
    def new_project(self) -> None:
        if not self._confirm_discard():
            return
        self.project = create_project("Новый проект")
        self.surfaces.clear()
        self.volumes.clear()
        self.history.clear()
        self.electrode_editor = None
        self.landmark_editor = None
        self.viewer.scene.clear_structures()
        self.viewer.scene.clear_electrodes()
        self.viewer.clear_landmarks()
        self.study_panel.update_project_info(self.project)
        self.study_panel.set_buttons_enabled(False)
        self.anatomy_panel.set_structures([])
        self.anatomy_panel.set_electrodes([])
        self.status_label.setText("Создан новый проект")

    def open_project_dialog(self) -> None:
        if not self._confirm_discard():
            return
        path, _ = QFileDialog.getOpenFileName(
            self, "Открыть проект", str(Path.home()), "Проект NeuroMap (*.nm3d)"
        )
        if path:
            self.load_project(Path(path))

    def load_project(self, path: Path) -> None:
        try:
            project = open_project(path)
        except Exception as exc:  # noqa: BLE001
            QMessageBox.critical(self, "Ошибка", f"Не удалось открыть проект:\n{exc}")
            return
        self.project = project
        self.surfaces.clear()
        self.volumes.clear()
        self.history.clear()
        self._reload_surfaces()
        self.study_panel.update_project_info(project)
        self.study_panel.set_buttons_enabled(bool(project.study.series))
        self.study_panel.set_series(
            [(s.uid, s.description or s.uid) for s in project.study.series]
        )
        self._refresh_anatomy_panel()
        self._refresh_electrodes()
        self._load_slice_volume()
        self.status_label.setText(f"Проект открыт: {path.name}")

    def save_project(self) -> None:
        if self.project is None:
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
        if self.project is None:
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
        existing = [s for s in self.project.study.series if s.uid != info.uid]
        self.project.study.series = [*existing, info]
        self.project.study.active_series_uid = info.uid
        self.project.source_paths = [str(self._cache_dir() / "source.nii.gz")]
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
        source = self._cache_dir() / "source.nii.gz"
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

    def _load_slice_volume(self) -> None:
        """Give the anatomical slice planes the volume to cut from.

        Without a volume the cutters have nothing to cut and the slice
        sliders stay without effect.
        """
        cache = self._cache_dir()
        for name in ("preprocessed.nii.gz", "source.nii.gz"):
            path = cache / name
            if not path.exists():
                continue
            try:
                import SimpleITK as sitk

                image = sitk.ReadImage(str(path))
            except Exception:  # noqa: BLE001
                continue
            self.volumes["slice_source"] = image
            self.viewer.slices.set_volume(image)
            self._refresh_slice_sliders()
            return

    def _refresh_slice_sliders(self) -> None:
        """Enable the sliders and put the planes into the middle of the volume."""
        for plane, slider in self.slice_sliders.items():
            low, high = self.viewer.slices.range(plane)
            slider.setEnabled(high > low)
            # A slider value of 0 corresponds to the middle of the range.
            slider.blockSignals(True)
            slider.setValue(0)
            slider.blockSignals(False)
            self._update_slice_label(plane)

    def _format_quality(self, quality: dict) -> str:
        lines = []
        for check in quality.get("checks", []):
            marker = {"ok": "✓", "warning": "!", "error": "✗"}.get(check.get("status"), "•")
            lines.append(f"{marker} {check.get('name')}: {check.get('message')}")
        return "\n".join(lines)

    def run_segmentation(self) -> None:
        if self.project is None:
            return
        source = self._cache_dir() / "preprocessed.nii.gz"
        if not source.exists():
            source = self._cache_dir() / "source.nii.gz"
        if not source.exists():
            QMessageBox.information(self, "Нет данных", "Сначала импортируйте исследование МРТ.")
            return
        from ...mri.pipeline import run_segmentation

        settings = self.config.processing.to_dict()

        # The backend of the automatic mode is checked before the run: the
        # absence of SynthStrip is reported and the user can choose the legacy
        # method explicitly.  The mode is never replaced silently.
        if settings.get("brain_extraction_mode", "automatic") == "automatic":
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
            run_segmentation,
            (str(source), str(self._cache_dir()), settings),
            self._on_segmentation_done,
        )

    def _on_segmentation_done(self, result: dict) -> None:
        error = result.get("error")
        if error:
            # The backend was missing: the user is told and the legacy mode is
            # offered.  Nothing is segmented silently with another algorithm.
            QMessageBox.warning(
                self,
                "Сегментация не выполнена",
                f"{error}\n\nВыберите режим Legacy в настройках, чтобы продолжить.",
            )
            self.status_label.setText("Сегментация не выполнена: backend недоступен")
            return

        for data in result.get("structures", []):
            structure = Structure.from_dict(data)
            self.project.add_structure(structure)
        self.project.warnings.extend(result.get("warnings", []))
        metadata = result.get("segmentation") or {}
        if metadata:
            self.project.settings["segmentation"] = metadata
        self.project.settings["qc"] = result.get("qc")
        self.anatomy_panel.set_qc_report(result.get("qc"))
        self._refresh_anatomy_panel()
        self._load_slice_volume()
        self.status_label.setText("Сегментация завершена")

    def review_segmentation(self) -> None:
        """Show the masks on the MRI and let the user correct the boundary."""
        if self.project is None:
            return
        source = self._cache_dir() / "preprocessed.nii.gz"
        if not source.exists():
            source = self._cache_dir() / "source.nii.gz"
        if not source.exists():
            QMessageBox.information(self, "Нет данных", "Сначала импортируйте исследование МРТ.")
            return

        import SimpleITK as sitk

        from ...segmentation.neck import analyze_neck, apply_cut
        from ..dialogs.segmentation_review_dialog import SegmentationReviewDialog

        image = sitk.ReadImage(str(source))
        masks: dict[str, object] = {}
        mask_dir = self._cache_dir() / "masks"
        for key in ("skin", "skull", "brain", "gray_matter", "white_matter",
                    "cerebellum", "brainstem", "spinal_cord", "csf"):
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
        if brain is not None:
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
            source = self._cache_dir() / "source.nii.gz"
        if not source.exists():
            QMessageBox.information(self, "Нет данных", "Сначала импортируйте исследование МРТ.")
            return
        # The surfaces are built from the masks of the segmentation stage.  When
        # they are missing the run would finish without a single surface, which
        # looks like a failure of the button.
        masks = self._cache_dir() / "masks"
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
            (str(source), str(self._cache_dir()), self.config.processing.to_dict()),
            self._on_reconstruction_done,
        )

    def _on_reconstruction_done(self, result: dict) -> None:
        for key, path in result.get("meshes", {}).items():
            try:
                surface = load_surface_npz(path)
            except Exception:  # noqa: BLE001
                continue
            self.surfaces[key] = surface
            structure = self.project.structure(key) if self.project else None
            color = structure.color if structure else surface.color
            opacity = structure.opacity if structure else surface.opacity
            visible = structure.visible if structure else True
            self.viewer.add_surface(key, surface, color=color, opacity=opacity, visible=visible)
            if self.project is not None:
                self.project.register_mesh(key, path)
        self.viewer.reset_camera()
        self._refresh_anatomy_panel()
        for warning in result.get("warnings", []):
            self.project.warnings.append(warning)
        if not self.surfaces:
            message = "Реконструкция завершена, но ни одной поверхности построить не удалось"
            self.status_label.setText(message)
            self.project.warnings.append(message)
            return
        self.status_label.setText(
            f"Реконструкция завершена: построено {len(self.surfaces)} поверхностей"
        )

    def _reload_surfaces(self) -> None:
        """Load the meshes stored in the project archive."""
        if self.project is None:
            return
        payloads = getattr(self.project, "_mesh_payloads", {})
        for key, path in payloads.items():
            try:
                surface = load_surface_npz(path)
            except Exception:  # noqa: BLE001
                continue
            self.surfaces[key] = surface
            structure = self.project.structure(key)
            self.viewer.add_surface(
                key,
                surface,
                color=structure.color if structure else surface.color,
                opacity=structure.opacity if structure else surface.opacity,
                visible=structure.visible if structure else True,
            )
        if self.surfaces:
            self.viewer.reset_camera()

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

        system_name = self.system_combo.currentText()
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
        if self.project is None or index < 0:
            return
        preset = LAYER_PRESETS[index]
        for structure in self.project.structures:
            structure.visible = structure.kind in preset.kinds
            self.viewer.set_surface_visibility(
                structure.key, structure.visible
            )
        self._refresh_anatomy_panel()

    def _on_view_mode_changed(self, index: int) -> None:
        """Switch the visualisation into one of the four modes."""
        if self.project is None or index < 0:
            return
        mode = ViewMode(self.view_mode_combo.itemData(index))
        selected = self._selected_structure_key()

        apply_view_mode(self.project, mode, selected=selected)
        for structure in self.project.structures:
            self.viewer.set_surface_visibility(structure.key, structure.visible)

        if mode is ViewMode.SLICE_INSPECTION:
            for check in self.slice_checks.values():
                check.setChecked(True)
            self._refresh_slice_sliders()
        elif mode is ViewMode.MRI_OVERLAY:
            # The MRI is drawn behind the mask: the slice planes of the
            # source volume are switched on and only the selected structure
            # stays visible on top of them.
            for check in self.slice_checks.values():
                check.setChecked(True)
            self._refresh_slice_sliders()
        else:
            for check in self.slice_checks.values():
                check.setChecked(False)

        self._refresh_anatomy_panel()
        self.status_label.setText(f"Режим просмотра: {mode.label}")

    def _selected_structure_key(self) -> str | None:
        """The key of the structure that is selected in the tree."""
        item = self.anatomy_panel.tree.currentItem()
        if item is None:
            return None
        return item.data(0, Qt.UserRole)

    def _on_structure_visibility(self, key: str, visible: bool) -> None:
        if self.project is None:
            return
        structure = self.project.structure(key)
        if structure is not None:
            structure.visible = visible
        self.viewer.set_surface_visibility(key, visible)

    def _on_structure_opacity(self, key: str, opacity: float) -> None:
        if self.project is None:
            return
        structure = self.project.structure(key)
        if structure is not None:
            structure.opacity = opacity
        self.viewer.set_surface_opacity(key, opacity)

    def _on_structure_color(self, key: str, color) -> None:
        if self.project is None:
            return
        structure = self.project.structure(key)
        if structure is not None:
            structure.color = tuple(float(c) for c in color)
        self.viewer.set_surface_color(key, color)
        # The tree shows the colour of the structure: it has to be refreshed,
        # otherwise the panel looks unchanged.
        self.anatomy_panel.refresh_structure_color(key, color)

    # -- slices ----------------------------------------------------------------
    def _on_slice_moved(self, plane: str, value: int) -> None:
        low, high = self.viewer.slices.range(plane)
        position = low + (high - low) * (value + 1000) / 2000.0
        position = self.viewer.slices.set_position(plane, position)
        # Moving a slider is the natural way to ask for the slice, so the
        # plane becomes visible.
        check = self.slice_checks.get(plane)
        if check is not None and not check.isChecked():
            check.setChecked(True)
        else:
            self.viewer.slices.set_plane(plane, True)
            self.viewer.render()
        self._update_slice_label(plane)

    def _on_slice_visibility_changed(self, checked: bool) -> None:
        """Show or hide the slice plane of the checkbox that was toggled."""
        box = self.sender()
        plane = box.property("slicePlane") if box is not None else None
        if not plane:
            return
        self.viewer.slices.set_plane(str(plane), bool(checked))
        self.viewer.render()

    def _update_slice_label(self, plane: str) -> None:
        label = self.slice_labels.get(plane)
        if label is None:
            return
        low, high = self.viewer.slices.range(plane)
        if high <= low:
            label.setText("—")
            return
        label.setText(f"{self.viewer.slices.position(plane):.1f} мм")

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
            meshes = {key: self.surfaces[key] for key in self.surfaces}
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
        self.system_combo.setCurrentText(self.config.processing.electrode_system)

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
        self.anatomy_panel.set_structures(self.project.structures)
        self.anatomy_panel.set_structure_lookup(
            {s.key: s for s in self.project.structures}
        )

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
        self.save_action.setEnabled(self.project is not None)
        self.export_action.setEnabled(self.project is not None)

    # -- background task ----------------------------------------------------------
    def _run_task(self, title: str, func, args, on_done) -> None:
        if self._worker is not None and self._worker.isRunning():
            QMessageBox.information(self, "Занято", "Дождитесь завершения текущей операции.")
            return
        if self._worker is not None:
            # Release the connections of the previous worker so that the list
            # does not grow with every task.
            self._disconnect_sender(self._worker)
        self._worker = _Worker(func, args)
        self._connect(self._worker, "progress", self._on_worker_progress)
        self._connect(self._worker, "completed", on_done)
        self._connect(self._worker, "failed", self._on_task_failed)
        self._connect(self._worker, "cancelled", self._on_task_cancelled)
        self._connect(self._worker, "finished", self._on_worker_finished)
        self.study_panel.set_status(f"{title}…")
        self.study_panel.set_processing_active(True)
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
        self.study_panel.set_progress(value, message)

    def _on_worker_finished(self) -> None:
        self.study_panel.set_progress(0.0, "Готово")
        self.study_panel.set_processing_active(False)

    def _on_task_failed(self, message: str) -> None:
        if self._shutting_down:
            return
        self.study_panel.set_status(f"Ошибка: {message}")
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
        worker = self._worker
        if worker is None:
            return
        self._shutting_down = True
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
        self.shutdown()
        if self.project is not None and self.project.path is not None:
            try:
                save_project(self.project)
            except Exception:  # noqa: BLE001
                pass
        super().closeEvent(event)
