#!/usr/bin/env python
# coding: utf-8

"""
GUI scaffold for the whitelight step-scan workflow.

The microscope measurement stack is imported lazily when connecting, so the GUI
can still open on machines without the neaSNOM SDK.
"""

import os
import sys
import math
from dataclasses import dataclass

import numpy as np
from PySide6.QtCore import QObject, QPointF, QThread, QRectF, Qt, Signal, Slot
from PySide6.QtGui import QAction, QColor, QIcon, QImage, QPainter, QPen, QPixmap, QPolygonF
from PySide6.QtWidgets import (
    QApplication,
    QAbstractSpinBox,
    QButtonGroup,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSpinBox,
    QStatusBar,
    QTabWidget,
    QToolButton,
    QVBoxLayout,
    QWidget,
)


HOST = "nea-server"
FINGERPRINT = "af3b0d0f-cdbb-4555-9bdb-6fe200b64b51"
PATH_TO_DLL = ""
CONTACT_TA_PERCENTAGE = 0.8
INPUT_WIDTH = 92
MIN_OVERLAY_SPACING_UM = 0.005
DEFAULT_OVERLAY_POINT_COUNT = 4
PAINT_GRID_SPACING_UM = 0.05

MATERIAL_STYLE = """
QMainWindow {
    background: #f2f2f2;
    color: #1d1b20;
    font-family: "Segoe UI", "Roboto", Arial, sans-serif;
    font-size: 11pt;
}
QMenuBar {
    background: #f2f2f2;
    color: #1d1b20;
    padding: 4px 4px;
}
QMenuBar::item {
    border-radius: 3px;
    padding: 6px 10px;
}
QMenuBar::item:selected {
    background: #ffd6ea;
}
QMenu {
    background: #f2f2f2;
    border: 0;
    border-radius: 8px;
    padding: 6px;
}
QMenu::item {
    border-radius: 3px;
    padding: 8px 28px 8px 26px;
}
QMenu::item:selected {
    background: #ffd6ea;
}
QScrollArea,
QScrollArea > QWidget > QWidget {
    background: #f2f2f2;
}
QTabWidget::pane {
    border: 0;
    border-radius: 3px;
    background: #f2f2f2;
    top: -1px;
}
QTabBar::tab {
    min-height: 30px;
    padding: 7px 14px;
    color: #49454f;
    background: transparent;
    border: 0;
    border-bottom: 3px solid transparent;
}
QTabBar::tab:selected {
    color: #ff1493;
    border-bottom-color: #ff1493;
}
QTabBar::tab:hover {
    background: #e8e8e8;
    border-radius: 3px;
}
QGroupBox {
    border: 0;
    border-radius: 3px;
    margin-top: 16px;
    padding: 16px 10px 10px 10px;
    background: #f2f2f2;
    font-weight: 600;
    color: #1d1b20;
}
QGroupBox::title {
    subcontrol-origin: margin;
    subcontrol-position: top left;
    left: 10px;
    padding: 0 6px;
    color: #ff1493;
    background: #f2f2f2;
}
QLabel {
    color: #49454f;
}
QDoubleSpinBox,
QSpinBox,
QComboBox,
QLineEdit {
    min-height: 22px;
    max-height: 30px;
    border: 1px solid #ff1493;
    border-radius: 3px;
    padding: 3px 8px;
    background: #f2f2f2;
    color: #1d1b20;
    selection-background-color: #ffd6ea;
    selection-color: #000000;
}
QDoubleSpinBox:focus,
QSpinBox:focus,
QComboBox:focus,
QLineEdit:focus {
    border: 2px solid #ff1493;
}
QComboBox::drop-down {
    border: 0;
    width: 22px;
}
QPushButton {
    min-height: 28px;
    max-height: 30px;

    border: 1px solid #ff1493;
    border-radius: 8px;
    padding: 6px 14px;
    background: #f2f2f2;
    color: #1d192b;
    font-weight: 600;
}
QPushButton:hover {
    background: #e8e8e8;
}
QPushButton:pressed {
    background: #dedede;
}
QPushButton:disabled {
    background: #f2f2f2;
    color: #938f99;
}
QPushButton#measureButton {
    background: #f2f2f2;
    color: #1d1b20;
    border: 1px solid #ff1493;
}
QPushButton#measureButton:hover {
    background: #e8e8e8;
}
QPushButton#measureButton:pressed {
    background: #dedede;
}
QToolButton {
    border: 1px solid #ff1493;
    border-radius: 3px;
    background: transparent;
}
QToolButton:hover {
    background: #e8e8e8;
}
QToolButton:checked {
    background: #ffd6ea;
}
QToolButton:disabled {
    background: transparent;
}
QFrame#overlayToolbar {
    background: #f2f2f2;
    border: 0;
    border-radius: 3px;
}
QStatusBar {
    background: #f2f2f2;
    border-top: 0;
}
QStatusBar QLabel {
    min-height: 22px;
    border: 0;
    border-radius: 3px;
    padding: 3px 8px;
    background: #f2f2f2;
    color: #49454f;
}
QMessageBox {
    background: #f2f2f2;
}
QDialog {
    background: #f2f2f2;
}
"""

STYLE_ACCENTS = {
    "Hot Pink": ("#ff1493", "#ffd6ea"),
    "Coral": ("#ff6f61", "#ffe0dc"),
    "Amber": ("#d18b00", "#ffedc2"),
    "Teal": ("#00897b", "#ccefeb"),
    "Indigo": ("#5b5fc7", "#e0e0ff"),
}


def material_style(accent="#ff1493", accent_container="#ffd6ea"):
    return MATERIAL_STYLE.replace("#ff1493", accent).replace(
        "#ffd6ea",
        accent_container,
    )


def _import_nea_tools():
    try:
        import nea_tools
    except TypeError as error:
        if "'type' object is not subscriptable" not in str(error):
            raise
        _load_nea_tools_connect_with_postponed_annotations()
        import nea_tools
    return nea_tools


def _load_nea_tools_connect_with_postponed_annotations():
    import __future__
    import importlib.machinery
    import importlib.util
    import site
    import types

    for module_name in list(sys.modules):
        if module_name == "nea_tools" or module_name.startswith("nea_tools."):
            del sys.modules[module_name]

    connect_path = _find_nea_tools_connect_path(site)
    loader = importlib.machinery.SourceFileLoader(
        "nea_tools.utils.connect",
        connect_path,
    )
    spec = importlib.util.spec_from_loader(
        "nea_tools.utils.connect",
        loader,
        origin=connect_path,
    )
    module = types.ModuleType("nea_tools.utils.connect")
    module.__file__ = connect_path
    module.__loader__ = loader
    module.__package__ = "nea_tools.utils"
    module.__spec__ = spec

    with open(connect_path, encoding="utf-8") as source_file:
        source = source_file.read()
    code = compile(
        source,
        connect_path,
        "exec",
        flags=__future__.annotations.compiler_flag,
        dont_inherit=True,
    )
    sys.modules["nea_tools.utils.connect"] = module
    exec(code, module.__dict__)


def _find_nea_tools_connect_path(site_module):
    search_roots = []
    try:
        search_roots.extend(site_module.getsitepackages())
    except AttributeError:
        pass
    try:
        search_roots.append(site_module.getusersitepackages())
    except AttributeError:
        pass
    search_roots.extend(sys.path)

    for root in search_roots:
        if not root:
            continue
        candidate = os.path.join(root, "nea_tools", "utils", "connect.py")
        if os.path.isfile(candidate):
            return candidate
    raise ModuleNotFoundError("Could not find nea_tools.utils.connect")


class InstrumentConnectionWorker(QObject):
    connected = Signal(object, object, object, object, object)
    failed = Signal(str)
    finished = Signal()

    def __init__(self, host, fingerprint, path_to_dll, contact_ta_percentage):
        super().__init__()
        self.host = host
        self.fingerprint = fingerprint
        self.path_to_dll = path_to_dll
        self.contact_ta_percentage = contact_ta_percentage

    @Slot()
    def run(self):
        try:
            project_root = os.path.dirname(os.path.abspath(__file__))
            if project_root not in sys.path:
                sys.path.insert(0, project_root)

            # nea_tools uses asyncio internally; worker threads need their own loop.
            import asyncio
            import nest_asyncio

            _import_nea_tools()
            from Scripts.TL_measurement import TLHandler

            try:
                loop = asyncio.get_event_loop()
            except RuntimeError:
                loop = asyncio.new_event_loop()
                asyncio.set_event_loop(loop)
            nest_asyncio.apply(loop)

            handler = TLHandler(self.contact_ta_percentage, verbose=True)
            context, nea, approach_sample, depart_sample = handler.connect_to_neasnom(
                self.host,
                self.fingerprint,
                self.path_to_dll,
            )
        except Exception as error:
            self.failed.emit(str(error))
        else:
            self.connected.emit(
                handler,
                context,
                nea,
                approach_sample,
                depart_sample,
            )
        finally:
            self.finished.emit()


class InstrumentDisconnectWorker(QObject):
    disconnected = Signal()
    failed = Signal(str)
    finished = Signal()

    def __init__(self, handler):
        super().__init__()
        self.handler = handler

    @Slot()
    def run(self):
        try:
            if self.handler is not None:
                self.handler.disconnect_from_neasnom()
        except Exception as error:
            try:
                nea_tools = _import_nea_tools()

                nea_tools.disconnect()
            except Exception as fallback_error:
                self.failed.emit(f"{error}\n\nFallback disconnect failed: {fallback_error}")
            else:
                self.failed.emit(f"{error}\n\nFallback SDK disconnect completed.")
                self.disconnected.emit()
        else:
            self.disconnected.emit()
        finally:
            self.finished.emit()


class GuiWhiteLightScan:
    def __init__(self, context, mirror_pos=0.0, **custom_parameters):
        self.context = context
        import Nea.Client.SharedDefinitions as nea

        self.nea = nea
        self.scanparameters = self.context.Logic.DefaultScanParameters.Spawn()
        self.scanparameters.ScanMode = self.nea.ScanMode.Whitelight
        self.scanparameters.PhysicalRangeM = self.nea.Range()
        self.scanparameters.PhysicalRangeM.Low = mirror_pos
        self.scanparameters.PhysicalRangeM.High = mirror_pos
        self._uuid = None
        self._data = None
        self._is_completed = False
        self.set_custom_parameters(**custom_parameters)

    def __enter__(self):
        self.context.Logic.ScanStarted += self._on_scan_started
        self.context.Logic.ScanEnded += self._on_scan_ended
        return self

    def __exit__(self, exception_type, exception_value, traceback):
        self.context.Logic.ScanStarted -= self._on_scan_started
        self.context.Logic.ScanEnded -= self._on_scan_ended

    def set_custom_parameters(self, **custom_parameters):
        custom_parameters.pop("LaserSourceTargetWavelength", None)
        for key, value in custom_parameters.items():
            setter = getattr(self.scanparameters, f"set_{key}")
            setter(value)

    def scan(self):
        self.context.Logic.Scan.Execute(self.scanparameters)

    def wait_for_scan(self):
        from time import sleep

        while self.context.Logic.get_IsScanning():
            sleep(1)
        sleep(0.5)

    @property
    def data(self):
        if self._uuid is None:
            return None

        if self._data is None:
            from nea_tools import database

            self._data = {}
            for signal in ("M", "O"):
                for harmonic in range(0, 5):
                    for ap in ("A", "P"):
                        channel = f"{signal}{harmonic}{ap}"
                        data = database.get_data(self._uuid, channel)
                        if data is not None:
                            self._data[channel] = data

            for channel in ("EA", "EP", "M", "Z", "F"):
                data = database.get_data(self._uuid, channel)
                if data is not None:
                    self._data[channel] = data

        return self._data

    def _on_scan_started(self, sender, args):
        self._is_completed = False

    def _on_scan_ended(self, sender, args):
        self._uuid = args.ScanParameters.Uuid
        self._is_completed = args.IsCompleted
        self.scanparameters = args.ScanParameters


class SingleMeasurementWorker(QObject):
    measured = Signal(object, str, float)
    failed = Signal(str)
    finished = Signal()

    def __init__(self, handler, context, approach_sample, parameters):
        super().__init__()
        self.handler = handler
        self.context = context
        self.approach_sample = approach_sample
        self.parameters = parameters

    @Slot()
    def run(self):
        try:
            from time import time

            if self.handler is None or not self.handler.connected:
                raise ConnectionError("Instrument is not connected.")

            scan_module = getattr(self.handler, "scan", None)
            if scan_module is None:
                from nea_tools.logic import scan as scan_module

            default_parameters = self.context.Logic.DefaultScanParameters.Spawn()
            mirror_position = self.parameters.ifg_start_pos
            scan_name = f"Single_WL_{mirror_position:.3f}_um"
            scan_parameters = dict(
                Name=scan_name,
                PhysicalOffsetX=self.parameters.scanner_position_x,
                PhysicalOffsetY=self.parameters.scanner_position_y,
                PhysicalSizeX=self.parameters.scan_area_x,
                PhysicalSizeY=self.parameters.scan_area_y,
                TargetResolutionWidth=self.parameters.pixel_area_x,
                TargetResolutionHeight=self.parameters.pixel_area_y,
                Angle=self.parameters.rotation,
                TargetMillisecondsPerPixel=self.parameters.integration_time,
                LaserSourceTargetWavelength=default_parameters.LaserSourceTargetWavelength,
            )
            if hasattr(scan_module, "Whitelight"):
                measurement = scan_module.Whitelight(
                    PhysicalRangeM=(mirror_position, mirror_position),
                    **scan_parameters,
                )
            else:
                measurement = GuiWhiteLightScan(
                    self.context,
                    mirror_position,
                    **scan_parameters,
                )

            start = time()
            if self.approach_sample is not None:
                self.approach_sample(CONTACT_TA_PERCENTAGE)

            with measurement as white_light:
                white_light.scan()
                white_light.wait_for_scan()
                data = white_light.data

            if not data:
                raise RuntimeError("Scan finished, but no data was returned.")

            requested_channel = self.parameters.drift_image
            channel = requested_channel if requested_channel in data else next(iter(data))
            self.measured.emit(data[channel], channel, time() - start)
        except Exception as error:
            self.failed.emit(str(error))
        finally:
            self.finished.emit()


@dataclass
class StepScanParameters:
    purge_delay: int = 1
    scanner_position_x: float = 50.30
    scanner_position_y: float = 48.13
    scan_area_x: float = 1.0
    scan_area_y: float = 1.0
    pixel_area_x: int = 67
    pixel_area_y: int = 67
    integration_time: float = 9.8
    rotation: float = 0.0
    ifg_start_pos: float = 800.0
    ifg_end_pos: float = 0.0
    num_scans: int = 800
    restart_ifg_start_pos: float = 400.0
    restart_ifg_end_pos: float = 0.0
    drift_image: str = "M1A"


class ImagePreview(QWidget):
    """Image panel with physical axes and editable measurement overlays."""

    mouse_position_changed = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.parameters = StepScanParameters()
        self.image = None
        self.image_channel = ""
        self.active_tool = "point"
        self.overlay_editing_enabled = False
        self.overlays = []
        self.selected_overlay = None
        self.drag_mode = None
        self.drag_anchor = None
        self.drag_original = None
        self.drawing_overlay = None
        self.setMouseTracking(True)
        self.setMinimumSize(520, 420)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

    def set_parameters(self, parameters):
        self.parameters = parameters
        self.update()

    def set_image_data(self, data, channel):
        self.image = self._array_to_image(data)
        self.image_channel = channel
        self.update()

    def _array_to_image(self, data):
        import numpy as np

        array = np.asarray(data)
        array = np.squeeze(array)
        if array.ndim != 2:
            raise ValueError(f"Expected 2D image data, got shape {array.shape}.")

        finite = np.isfinite(array)
        if not finite.any():
            raise ValueError("Image data contains no finite values.")

        low = float(np.nanmin(array[finite]))
        high = float(np.nanmax(array[finite]))
        if high <= low:
            scaled = np.zeros(array.shape, dtype=np.uint8)
        else:
            scaled = np.clip((array - low) * 255.0 / (high - low), 0, 255).astype(
                np.uint8
            )

        height, width = scaled.shape
        return QImage(
            scaled.tobytes(),
            width,
            height,
            width,
            QImage.Format_Grayscale8,
        ).copy()

    def set_active_tool(self, tool):
        self.active_tool = tool
        self.selected_overlay = None
        self.drag_mode = None
        self.drawing_overlay = None
        self.update()

    def set_overlay_editing_enabled(self, enabled):
        self.overlay_editing_enabled = enabled
        if not enabled:
            self.selected_overlay = None
            self.drag_mode = None
            self.drawing_overlay = None
            self.update()

    def _canvas_rect(self):
        available = QRectF(72, 24, self.width() - 100, self.height() - 78)
        scan_w = max(self.parameters.scan_area_x, 1e-9)
        scan_h = max(self.parameters.scan_area_y, 1e-9)
        aspect = scan_w / scan_h

        if available.width() / max(available.height(), 1e-9) > aspect:
            height = available.height()
            width = height * aspect
        else:
            width = available.width()
            height = width / aspect

        left = available.left() + (available.width() - width) / 2.0
        top = available.top() + (available.height() - height) / 2.0
        return QRectF(left, top, width, height)

    def _physical_bounds(self):
        x_half = self.parameters.scan_area_x / 2.0
        y_half = self.parameters.scan_area_y / 2.0
        return (
            self.parameters.scanner_position_x - x_half,
            self.parameters.scanner_position_x + x_half,
            self.parameters.scanner_position_y - y_half,
            self.parameters.scanner_position_y + y_half,
        )

    def _screen_to_phys(self, point):
        canvas = self._canvas_rect()
        x_min, x_max, y_min, y_max = self._physical_bounds()
        x = x_min + (point.x() - canvas.left()) / canvas.width() * (x_max - x_min)
        y = y_min + (canvas.bottom() - point.y()) / canvas.height() * (y_max - y_min)
        return QPointF(x, y)

    def _phys_to_screen(self, point):
        canvas = self._canvas_rect()
        x_min, x_max, y_min, y_max = self._physical_bounds()
        x = canvas.left() + (point.x() - x_min) / (x_max - x_min) * canvas.width()
        y = canvas.bottom() - (point.y() - y_min) / (y_max - y_min) * canvas.height()
        return QPointF(x, y)

    def _point_distance(self, a, b):
        return math.hypot(a.x() - b.x(), a.y() - b.y())

    def _segment_distance(self, point, start, end):
        dx = end.x() - start.x()
        dy = end.y() - start.y()
        length_sq = dx * dx + dy * dy
        if length_sq == 0:
            return self._point_distance(point, start)
        t = max(0.0, min(1.0, ((point.x() - start.x()) * dx + (point.y() - start.y()) * dy) / length_sq))
        projection = QPointF(start.x() + t * dx, start.y() + t * dy)
        return self._point_distance(point, projection)

    def _normalized_rect(self, overlay):
        p1, p2 = overlay["points"]
        left = min(p1.x(), p2.x())
        right = max(p1.x(), p2.x())
        bottom = min(p1.y(), p2.y())
        top = max(p1.y(), p2.y())
        return left, right, bottom, top

    def _rect_corners(self, overlay):
        left, right, bottom, top = self._normalized_rect(overlay)
        return [
            QPointF(left, top),
            QPointF(right, top),
            QPointF(right, bottom),
            QPointF(left, bottom),
        ]

    def _line_length(self, overlay):
        start, end = overlay["points"]
        return math.hypot(end.x() - start.x(), end.y() - start.y())

    def _area_size(self, overlay):
        left, right, bottom, top = self._normalized_rect(overlay)
        return abs(right - left), abs(top - bottom)

    def _point_count_for_length(self, length, spacing):
        if length <= 0:
            return 1
        spacing = max(spacing, MIN_OVERLAY_SPACING_UM)
        return max(2, int(math.floor(length / spacing)) + 1)

    def _axis_values(self, low, high, spacing):
        length = abs(high - low)
        if length <= 0:
            return [low]
        spacing = max(spacing, MIN_OVERLAY_SPACING_UM)
        sign = 1 if high >= low else -1
        count = int(math.floor(length / spacing)) + 1
        return [low + sign * spacing * index for index in range(count)]

    def _initialize_overlay_spacing(self, overlay):
        kind = overlay["type"]
        if kind == "line":
            length = self._line_length(overlay)
            overlay["spacing"] = max(
                length / (DEFAULT_OVERLAY_POINT_COUNT - 1),
                MIN_OVERLAY_SPACING_UM,
            )
        elif kind in ("rectangle", "ellipse"):
            width, height = self._area_size(overlay)
            overlay["spacing_x"] = max(
                width / (DEFAULT_OVERLAY_POINT_COUNT - 1),
                MIN_OVERLAY_SPACING_UM,
            )
            overlay["spacing_y"] = max(
                height / (DEFAULT_OVERLAY_POINT_COUNT - 1),
                MIN_OVERLAY_SPACING_UM,
            )

    def _generated_points(self, overlay):
        kind = overlay["type"]
        if kind == "point":
            return overlay["points"]

        if kind == "line":
            start, end = overlay["points"]
            length = self._line_length(overlay)
            spacing = max(overlay.get("spacing", length / 3.0), MIN_OVERLAY_SPACING_UM)
            if length <= 0:
                return [QPointF(start)]
            dx = (end.x() - start.x()) / length
            dy = (end.y() - start.y()) / length
            count = int(math.floor(length / spacing)) + 1
            points = [
                QPointF(
                    start.x() + dx * spacing * index,
                    start.y() + dy * spacing * index,
                )
                for index in range(count)
            ]
            return points

        anchor, moving = overlay["points"]
        left, right, bottom, top = self._normalized_rect(overlay)
        points = []
        x_values = self._axis_values(
            anchor.x(),
            moving.x(),
            overlay.get("spacing_x", max(abs(moving.x() - anchor.x()) / 3.0, MIN_OVERLAY_SPACING_UM)),
        )
        y_values = self._axis_values(
            anchor.y(),
            moving.y(),
            overlay.get("spacing_y", max(abs(moving.y() - anchor.y()) / 3.0, MIN_OVERLAY_SPACING_UM)),
        )
        for y in y_values:
            for x in x_values:
                if kind == "ellipse":
                    rx = max((right - left) / 2.0, 1e-9)
                    ry = max((top - bottom) / 2.0, 1e-9)
                    cx = (left + right) / 2.0
                    cy = (bottom + top) / 2.0
                    if ((x - cx) / rx) ** 2 + ((y - cy) / ry) ** 2 > 1.0:
                        continue
                points.append(QPointF(x, y))
        return points

    def _hit_test(self, screen_point):
        for index in range(len(self.overlays) - 1, -1, -1):
            overlay = self.overlays[index]
            kind = overlay["type"]
            if kind == "point":
                if self._point_distance(screen_point, self._phys_to_screen(overlay["points"][0])) <= 8:
                    return index, "point"
                continue

            if kind == "line":
                start = self._phys_to_screen(overlay["points"][0])
                end = self._phys_to_screen(overlay["points"][1])
                if self._point_distance(screen_point, start) <= 9:
                    return index, "line_start"
                if self._point_distance(screen_point, end) <= 9:
                    return index, "line_end"
                if self._segment_distance(screen_point, start, end) <= 7:
                    return index, "move"
                continue

            corners = [self._phys_to_screen(corner) for corner in self._rect_corners(overlay)]
            for corner_index, corner in enumerate(corners):
                if self._point_distance(screen_point, corner) <= 9:
                    return index, f"corner_{corner_index}"

            phys = self._screen_to_phys(screen_point)
            left, right, bottom, top = self._normalized_rect(overlay)
            if kind == "rectangle" and left <= phys.x() <= right and bottom <= phys.y() <= top:
                return index, "move"
            if kind == "ellipse":
                rx = max((right - left) / 2.0, 1e-9)
                ry = max((top - bottom) / 2.0, 1e-9)
                cx = (left + right) / 2.0
                cy = (bottom + top) / 2.0
                if ((phys.x() - cx) / rx) ** 2 + ((phys.y() - cy) / ry) ** 2 <= 1.0:
                    return index, "move"

        return None, None

    def _move_overlay(self, overlay, delta):
        overlay["points"] = [
            QPointF(point.x() + delta.x(), point.y() + delta.y())
            for point in overlay["points"]
        ]

    def _resize_area_overlay(self, overlay, corner_mode, phys_point):
        corners = self._rect_corners(overlay)
        corner_index = int(corner_mode.split("_")[1])
        opposite = corners[(corner_index + 2) % 4]
        overlay["points"] = [opposite, phys_point]

    def delete_selected_overlay(self):
        if self.selected_overlay is None:
            return
        if 0 <= self.selected_overlay < len(self.overlays):
            del self.overlays[self.selected_overlay]
        self.selected_overlay = None
        self.drag_mode = None
        self.drawing_overlay = None
        self.update()

    def _paint_overlay_grid(self, overlay):
        if overlay["type"] == "point":
            return
        if overlay["type"] == "line":
            overlay["spacing"] = PAINT_GRID_SPACING_UM
        else:
            overlay["spacing_x"] = PAINT_GRID_SPACING_UM
            overlay["spacing_y"] = PAINT_GRID_SPACING_UM
        self.update()

    def _selected_delete_rect(self):
        if self.selected_overlay is None or not (0 <= self.selected_overlay < len(self.overlays)):
            return QRectF()

        overlay = self.overlays[self.selected_overlay]
        if overlay["type"] == "point":
            anchor = self._phys_to_screen(overlay["points"][0])
            left = anchor.x() + 12
            top = anchor.y() - 28
        elif overlay["type"] == "line":
            points = [self._phys_to_screen(point) for point in overlay["points"]]
            left = max(point.x() for point in points) + 8
            top = min(point.y() for point in points) - 26
        else:
            corners = [self._phys_to_screen(point) for point in self._rect_corners(overlay)]
            left = max(point.x() for point in corners) + 8
            top = min(point.y() for point in corners) - 22

        canvas = self._canvas_rect()
        left = min(max(left, canvas.left()), canvas.right() - 18)
        top = min(max(top, canvas.top()), canvas.bottom() - 18)
        return QRectF(left, top, 18, 18)

    def _draw_delete_x(self, painter):
        rect = self._selected_delete_rect()
        if rect.isNull():
            return
        painter.setPen(QPen(QColor("#dc2626"), 2))
        painter.setBrush(QColor(255, 255, 255, 220))
        painter.drawEllipse(rect)
        painter.drawLine(
            QPointF(rect.left() + 5, rect.top() + 5),
            QPointF(rect.right() - 5, rect.bottom() - 5),
        )
        painter.drawLine(
            QPointF(rect.right() - 5, rect.top() + 5),
            QPointF(rect.left() + 5, rect.bottom() - 5),
        )

    def _show_spacing_dialog(self, overlay, global_position):
        dialog = QDialog(self)
        dialog.setWindowTitle("Point spacing")
        layout = QFormLayout(dialog)
        original_spacing = {
            "spacing": overlay.get("spacing"),
            "spacing_x": overlay.get("spacing_x"),
            "spacing_y": overlay.get("spacing_y"),
        }

        def um_to_nm(value):
            return max(value, MIN_OVERLAY_SPACING_UM) * 1000.0

        def apply_spacing():
            if overlay["type"] == "line":
                overlay["spacing"] = max(dx_input.value() / 1000.0, MIN_OVERLAY_SPACING_UM)
            else:
                overlay["spacing_x"] = max(dx_input.value() / 1000.0, MIN_OVERLAY_SPACING_UM)
                overlay["spacing_y"] = max(dy_input.value() / 1000.0, MIN_OVERLAY_SPACING_UM)
            self.update()

        dx_input = QDoubleSpinBox(dialog)
        dx_input.setDecimals(1)
        dx_input.setRange(5.0, 1000000.0)
        dx_input.setSingleStep(5.0)
        dx_input.setSuffix(" nm")
        dx_input.setButtonSymbols(QAbstractSpinBox.NoButtons)
        dx_input.setKeyboardTracking(True)

        dy_input = QDoubleSpinBox(dialog)
        dy_input.setDecimals(1)
        dy_input.setRange(5.0, 1000000.0)
        dy_input.setSingleStep(5.0)
        dy_input.setSuffix(" nm")
        dy_input.setButtonSymbols(QAbstractSpinBox.NoButtons)
        dy_input.setKeyboardTracking(True)

        if overlay["type"] == "line":
            dx_input.setValue(um_to_nm(overlay.get("spacing", MIN_OVERLAY_SPACING_UM)))
            layout.addRow("dx", dx_input)
        else:
            dx_input.setValue(um_to_nm(overlay.get("spacing_x", MIN_OVERLAY_SPACING_UM)))
            dy_input.setValue(um_to_nm(overlay.get("spacing_y", MIN_OVERLAY_SPACING_UM)))
            layout.addRow("dx", dx_input)
            layout.addRow("dy", dy_input)

        dx_input.valueChanged.connect(apply_spacing)
        dy_input.valueChanged.connect(apply_spacing)

        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel, dialog)
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        layout.addRow(buttons)

        dialog.move(global_position.toPoint())
        result = dialog.exec()
        if result != QDialog.Accepted:
            for key, value in original_spacing.items():
                if value is None:
                    overlay.pop(key, None)
                else:
                    overlay[key] = value
            self.update()
            return

        dx_input.interpretText()
        dy_input.interpretText()
        apply_spacing()

    def _draw_axes(self, painter, canvas):
        painter.setPen(QPen(QColor("#334155"), 1))
        painter.drawLine(canvas.left(), canvas.bottom(), canvas.right(), canvas.bottom())
        painter.drawLine(canvas.left(), canvas.top(), canvas.left(), canvas.bottom())

        x_min, x_max, y_min, y_max = self._physical_bounds()
        tick_count = 5
        painter.setPen(QColor("#475569"))
        for index in range(tick_count):
            t = index / (tick_count - 1)
            x = canvas.left() + canvas.width() * t
            value = x_min + (x_max - x_min) * t
            painter.drawLine(QPointF(x, canvas.bottom()), QPointF(x, canvas.bottom() + 5))
            painter.drawText(QRectF(x - 32, canvas.bottom() + 8, 64, 18), Qt.AlignCenter, f"{value:.2f}")

            y = canvas.bottom() - canvas.height() * t
            y_value = y_min + (y_max - y_min) * t
            painter.drawLine(QPointF(canvas.left() - 5, y), QPointF(canvas.left(), y))
            painter.drawText(QRectF(4, y - 9, canvas.left() - 12, 18), Qt.AlignRight | Qt.AlignVCenter, f"{y_value:.2f}")

        painter.drawText(QRectF(canvas.left(), self.height() - 24, canvas.width(), 18), Qt.AlignCenter, "X (um)")
        painter.save()
        painter.translate(18, canvas.center().y())
        painter.rotate(-90)
        painter.drawText(QRectF(-canvas.height() / 2, -8, canvas.height(), 18), Qt.AlignCenter, "Y (um)")
        painter.restore()

    def _draw_overlay_points(self, painter, overlay):
        painter.setPen(QPen(QColor("#f97316"), 1))
        painter.setBrush(QColor("#f97316"))
        for point in self._generated_points(overlay):
            screen = self._phys_to_screen(point)
            painter.drawEllipse(screen, 3.3, 3.3)

    def _draw_handles(self, painter, overlay):
        handle_points = []
        if overlay["type"] == "point":
            handle_points = overlay["points"]
        elif overlay["type"] == "line":
            handle_points = overlay["points"]
        else:
            handle_points = self._rect_corners(overlay)

        painter.setPen(QPen(QColor("#0f172a"), 1))
        painter.setBrush(QColor("#f8fafc"))
        for point in handle_points:
            screen = self._phys_to_screen(point)
            painter.drawRect(QRectF(screen.x() - 4, screen.y() - 4, 8, 8))

    def _draw_overlay(self, painter, overlay, selected=False):
        kind = overlay["type"]
        pen_color = QColor("#22c55e") if selected else QColor("#14b8a6")
        painter.setPen(QPen(pen_color, 2))
        painter.setBrush(Qt.NoBrush)

        if kind == "point":
            screen = self._phys_to_screen(overlay["points"][0])
            painter.setBrush(QColor("#f97316"))
            painter.drawEllipse(screen, 5, 5)
        elif kind == "line":
            start = self._phys_to_screen(overlay["points"][0])
            end = self._phys_to_screen(overlay["points"][1])
            painter.drawLine(start, end)
            self._draw_overlay_points(painter, overlay)
        else:
            corners = [self._phys_to_screen(corner) for corner in self._rect_corners(overlay)]
            rect = QRectF(corners[0], corners[2]).normalized()
            if kind == "rectangle":
                painter.drawRect(rect)
            else:
                painter.drawEllipse(rect)
            self._draw_overlay_points(painter, overlay)

        if selected:
            self._draw_handles(painter, overlay)

    def paintEvent(self, event):
        super().paintEvent(event)

        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)

        canvas = self._canvas_rect()

        painter.fillRect(self.rect(), QColor("#f2f2f2"))
        painter.fillRect(canvas, QColor("#f2f2f2"))
        if self.image is not None:
            painter.drawImage(canvas, self.image)

        grid_pen = QPen(QColor(255, 255, 255, 34), 1)
        painter.setPen(grid_pen)
        grid_count = 10
        for index in range(1, grid_count):
            x = canvas.left() + canvas.width() * index / grid_count
            y = canvas.top() + canvas.height() * index / grid_count
            painter.drawLine(x, canvas.top(), x, canvas.bottom())
            painter.drawLine(canvas.left(), y, canvas.right(), y)

        for index, overlay in enumerate(self.overlays):
            self._draw_overlay(painter, overlay, index == self.selected_overlay)
        if self.drawing_overlay is not None:
            self._draw_overlay(painter, self.drawing_overlay, True)
        if self.selected_overlay is not None:
            self._draw_delete_x(painter)

        painter.setPen(QColor("#e5e7eb"))
        painter.drawText(
            canvas.adjusted(14, 14, -14, -14),
            Qt.AlignTop | Qt.AlignLeft,
            self.image_channel or "Image preview",
        )
        self._draw_axes(painter, canvas)

    def mouseMoveEvent(self, event):
        canvas = self._canvas_rect()
        if canvas.contains(event.position()):
            phys = self._screen_to_phys(event.position())
            self.mouse_position_changed.emit(f"x: {phys.x():.2f} um, y: {phys.y():.2f} um")
        else:
            self.mouse_position_changed.emit("x: --, y: --")

        if self.drawing_overlay is not None:
            self.drawing_overlay["points"][1] = self._screen_to_phys(event.position())
            self.update()
            return

        if self.selected_overlay is not None and self.drag_mode is not None:
            current = self._screen_to_phys(event.position())
            overlay = self.overlays[self.selected_overlay]
            if self.drag_mode == "move":
                delta = QPointF(current.x() - self.drag_anchor.x(), current.y() - self.drag_anchor.y())
                overlay["points"] = [
                    QPointF(point.x() + delta.x(), point.y() + delta.y())
                    for point in self.drag_original
                ]
            elif self.drag_mode == "point":
                overlay["points"][0] = current
            elif self.drag_mode == "line_start":
                overlay["points"] = [QPointF(self.drag_original[1]), current]
            elif self.drag_mode == "line_end":
                overlay["points"] = [QPointF(self.drag_original[0]), current]
            elif self.drag_mode.startswith("corner_"):
                original_overlay = {"points": self.drag_original}
                corners = self._rect_corners(original_overlay)
                corner_index = int(self.drag_mode.split("_")[1])
                opposite = corners[(corner_index + 2) % 4]
                overlay["points"] = [opposite, current]
            self.update()

    def mousePressEvent(self, event):
        if not self.overlay_editing_enabled:
            return
        if event.button() != Qt.LeftButton or not self._canvas_rect().contains(event.position()):
            return

        if self.selected_overlay is not None and self._selected_delete_rect().contains(event.position()):
            self.delete_selected_overlay()
            return

        index, mode = self._hit_test(event.position())
        if index is not None:
            self.selected_overlay = index
            if self.active_tool == "paint":
                self._paint_overlay_grid(self.overlays[index])
                self.drag_mode = None
                self.update()
                return
            self.drag_mode = mode
            self.drag_anchor = self._screen_to_phys(event.position())
            self.drag_original = list(self.overlays[index]["points"])
            self.update()
            return

        phys = self._screen_to_phys(event.position())
        if self.active_tool == "point":
            self.overlays.append({"type": "point", "points": [phys]})
            self.selected_overlay = len(self.overlays) - 1
            self.update()
        elif self.active_tool in ("line", "rectangle", "ellipse"):
            self.drawing_overlay = {
                "type": self.active_tool,
                "points": [phys, QPointF(phys)],
            }

    def mouseReleaseEvent(self, event):
        if event.button() != Qt.LeftButton:
            return

        if self.drawing_overlay is not None:
            points = self.drawing_overlay["points"]
            if self._point_distance(self._phys_to_screen(points[0]), self._phys_to_screen(points[1])) > 4:
                self._initialize_overlay_spacing(self.drawing_overlay)
                self.overlays.append(self.drawing_overlay)
                self.selected_overlay = len(self.overlays) - 1
            self.drawing_overlay = None

        self.drag_mode = None
        self.drag_anchor = None
        self.drag_original = None
        self.update()

    def mouseDoubleClickEvent(self, event):
        if not self.overlay_editing_enabled:
            return
        if event.button() != Qt.LeftButton or not self._canvas_rect().contains(event.position()):
            return

        index, mode = self._hit_test(event.position())
        if index is None:
            return

        overlay = self.overlays[index]
        self.selected_overlay = index
        self.drag_mode = None
        self.drawing_overlay = None
        self.update()

        if overlay["type"] == "point":
            return
        self._show_spacing_dialog(overlay, event.globalPosition())

    def wheelEvent(self, event):
        if not self.overlay_editing_enabled:
            return
        if self.selected_overlay is None:
            return
        overlay = self.overlays[self.selected_overlay]
        if overlay["type"] == "point":
            return

        step = 1 if event.angleDelta().y() > 0 else -1
        if overlay["type"] == "line":
            length = self._line_length(overlay)
            current = len(self._generated_points(overlay))
            maximum = self._point_count_for_length(length, MIN_OVERLAY_SPACING_UM)
            new_count = max(2, min(maximum, current + step))
            if new_count > 1 and length > 0:
                overlay["spacing"] = max(length / (new_count - 1), MIN_OVERLAY_SPACING_UM)
        else:
            width, height = self._area_size(overlay)
            current_x = self._point_count_for_length(width, overlay.get("spacing_x", max(width / 3.0, MIN_OVERLAY_SPACING_UM)))
            current_y = self._point_count_for_length(height, overlay.get("spacing_y", max(height / 3.0, MIN_OVERLAY_SPACING_UM)))
            max_x = self._point_count_for_length(width, MIN_OVERLAY_SPACING_UM)
            max_y = self._point_count_for_length(height, MIN_OVERLAY_SPACING_UM)
            new_x = max(2, min(max_x, current_x + step))
            new_y = max(2, min(max_y, current_y + step))
            if width > 0:
                overlay["spacing_x"] = max(width / (new_x - 1), MIN_OVERLAY_SPACING_UM)
            if height > 0:
                overlay["spacing_y"] = max(height / (new_y - 1), MIN_OVERLAY_SPACING_UM)
        self.update()
        event.accept()

class NoPopUpQComboBox(QComboBox):
    def __init__(self, parent=None):
        super().__init__(parent)
        self._wheel_accumulator = 0
        self._wheel_threshold = 80

    def valueChanged(self):
        pass

    def showPopup(self, /):
        pass

    def wheelEvent(self, event):
        self._wheel_accumulator += event.angleDelta().y()

        while abs(self._wheel_accumulator) >= self._wheel_threshold:
            if self._wheel_accumulator > 0:
                self._change_index(1)  # wheel up
                self._wheel_accumulator -= self._wheel_threshold
            else:
                self._change_index(-1)   # wheel down
                self._wheel_accumulator += self._wheel_threshold

        event.accept()

    def _change_index(self, step):
        new_index = self.currentIndex() + step

        if 0 <= new_index < self.count():
            self.setCurrentIndex(new_index)


class ParameterPanel(QWidget):
    parameters_changed = Signal(object)
    active_tab_changed = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._updating = False
        self._lock_syncing = False
        self.parameters = StepScanParameters()
        self._build_ui()
        self._load_parameters()
        self._connect_signals()

    def _build_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(10)

        self.tabs = QTabWidget()
        self.tabs.addTab(self._build_afm_tab(), "AFM")
        self.tabs.addTab(self._build_rapid_scan_tab(), "Rapid Scan")
        self.tabs.addTab(self._build_step_scan_tab(), "Step Scan")
        self.tabs.currentChanged.connect(self._emit_active_tab)
        layout.addWidget(self.tabs)

    def _build_afm_tab(self):
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setContentsMargins(0, 10, 0, 0)
        layout.setSpacing(10)
        layout.addWidget(self._build_scan_group())
        layout.addWidget(self._build_drift_group())
        layout.addStretch(1)
        return tab

    def _build_step_scan_tab(self):
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setContentsMargins(0, 10, 0, 0)
        layout.setSpacing(10)
        layout.addWidget(self._build_sequence_group())
        layout.addStretch(1)
        return tab

    def _build_rapid_scan_tab(self):
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setContentsMargins(0, 10, 0, 0)
        layout.setSpacing(10)
        layout.addWidget(self._build_rapid_scan_group())
        layout.addStretch(1)
        return tab

    def _build_empty_tab(self):
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setContentsMargins(0, 10, 0, 0)
        layout.addStretch(1)
        return tab

    def _emit_active_tab(self, index):
        self.active_tab_changed.emit(self.tabs.tabText(index))

    def active_tab_name(self):
        return self.tabs.tabText(self.tabs.currentIndex())

    def _build_scan_group(self):
        group = QGroupBox("Scan parameters")
        form = QFormLayout(group)

        self.purge_delay = self._int_spin(0, 30)
        form.addRow("Purge delay", self._unit_widget(self.purge_delay, "min"))

        self.scanner_position_x = self._float_spin(0.0, 100.0, decimals=2)
        self.scanner_position_y = self._float_spin(0.0, 100.0, decimals=2)
        form.addRow(
            "Scanner position",
            self._pair_widget(self.scanner_position_x, self.scanner_position_y, "um"),
        )

        self.scan_area_x = self._float_spin(0.0, 100.0, decimals=1)
        self.scan_area_y = self._float_spin(0.0, 100.0, decimals=1)
        form.addRow(
            "Scan area",
            self._pair_widget(self.scan_area_x, self.scan_area_y, "um"),
        )

        self.pixel_area_x = self._int_spin(0, 1000)
        self.pixel_area_y = self._int_spin(0, 1000)
        form.addRow(
            "Pixel area",
            self._pair_widget(self.pixel_area_x, self.pixel_area_y, "px"),
        )

        # self.integration_time = self._float_spin(0.1, 50.0, decimals=1)
        self.integration_time_combo = self._integration_time_combo()
        self.rotation = self._float_spin(0.0, 360.0, decimals=1)
        # form.addRow("Integration time", self._unit_widget(self.integration_time, "ms"))
        form.addRow("Integration time", self._unit_widget(self.integration_time_combo, "ms"))
        form.addRow("Rotation", self._unit_widget(self.rotation, "deg"))

        return group

    def _build_sequence_group(self):
        group = QGroupBox("Step-scan sequence")
        form = QFormLayout(group)

        self.ifg_start_pos = self._float_spin(-100000.0, 100000.0)
        self.ifg_end_pos = self._float_spin(-100000.0, 100000.0)
        self.num_scans = self._int_spin(1, 100000)
        self.restart_ifg_start_pos = self._float_spin(-100000.0, 100000.0)
        self.restart_ifg_end_pos = self._float_spin(-100000.0, 100000.0)

        form.addRow("IFG start position", self.ifg_start_pos)
        form.addRow("IFG end position", self.ifg_end_pos)
        form.addRow("Number of scans", self.num_scans)
        form.addRow("Restart IFG start", self.restart_ifg_start_pos)
        form.addRow("Restart IFG end", self.restart_ifg_end_pos)

        return group

    def _build_rapid_scan_group(self):
        group = QGroupBox("Rapid scan parameters")
        form = QFormLayout(group)

        self.rapid_interferometer_center = self._float_spin(0.0, 800.0, decimals=2)
        self.rapid_interferometer_center.setFixedWidth(int(INPUT_WIDTH * 0.8))
        self.rapid_interferometer_center.setSingleStep(0.01)
        self.rapid_interferometer_center.setValue(600.00)

        self.rapid_interferometer_distance = self._float_spin(0.0, 1024.0, decimals=2)
        self.rapid_interferometer_distance.setFixedWidth(int(INPUT_WIDTH * 0.8))
        self.rapid_interferometer_distance.setSingleStep(0.01)
        self.rapid_interferometer_distance.setValue(800.00)

        self.rapid_spectral_resolution = self._float_spin(0.001, 100000.0, decimals=3)
        self.rapid_spectral_resolution.setFixedWidth(int(INPUT_WIDTH * 0.8))
        self.rapid_spectral_resolution.setSingleStep(0.001)
        self.rapid_spectral_resolution.setValue(6.246)

        self.rapid_pixels_spectral_bandwidth = self._int_spin(1, 1000000)
        self.rapid_pixels_spectral_bandwidth.setFixedWidth(int(INPUT_WIDTH * 0.8))
        self.rapid_pixels_spectral_bandwidth.setValue(1024)

        self.rapid_averaging = self._int_spin(1, 1000000)
        self.rapid_averaging.setFixedWidth(int(INPUT_WIDTH * 0.8))
        self.rapid_averaging.setValue(45)

        self.rapid_integration_time = self._float_spin(0.1, 100000.0, decimals=1)
        self.rapid_integration_time.setFixedWidth(int(INPUT_WIDTH * 0.8))
        self.rapid_integration_time.setSingleStep(0.1)
        self.rapid_integration_time.setValue(20.1)

        form.addRow(
            "Interferometer Center",
            self._unit_widget(self.rapid_interferometer_center, "um"),
        )
        form.addRow(
            "Interferometer Distance",
            self._unit_widget(self.rapid_interferometer_distance, "um"),
        )
        form.addRow(
            "Spectral Resolution",
            self._unit_widget(self.rapid_spectral_resolution, "cm^-1"),
        )
        form.addRow(
            "Pixels / Spectral Bandwidth",
            self._adjuster_widget(self.rapid_pixels_spectral_bandwidth),
        )
        form.addRow("Averaging", self._adjuster_widget(self.rapid_averaging))
        form.addRow(
            "Integration Time (per Pixel)",
            self._unit_widget(self.rapid_integration_time, "ms"),
        )

        return group

    def _build_drift_group(self):
        group = QGroupBox("Drift correction")
        form = QFormLayout(group)

        self.drift_image = QComboBox()
        self.drift_image.setEditable(False)
        self.drift_image.setFixedWidth(88)
        self.drift_image.addItems(
            [
                "M1A",
                "M1P",
                "Z",
            ]
        )
        form.addRow("Drift image", self.drift_image)

        return group

    def _integration_time_combo(self):
        int_time = NoPopUpQComboBox()
        int_time.setEditable(False)
        int_time.setFixedWidth(88)
        int_time.addItems(
            # This will not return the same number as NeaScan but that shouldn't be a problem
            #  When NeaScan starts the measruement, it will snap to the closest valid value
            [ str(np.round(n*0.4096, 1)) for n in range(200) ]
        )

        return int_time

    def _float_spin(self, minimum, maximum, decimals=3):
        spin = QDoubleSpinBox()
        spin.setRange(minimum, maximum)
        spin.setDecimals(decimals)
        spin.setSingleStep(0.1)
        spin.setFixedWidth(INPUT_WIDTH)
        spin.setKeyboardTracking(False)
        spin.setButtonSymbols(QAbstractSpinBox.NoButtons)
        return spin

    def _int_spin(self, minimum, maximum):
        spin = QSpinBox()
        spin.setRange(minimum, maximum)
        spin.setFixedWidth(INPUT_WIDTH)
        spin.setKeyboardTracking(False)
        spin.setButtonSymbols(QAbstractSpinBox.NoButtons)
        return spin

    def _unit_widget(self, control, unit, adjuster=True):
        widget = QWidget()
        layout = QHBoxLayout(widget)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)
        layout.addWidget(self._adjuster_widget(control) if adjuster else control)
        layout.addWidget(QLabel(unit))
        layout.addStretch(1)
        return widget

    def step_control(self, control, step):
        if isinstance(control, (QSpinBox, QDoubleSpinBox)):
            control.stepBy(step)

        elif isinstance(control, QComboBox):
            index = control.currentIndex()
            count = control.count()

            if count == 0:
                return

            new_index = index + step

            new_index = max(0, min(new_index, count - 1))

            control.setCurrentIndex(new_index)

    def _adjuster_widget(self, control):
        widget = QWidget()
        layout = QHBoxLayout(widget)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(3)
        button_height = control.height()#or control.sizeHint().height()

        minus = QToolButton()
        minus.setText("-")
        minus.setToolTip("Decrease")
        minus.setFixedSize(30, 30)
        minus.clicked.connect(lambda checked=False, control=control: self.step_control(control, -1))

        plus = QToolButton()
        plus.setText("+")
        plus.setToolTip("Increase")
        plus.setFixedSize(30, 30)
        # plus.setFixedSize(24, button_height)
        plus.clicked.connect(lambda checked=False, control=control: self.step_control(control, 1))

        layout.addWidget(control)
        layout.addWidget(minus)
        layout.addWidget(plus)
        return widget

    def _lock_icon(self, locked):
        pixmap = QPixmap(22, 22)
        pixmap.fill(Qt.transparent)
        painter = QPainter(pixmap)
        painter.setRenderHint(QPainter.Antialiasing)
        painter.setPen(QPen(QColor("#1d1b20"), 1.8))
        painter.setBrush(QColor("#ffd6ea") if locked else Qt.NoBrush)

        painter.drawRoundedRect(QRectF(5, 9, 12, 9), 2, 2)
        if locked:
            painter.drawArc(QRectF(7, 4, 8, 10), 0, 180 * 16)
        else:
            painter.drawArc(QRectF(9, 4, 8, 10), 35 * 16, 150 * 16)
        painter.end()
        return QIcon(pixmap)

    def _sync_pair_value(self, source, target, lock_button):
        if self._lock_syncing or not lock_button.isChecked():
            return
        self._lock_syncing = True
        target.setValue(source.value())
        self._lock_syncing = False

    def _toggle_pair_lock(self, first, second, lock_button):
        locked = lock_button.isChecked()
        lock_button.setIcon(self._lock_icon(locked))
        lock_button.setToolTip("Unlock X/Y values" if locked else "Lock X/Y values")
        if locked:
            self._sync_pair_value(first, second, lock_button)

    def _pair_widget(self, first, second, unit, adjuster=True):
        widget = QWidget()
        layout = QHBoxLayout(widget)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)
        separator = QLabel("x")
        separator.setAlignment(Qt.AlignCenter)

        lock_button = QToolButton()
        lock_button.setCheckable(True)
        lock_button.setIcon(self._lock_icon(False))
        lock_button.setIconSize(QPixmap(22, 22).size())
        lock_button.setToolTip("Lock X/Y values")
        lock_button.setFixedSize(28, 28)
        lock_button.clicked.connect(
            lambda checked=False, first=first, second=second, lock_button=lock_button: self._toggle_pair_lock(
                first,
                second,
                lock_button,
            )
        )

        first.valueChanged.connect(
            lambda value, first=first, second=second, lock_button=lock_button: self._sync_pair_value(
                first,
                second,
                lock_button,
            )
        )
        second.valueChanged.connect(
            lambda value, first=first, second=second, lock_button=lock_button: self._sync_pair_value(
                second,
                first,
                lock_button,
            )
        )

        layout.addWidget(self._adjuster_widget(first) if adjuster else first)
        layout.addWidget(separator)
        layout.addWidget(self._adjuster_widget(second) if adjuster else second)
        layout.addWidget(lock_button)
        layout.addWidget(QLabel(unit))
        layout.addStretch(1)
        return widget

    def _load_parameters(self):
        self._updating = True
        self.purge_delay.setValue(self.parameters.purge_delay)
        self.scanner_position_x.setValue(self.parameters.scanner_position_x)
        self.scanner_position_y.setValue(self.parameters.scanner_position_y)
        self.scan_area_x.setValue(self.parameters.scan_area_x)
        self.scan_area_y.setValue(self.parameters.scan_area_y)
        self.pixel_area_x.setValue(self.parameters.pixel_area_x)
        self.pixel_area_y.setValue(self.parameters.pixel_area_y)

        items = [self.integration_time_combo.itemText(i) for i in range(self.integration_time_combo.count())]

        closest_index = min(
            range(len(items)),
            key=lambda i: abs(float(items[i]) - self.parameters.integration_time)
        )

        self.integration_time_combo.setCurrentIndex(closest_index)

        self.rotation.setValue(self.parameters.rotation)
        self.ifg_start_pos.setValue(self.parameters.ifg_start_pos)
        self.ifg_end_pos.setValue(self.parameters.ifg_end_pos)
        self.num_scans.setValue(self.parameters.num_scans)
        self.restart_ifg_start_pos.setValue(self.parameters.restart_ifg_start_pos)
        self.restart_ifg_end_pos.setValue(self.parameters.restart_ifg_end_pos)
        self.drift_image.setCurrentText(self.parameters.drift_image)
        self._updating = False

    def _connect_signals(self):
        controls = [
            self.purge_delay,
            self.scanner_position_x,
            self.scanner_position_y,
            self.scan_area_x,
            self.scan_area_y,
            self.pixel_area_x,
            self.pixel_area_y,
            self.integration_time_combo,
            self.rotation,
            self.ifg_start_pos,
            self.ifg_end_pos,
            self.num_scans,
            self.restart_ifg_start_pos,
            self.restart_ifg_end_pos,
        ]

        for control in controls:
            if isinstance(control, (QDoubleSpinBox, QDoubleSpinBox)):
                control.valueChanged.connect(self._emit_parameters)

            elif isinstance(control, NoPopUpQComboBox):
                control.currentIndexChanged.connect(self._emit_parameters)

        self.drift_image.currentTextChanged.connect(self._emit_parameters)

    def _emit_parameters(self):
        if self._updating:
            return
        self.parameters = self.current_parameters()
        self.parameters_changed.emit(self.parameters)

    def current_parameters(self):
        return StepScanParameters(
            purge_delay=self.purge_delay.value(),
            scanner_position_x=self.scanner_position_x.value(),
            scanner_position_y=self.scanner_position_y.value(),
            scan_area_x=self.scan_area_x.value(),
            scan_area_y=self.scan_area_y.value(),
            pixel_area_x=self.pixel_area_x.value(),
            pixel_area_y=self.pixel_area_y.value(),
            integration_time=float(self.integration_time_combo.currentText()),
            rotation=self.rotation.value(),
            ifg_start_pos=self.ifg_start_pos.value(),
            ifg_end_pos=self.ifg_end_pos.value(),
            num_scans=self.num_scans.value(),
            restart_ifg_start_pos=self.restart_ifg_start_pos.value(),
            restart_ifg_end_pos=self.restart_ifg_end_pos.value(),
            drift_image=self.drift_image.currentText().strip() or "M1A",
        )


class StepScanGui(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Step Scan GUI")
        self.resize(1180, 760)
        self.accent_name = "Hot Pink"
        self.accent_color, self.accent_container = STYLE_ACCENTS[self.accent_name]
        self.setStyleSheet(material_style(self.accent_color, self.accent_container))
        self.handler = None
        self.context = None
        self.nea = None
        self.approach_sample = None
        self.depart_sample = None
        self.connected = False
        self._connection_thread = None
        self._connection_worker = None
        self._disconnect_thread = None
        self._disconnect_worker = None
        self._measurement_thread = None
        self._measurement_worker = None
        self.overlay_tool_buttons = {}
        self._build_menu()
        self._build_ui()

    def _build_menu(self):
        menu = self.menuBar().addMenu("Menu")

        self.connect_action = QAction(self._material_icon("connect"), "Connect", self)
        self.disconnect_action = QAction(self._material_icon("disconnect"), "Disconnect", self)
        self.save_parameters_action = QAction(self._material_icon("save"), "Save parameters", self)
        self.quit_action = QAction(self._material_icon("quit"), "Quit", self)
        self.quit_action.setMenuRole(QAction.NoRole)
        self.disconnect_action.setEnabled(False)

        self.connect_action.triggered.connect(self.connect_requested)
        self.disconnect_action.triggered.connect(self.disconnect_requested)
        self.save_parameters_action.triggered.connect(self.save_parameters)
        self.quit_action.triggered.connect(self.close)

        menu.addAction(self.connect_action)
        menu.addAction(self.disconnect_action)
        menu.addSeparator()
        menu.addAction(self.save_parameters_action)
        self.style_menu = menu.addMenu("Style")
        self.style_actions = {}
        for name, colors in STYLE_ACCENTS.items():
            action = QAction(self._color_swatch_icon(colors[0]), name, self)
            action.setCheckable(True)
            action.setChecked(name == self.accent_name)
            action.triggered.connect(lambda checked=False, name=name: self._set_accent(name))
            self.style_menu.addAction(action)
            self.style_actions[name] = action
        menu.addSeparator()
        menu.addAction(self.quit_action)

    def _build_ui(self):
        self.parameter_panel = ParameterPanel()
        self.image_preview = ImagePreview()
        self.parameter_panel.parameters_changed.connect(self.image_preview.set_parameters)
        self.parameter_panel.active_tab_changed.connect(self._update_overlay_tools_state)

        controls = self._build_action_bar()

        left_panel = QWidget()
        left_layout = QVBoxLayout(left_panel)
        left_layout.setContentsMargins(0, 0, 0, 0)
        parameter_scroll = QScrollArea()
        parameter_scroll.setWidgetResizable(True)
        parameter_scroll.setFrameShape(QFrame.NoFrame)
        parameter_scroll.setWidget(self.parameter_panel)

        left_layout.addWidget(parameter_scroll)
        left_layout.addWidget(controls)

        separator = QFrame()
        separator.setFrameShape(QFrame.VLine)
        separator.setFrameShadow(QFrame.Sunken)

        overlay_toolbar = self._build_overlay_toolbar()
        self.overlay_toolbar = overlay_toolbar

        main_layout = QGridLayout()
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(0)
        main_layout.addWidget(left_panel, 0, 0)
        main_layout.addWidget(separator, 0, 1)
        main_layout.addWidget(self.image_preview, 0, 2)
        main_layout.addWidget(overlay_toolbar, 0, 3)
        main_layout.setColumnMinimumWidth(0, 360)
        main_layout.setColumnMinimumWidth(3, 58)
        main_layout.setColumnStretch(0, 0)
        main_layout.setColumnStretch(2, 1)
        main_layout.setColumnStretch(3, 0)

        container = QWidget()
        container.setLayout(main_layout)
        self.setCentralWidget(container)

        self._build_status_bar()
        self.image_preview.mouse_position_changed.connect(self.position_status.setText)
        self.image_preview.set_parameters(self.parameter_panel.current_parameters())
        self._update_overlay_tools_state(self.parameter_panel.active_tab_name())

    def _build_overlay_toolbar(self):
        panel = QFrame()
        panel.setObjectName("overlayToolbar")
        panel.setFrameShape(QFrame.StyledPanel)
        panel.setFrameShadow(QFrame.Plain)
        panel.setFixedWidth(58)
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(6)

        self.overlay_button_group = QButtonGroup(self)
        self.overlay_button_group.setExclusive(True)

        tools = [
            ("point", "Point"),
            ("line", "Line"),
            ("rectangle", "Rectangle area"),
            ("ellipse", "Ellipse area"),
            ("paint", "Paint 0.05 um grid"),
        ]
        for tool, label in tools:
            button = QToolButton()
            button.setIcon(self._overlay_tool_icon(tool))
            button.setIconSize(QPixmap(28, 28).size())
            button.setToolTip(label)
            button.setCheckable(True)
            button.setToolButtonStyle(Qt.ToolButtonIconOnly)
            button.setFixedSize(42, 42)
            button.clicked.connect(lambda checked=False, tool=tool: self.image_preview.set_active_tool(tool))
            self.overlay_button_group.addButton(button)
            self.overlay_tool_buttons[tool] = button
            layout.addWidget(button)
            if tool == "point":
                button.setChecked(True)

        layout.addStretch(1)
        return panel

    def _update_overlay_tools_state(self, tab_name):
        enabled = tab_name == "Rapid Scan"
        if hasattr(self, "overlay_toolbar"):
            self.overlay_toolbar.setEnabled(enabled)
        self.image_preview.set_overlay_editing_enabled(enabled)
        if not enabled:
            self.image_preview.set_active_tool("point")

    def _set_accent(self, name):
        self.accent_name = name
        self.accent_color, self.accent_container = STYLE_ACCENTS[name]
        self.setStyleSheet(material_style(self.accent_color, self.accent_container))

        if hasattr(self, "style_actions"):
            for action_name, action in self.style_actions.items():
                action.setChecked(action_name == name)

        self.connect_action.setIcon(self._material_icon("connect"))
        self.disconnect_action.setIcon(self._material_icon("disconnect"))
        self.save_parameters_action.setIcon(self._material_icon("save"))
        self.quit_action.setIcon(self._material_icon("quit"))

        if hasattr(self, "get_image_button"):
            self.get_image_button.setIcon(self._material_icon("measure"))
            self.start_sequence_button.setIcon(self._material_icon("play"))

        for tool, button in self.overlay_tool_buttons.items():
            button.setIcon(self._overlay_tool_icon(tool))

    def _color_swatch_icon(self, color):
        pixmap = QPixmap(18, 18)
        pixmap.fill(Qt.transparent)
        painter = QPainter(pixmap)
        painter.setRenderHint(QPainter.Antialiasing)
        painter.setPen(QPen(QColor("#1d1b20"), 1))
        painter.setBrush(QColor(color))
        painter.drawRoundedRect(QRectF(2, 2, 14, 14), 3, 3)
        painter.end()
        return QIcon(pixmap)

    def _overlay_tool_icon(self, tool):
        pixmap = QPixmap(28, 28)
        pixmap.fill(Qt.transparent)

        painter = QPainter(pixmap)
        painter.setRenderHint(QPainter.Antialiasing)
        painter.setPen(QPen(QColor("#0f172a"), 2))
        painter.setBrush(Qt.NoBrush)

        if tool == "point":
            painter.setBrush(QColor(self.accent_color))
            painter.drawEllipse(QPointF(14, 14), 5, 5)
        elif tool == "line":
            painter.drawLine(QPointF(6, 21), QPointF(22, 7))
            painter.setBrush(QColor("#f97316"))
            for point in (QPointF(6, 21), QPointF(11.3, 16.3), QPointF(16.7, 11.7), QPointF(22, 7)):
                painter.drawEllipse(point, 2.4, 2.4)
        elif tool == "rectangle":
            painter.drawRect(QRectF(6, 7, 16, 14))
            painter.setBrush(QColor("#f97316"))
            for x in (9, 14, 19):
                for y in (10, 14, 18):
                    painter.drawEllipse(QPointF(x, y), 1.8, 1.8)
        elif tool == "ellipse":
            painter.drawEllipse(QRectF(5, 7, 18, 14))
            painter.setBrush(QColor("#f97316"))
            for point in (QPointF(14, 10), QPointF(10, 14), QPointF(14, 14), QPointF(18, 14), QPointF(14, 18)):
                painter.drawEllipse(point, 1.8, 1.8)
        elif tool == "paint":
            painter.setPen(QPen(QColor("#0f172a"), 1))
            for value in (8, 14, 20):
                painter.drawLine(QPointF(6, value), QPointF(22, value))
                painter.drawLine(QPointF(value, 6), QPointF(value, 22))
            painter.setBrush(QColor(self.accent_color))
            painter.setPen(QPen(QColor(self.accent_color), 1))
            for x in (8, 14, 20):
                for y in (8, 14, 20):
                    painter.drawEllipse(QPointF(x, y), 1.6, 1.6)

        painter.end()
        return QIcon(pixmap)

    def _material_icon(self, icon, size=24, color=None):
        if color is None:
            color = getattr(self, "accent_color", "#ff1493")
        pixmap = QPixmap(size, size)
        pixmap.fill(Qt.transparent)

        painter = QPainter(pixmap)
        painter.setRenderHint(QPainter.Antialiasing)
        pen = QPen(QColor(color), 2)
        pen.setCapStyle(Qt.RoundCap)
        pen.setJoinStyle(Qt.RoundJoin)
        painter.setPen(pen)
        painter.setBrush(Qt.NoBrush)

        s = float(size)
        if icon == "connect":
            painter.drawLine(QPointF(s * 0.30, s * 0.50), QPointF(s * 0.70, s * 0.50))
            painter.drawEllipse(QPointF(s * 0.28, s * 0.50), s * 0.13, s * 0.13)
            painter.drawEllipse(QPointF(s * 0.72, s * 0.50), s * 0.13, s * 0.13)
        elif icon == "disconnect":
            painter.drawLine(QPointF(s * 0.28, s * 0.62), QPointF(s * 0.62, s * 0.28))
            painter.drawLine(QPointF(s * 0.36, s * 0.36), QPointF(s * 0.20, s * 0.20))
            painter.drawLine(QPointF(s * 0.64, s * 0.64), QPointF(s * 0.80, s * 0.80))
            painter.drawEllipse(QPointF(s * 0.30, s * 0.70), s * 0.10, s * 0.10)
            painter.drawEllipse(QPointF(s * 0.70, s * 0.30), s * 0.10, s * 0.10)
        elif icon == "save":
            painter.drawRoundedRect(QRectF(s * 0.22, s * 0.18, s * 0.56, s * 0.64), 4, 4)
            painter.drawLine(QPointF(s * 0.34, s * 0.18), QPointF(s * 0.34, s * 0.40))
            painter.drawLine(QPointF(s * 0.34, s * 0.40), QPointF(s * 0.64, s * 0.40))
            painter.drawRect(QRectF(s * 0.36, s * 0.58, s * 0.28, s * 0.18))
        elif icon == "quit":
            painter.drawLine(QPointF(s * 0.35, s * 0.25), QPointF(s * 0.35, s * 0.75))
            painter.drawLine(QPointF(s * 0.35, s * 0.25), QPointF(s * 0.62, s * 0.25))
            painter.drawLine(QPointF(s * 0.35, s * 0.75), QPointF(s * 0.62, s * 0.75))
            painter.drawLine(QPointF(s * 0.55, s * 0.50), QPointF(s * 0.82, s * 0.50))
            painter.drawLine(QPointF(s * 0.70, s * 0.38), QPointF(s * 0.82, s * 0.50))
            painter.drawLine(QPointF(s * 0.70, s * 0.62), QPointF(s * 0.82, s * 0.50))
        elif icon == "measure":
            painter.drawEllipse(QRectF(s * 0.22, s * 0.22, s * 0.56, s * 0.56))
            painter.drawEllipse(QPointF(s * 0.50, s * 0.50), s * 0.08, s * 0.08)
            painter.drawLine(QPointF(s * 0.50, s * 0.12), QPointF(s * 0.50, s * 0.28))
            painter.drawLine(QPointF(s * 0.50, s * 0.72), QPointF(s * 0.50, s * 0.88))
            painter.drawLine(QPointF(s * 0.12, s * 0.50), QPointF(s * 0.28, s * 0.50))
            painter.drawLine(QPointF(s * 0.72, s * 0.50), QPointF(s * 0.88, s * 0.50))
        elif icon == "play":
            painter.setBrush(QColor(color))
            points = [
                QPointF(s * 0.34, s * 0.24),
                QPointF(s * 0.34, s * 0.76),
                QPointF(s * 0.78, s * 0.50),
            ]
            painter.drawPolygon(QPolygonF(points))

        painter.end()
        return QIcon(pixmap)

    def _build_status_bar(self):
        status_bar = QStatusBar()
        self.setStatusBar(status_bar)

        self.connection_status = QLabel("Disconnected")
        self.status_field_2 = QLabel("")
        self.status_field_3 = QLabel("")
        self.status_field_4 = QLabel("")
        self.position_status = QLabel("x: --, y: --")

        fields = [
            self.connection_status,
            self.status_field_2,
            self.status_field_3,
            self.status_field_4,
            self.position_status,
        ]
        for field in fields:
            field.setMinimumWidth(150)
            field.setFrameShape(QFrame.StyledPanel)
            field.setFrameShadow(QFrame.Sunken)
            status_bar.addPermanentWidget(field)
        self.position_status.setMinimumWidth(210)

    def _build_action_bar(self):
        box = QWidget()
        layout = QHBoxLayout(box)
        layout.setContentsMargins(12, 0, 12, 12)

        self.get_image_button = QPushButton("Measure Single")
        self.get_image_button.setObjectName("measureButton")
        self.get_image_button.setIcon(self._material_icon("measure"))
        self.start_sequence_button = QPushButton("Start Sequence")
        self.start_sequence_button.setIcon(self._material_icon("play"))

        self.get_image_button.clicked.connect(self.get_image)
        self.start_sequence_button.clicked.connect(self.start_sequence)

        layout.addWidget(self.get_image_button)
        layout.addWidget(self.start_sequence_button)

        return box

    def get_image(self):
        if not self.connected:
            self.status_field_4.setText("Connect first")
            QMessageBox.warning(self, "Measure Single", "Connect to the instrument first.")
            return
        if self._measurement_thread is not None:
            self.status_field_4.setText("Measurement in progress")
            return

        parameters = self.parameter_panel.current_parameters()
        self.status_field_2.setText(
            f"Measuring: {parameters.pixel_area_x} x {parameters.pixel_area_y} px"
        )
        self.status_field_3.setText(f"{parameters.integration_time:.1f} ms/px")
        self.status_field_4.setText("Measure Single running")
        self.get_image_button.setEnabled(False)
        self.start_sequence_button.setEnabled(False)
        self.connect_action.setEnabled(False)
        self.disconnect_action.setEnabled(False)
        QApplication.processEvents()

        self._measurement_thread = QThread(self)
        self._measurement_worker = SingleMeasurementWorker(
            self.handler,
            self.context,
            self.approach_sample,
            parameters,
        )
        self._measurement_worker.moveToThread(self._measurement_thread)
        self._measurement_thread.started.connect(self._measurement_worker.run)
        self._measurement_worker.measured.connect(self._single_measurement_succeeded)
        self._measurement_worker.failed.connect(self._single_measurement_failed)
        self._measurement_worker.finished.connect(self._measurement_thread.quit)
        self._measurement_worker.finished.connect(self._measurement_worker.deleteLater)
        self._measurement_thread.finished.connect(self._measurement_thread.deleteLater)
        self._measurement_thread.finished.connect(self._single_measurement_finished)
        self._measurement_thread.start()

    @Slot(object, str, float)
    def _single_measurement_succeeded(self, image_data, channel, elapsed_seconds):
        try:
            self.image_preview.set_image_data(image_data, channel)
        except Exception as error:
            self.status_field_4.setText("Preview failed")
            QMessageBox.warning(self, "Preview failed", str(error))
            return
        self.status_field_2.setText(
            f"Measured: {channel}"
        )
        self.status_field_3.setText(f"{elapsed_seconds / 60.0:.1f} min")
        self.status_field_4.setText("Measure Single complete")

    @Slot(str)
    def _single_measurement_failed(self, message):
        self.status_field_4.setText("Measure Single failed")
        QMessageBox.critical(self, "Measure Single failed", message)

    @Slot()
    def _single_measurement_finished(self):
        self._measurement_thread = None
        self._measurement_worker = None
        self.get_image_button.setEnabled(True)
        self.start_sequence_button.setEnabled(True)
        self.connect_action.setEnabled(not self.connected)
        self.disconnect_action.setEnabled(self.connected)

    def connect_requested(self):
        if self.connected:
            self.status_field_4.setText("Already connected")
            return
        if self._connection_thread is not None:
            self.status_field_4.setText("Connection in progress")
            return

        self.connection_status.setText("Connecting...")
        self.status_field_4.setText("")
        self.connect_action.setEnabled(False)
        self.disconnect_action.setEnabled(False)
        QApplication.processEvents()

        self._connection_thread = QThread(self)
        self._connection_worker = InstrumentConnectionWorker(
            HOST,
            FINGERPRINT,
            PATH_TO_DLL,
            CONTACT_TA_PERCENTAGE,
        )
        self._connection_worker.moveToThread(self._connection_thread)
        self._connection_thread.started.connect(self._connection_worker.run)
        self._connection_worker.connected.connect(self._connection_succeeded)
        self._connection_worker.failed.connect(self._connection_failed)
        self._connection_worker.finished.connect(self._connection_thread.quit)
        self._connection_worker.finished.connect(self._connection_worker.deleteLater)
        self._connection_thread.finished.connect(self._connection_thread.deleteLater)
        self._connection_thread.finished.connect(self._connection_finished)
        self._connection_thread.start()

    @Slot(object, object, object, object, object)
    def _connection_succeeded(
        self,
        handler,
        context,
        nea,
        approach_sample,
        depart_sample,
    ):
        self.handler = handler
        self.context = context
        self.nea = nea
        self.approach_sample = approach_sample
        self.depart_sample = depart_sample
        self.connected = True
        self.connection_status.setText("Connected")
        self.status_field_4.setText(f"Connected to {HOST}")
        self.disconnect_action.setEnabled(True)

    @Slot(str)
    def _connection_failed(self, message):
        self._clear_connection_state()
        self.connection_status.setText("Disconnected")
        self.status_field_4.setText("Connection failed")
        QMessageBox.critical(self, "Connection failed", message)

    @Slot()
    def _connection_finished(self):
        self._connection_thread = None
        self._connection_worker = None
        self.connect_action.setEnabled(not self.connected)
        self.disconnect_action.setEnabled(self.connected)

    def disconnect_requested(self):
        if not self.connected:
            self.status_field_4.setText("Already disconnected")
            return
        if self._disconnect_thread is not None:
            self.status_field_4.setText("Disconnect in progress")
            return
        if self._measurement_thread is not None:
            self.status_field_4.setText("Measurement in progress")
            return

        self.connection_status.setText("Disconnecting...")
        self.status_field_4.setText("")
        self.connect_action.setEnabled(False)
        self.disconnect_action.setEnabled(False)
        QApplication.processEvents()

        self._disconnect_thread = QThread(self)
        self._disconnect_worker = InstrumentDisconnectWorker(self.handler)
        self._disconnect_worker.moveToThread(self._disconnect_thread)
        self._disconnect_thread.started.connect(self._disconnect_worker.run)
        self._disconnect_worker.disconnected.connect(self._disconnect_succeeded)
        self._disconnect_worker.failed.connect(self._disconnect_failed)
        self._disconnect_worker.finished.connect(self._disconnect_thread.quit)
        self._disconnect_worker.finished.connect(self._disconnect_worker.deleteLater)
        self._disconnect_thread.finished.connect(self._disconnect_thread.deleteLater)
        self._disconnect_thread.finished.connect(self._disconnect_finished)
        self._disconnect_thread.start()

    @Slot()
    def _disconnect_succeeded(self):
        self._clear_connection_state()
        self.connection_status.setText("Disconnected")
        self.status_field_4.setText("Disconnected")

    @Slot(str)
    def _disconnect_failed(self, message):
        QMessageBox.warning(self, "Disconnect warning", message)

    @Slot()
    def _disconnect_finished(self):
        self._disconnect_thread = None
        self._disconnect_worker = None
        self.connect_action.setEnabled(not self.connected)
        self.disconnect_action.setEnabled(self.connected)

    def _clear_connection_state(self):
        self.handler = None
        self.context = None
        self.nea = None
        self.approach_sample = None
        self.depart_sample = None
        self.connected = False

    def save_parameters(self):
        self.status_field_4.setText("Parameters saved")

    def start_sequence(self):
        active_tab = self.parameter_panel.active_tab_name()
        self.status_field_2.setText(f"Start: {active_tab}")
        self.status_field_3.setText("")
        QMessageBox.information(
            self,
            "Start sequence",
            f"Active tab: {active_tab}",
        )


def main():
    app = QApplication(sys.argv)
    window = StepScanGui()
    window.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
