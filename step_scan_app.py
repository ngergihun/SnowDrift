#!/usr/bin/env python
# coding: utf-8

"""
GUI scaffold for the whitelight step-scan workflow.

The microscope measurement stack is imported lazily when connecting, so the GUI
can still open on machines without the neaSNOM SDK.
"""

import sys
import math
from pathlib import Path
from dataclasses import dataclass, replace

import numpy as np
from PySide6.QtCore import QLocale, QObject, QPoint, QPointF, QThread, QRectF, Qt, QTimer, Signal, Slot
from PySide6.QtGui import (
    QAction, QBrush, QColor, QIcon, QImage, QKeySequence, QShortcut, QLinearGradient, QPainter, QPainterPath, QPen, QPixmap, QPolygonF, QRegion,
)
from PySide6.QtWidgets import (
    QApplication,
    QAbstractItemView,
    QAbstractSpinBox,
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QFrame,
    QGridLayout,
    QGroupBox,
    QListWidget,
    QListWidgetItem,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSplitter,
    QSpinBox,
    QStatusBar,
    QStyle,
    QTabWidget,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from scan_control import CustomWhiteLightScan, neaSNOM
from step_scan_style import STYLE_ACCENTS, THEMES, material_style

try:
    import pyqtgraph as pg
except ImportError:
    pg = None

try:
    from pySNOM.images import BackgroundPolyFit, LineLevel
except ImportError:
    BackgroundPolyFit = None
    LineLevel = None


HOST = "nea-server"
FINGERPRINT = "af3b0d0f-cdbb-4555-9bdb-6fe200b64b51"
PATH_TO_DLL = ""
CONTACT_TA_PERCENTAGE = 0.8
INPUT_WIDTH = 92
PAIR_INPUT_WIDTH = 84
LEFT_PANEL_WIDTH = 520
MIN_OVERLAY_SPACING_UM = 0.005
DEFAULT_OVERLAY_POINT_COUNT = 4
PAINT_GRID_SPACING_UM = 0.05
# Columns of nano-FTIR data that are axes or indices, not signal channels.
SPECTRUM_AXIS_COLUMNS = {"Wavenumber", "Row", "Column", "Omega", "Run", "Depth", "M"}
DEFAULT_SPECTRUM_CHANNEL = "O2A"


class InstrumentConnectionWorker(QObject):
    connected = Signal(object, object, object, object, object)
    failed = Signal(str)
    finished = Signal()

    def __init__(self, host, fingerprint, path_to_dll):
        super().__init__()
        self.host = host
        self.fingerprint = fingerprint
        self.path_to_dll = path_to_dll

    @Slot()
    def run(self):
        try:
            handler = neaSNOM(self.path_to_dll, self.fingerprint, self.host)
            handler.connect_to_sensor()
        except Exception as error:
            self.failed.emit(str(error))
        else:
            self.connected.emit(
                handler,
                handler.context,
                handler.nea,
                handler.approach_sample,
                handler.depart_sample,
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
                self.handler.close(depart=True)
        except Exception as error:
            try:
                self.handler.close()
            except Exception as fallback_error:
                self.failed.emit(f"{error}\n\nFallback disconnect failed: {fallback_error}")
            else:
                self.failed.emit(f"{error}\n\nFallback SDK disconnect completed.")
                self.disconnected.emit()
        else:
            self.disconnected.emit()
        finally:
            self.finished.emit()


class SingleMeasurementWorker(QObject):
    measured = Signal(object, float)
    failed = Signal(str)
    finished = Signal()

    def __init__(
        self, handler, context, approach_sample, parameters, *, overview=False, reference=False,
        fourier_parameters=None,
    ):
        super().__init__()
        self.fourier_parameters = fourier_parameters
        self.handler = handler
        self.context = context
        self.approach_sample = approach_sample
        self.parameters = parameters
        self.overview = overview
        self.reference = reference

    @Slot()
    def run(self):
        try:
            from time import time

            if self.handler is None or not self.handler.connected:
                raise ConnectionError("Instrument is not connected.")

            if self.fourier_parameters is not None:
                self._run_fourier_scan()
                return

            default_parameters = self.context.Logic.DefaultScanParameters.Spawn()
            custom_scan = self.overview or self.reference
            label = "Reference" if self.reference else "Overview" if self.overview else "Single"
            mirror_position = (
                self.parameters.mirror_position if custom_scan
                else self.parameters.ifg_start_pos
            )
            scan_name = f"{label}_WL_{mirror_position:.3f}_um"
            scan_parameters = dict(
                Name=scan_name,
                PhysicalOffsetX=self.parameters.scanner_position_x,
                PhysicalOffsetY=self.parameters.scanner_position_y,
                PhysicalSizeX=self.parameters.scan_area_x,
                PhysicalSizeY=self.parameters.scan_area_y,
                TargetResolutionWidth=self.parameters.pixel_area_x,
                TargetResolutionHeight=self.parameters.pixel_area_y,
                Angle=math.radians(self.parameters.rotation) if custom_scan else self.parameters.rotation,
                TargetMillisecondsPerPixel=self.parameters.integration_time,
                LaserSourceTargetWavelength=default_parameters.LaserSourceTargetWavelength,
            )
            scan_module = getattr(self.handler, "scan", None)
            if not custom_scan and scan_module is None:
                from nea_tools.logic import scan as scan_module

            if not custom_scan and hasattr(scan_module, "Whitelight"):
                measurement = scan_module.Whitelight(
                    PhysicalRangeM=(mirror_position, mirror_position),
                    **scan_parameters,
                )
            else:
                measurement = CustomWhiteLightScan(
                    self.handler,
                    mirror_position,
                    **scan_parameters,
                )

            start = time()
            if self.approach_sample is not None:
                self.approach_sample(CONTACT_TA_PERCENTAGE)

            with measurement as white_light:
                white_light.scan()
                white_light.wait_for_scan()
                if custom_scan and not white_light.is_completed:
                    name = "Reference" if self.reference else "Overview Map"
                    raise RuntimeError(f"{name} scan did not complete.")
                data = white_light.data

            if not data:
                raise RuntimeError("Scan finished, but no data was returned.")

            self.measured.emit(data, time() - start)
        except Exception as error:
            self.failed.emit(str(error))
        finally:
            self.finished.emit()


    def _run_fourier_scan(self):
        from time import time

        import Nea.Client.SharedDefinitions as nea

        rapid = self.fourier_parameters
        default_parameters = self.context.Logic.DefaultScanParameters.Spawn()
        scan_module = getattr(self.handler, "scan", None)
        if scan_module is None:
            from nea_tools.logic import scan as scan_module

        measurement = scan_module.Fourier(
            Name="Single_Fourier",
            PhysicalOffsetX=self.parameters.scanner_position_x,
            PhysicalOffsetY=self.parameters.scanner_position_y,
            PhysicalSizeX=0,
            PhysicalSizeY=0,
            TargetResolutionWidth=1,
            TargetResolutionHeight=1,
            Angle=self.parameters.rotation,
            TargetMillisecondsPerPixel=rapid["integration_time"],
            LaserSourceTargetWavelength=default_parameters.LaserSourceTargetWavelength,
            PhysicalRangeM=nea.Range.FromOffsetAndLength(
                rapid["interferometer_center"], rapid["interferometer_distance"]
            ),
            ResolutionDepth=rapid["spectral_pixels"],
            DepthRuns=rapid["averaging"],
        )

        start = time()
        if self.approach_sample is not None:
            self.approach_sample(CONTACT_TA_PERCENTAGE)
        with measurement as fourier:
            fourier.scan()
            fourier.wait_for_scan()
            data = fourier.data
            spectra = getattr(fourier, "spectra", None)
        if not data:
            raise RuntimeError("Scan finished, but no data was returned.")
        self.measured.emit({"interferograms": data, "spectra": spectra}, time() - start)


@dataclass
class BasicScanParameters:
    scanner_position_x: float = 50.0
    scanner_position_y: float = 50.0
    scan_area_x: float = 1.0
    scan_area_y: float = 1.0
    pixel_area_x: int = 67
    pixel_area_y: int = 67
    integration_time: float = 9.8
    rotation: float = 0.0
    name: str = ""

@dataclass
class WhiteLightScanParameters(BasicScanParameters):
    mirror_position: float = 800.0

@dataclass
class RapidScanPointParameters:
    """Rapid (nano-FTIR) scan settings for one point of the image overlays."""
    position_x: float
    position_y: float
    interferometer_center: float
    interferometer_distance: float
    spectral_resolution: float
    pixels_spectral_bandwidth: int
    averaging: int
    integration_time: float
    name: str = ""


@dataclass
class StepScanParameters(WhiteLightScanParameters):
    purge_delay: int = 1
    ifg_start_pos: float = 800.0
    ifg_end_pos: float = 0.0
    num_scans: int = 800
    restart_ifg_start_pos: float = 400.0
    restart_ifg_end_pos: float = 0.0


SIMULATED_OVERVIEW_FILE = Path(__file__).resolve().parent / "test_image.gwy"
SIMULATED_SPECTRUM_FILE = (
    Path(__file__).resolve().parent
    / "test_spectrumdata"
    / "2025-02-01 210211 NF S TiO2-Ta2O5-850-air-s1-dark"
    / "2025-02-01 210211 NF S NORM TiO2-Ta2O5-850-air-s1-dark Spectra.txt"
)
DEFAULT_VIEW_SIZE_UM = 5.0
MIN_VIEW_SIZE_UM = 0.05
MAX_VIEW_SIZE_UM = 100.0


if pg is not None:

    class RoundedPlotWidget(pg.PlotWidget):
        RADIUS = 10

        def resizeEvent(self, event):
            super().resizeEvent(event)
            path = QPainterPath()
            path.addRoundedRect(QRectF(self.rect()), self.RADIUS, self.RADIUS)
            self.setMask(QRegion(path.toFillPolygon().toPolygon()))


class ImagePreview(QWidget):
    """Image panel with physical axes and editable measurement overlays."""

    mouse_position_changed = Signal(str)
    scan_region_selected = Signal(object)
    reference_area_deleted = Signal()
    overlay_drawn = Signal()
    points_changed = Signal(object)
    color_range_changed = Signal(float, float)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setLocale(QLocale.c())
        self.parameters = StepScanParameters()
        self.image_parameters = None
        self.image = None
        self.image_channel = ""
        self.image_range = None
        self.image_data = None
        self.data_range = None
        self.colormap_name = "gray"
        self.manual_range = None
        self._lut = None
        self.theme_background = QColor("#1e1e1e")
        self.theme_text = QColor("#cccccc")
        self.axis_color = QColor("#a6a6a6")
        self.axis_line_color = QColor("#737373")
        self.tip_position = QPointF(50.0, 50.0)
        self.tip_marker_scale = 1.0
        self.active_tool = None
        self.sticky_tool = False
        self.overlay_editing_enabled = False
        self.reference_editing_enabled = False
        self.overlays = []
        self._reported_points = []
        self.highlighted_points = []
        self._next_point_number = 1
        self._defer_default_names = False
        self.reference_overlay = None
        self.selected_overlay = None
        self.drag_mode = None
        self.drag_anchor = None
        self.drag_original = None
        self.drawing_overlay = None
        self.default_view_center = QPointF(50.0, 50.0)
        self.default_view_size = DEFAULT_VIEW_SIZE_UM
        self.view_center = QPointF(self.default_view_center)
        self.view_size = self.default_view_size
        self.pan_last = None
        self.setMouseTracking(True)
        self.setMinimumSize(200, 100)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

    def set_theme_colors(self, colors):
        self.theme_background = QColor(colors["background"])
        self.theme_text = QColor(colors["text"])
        self.axis_color = QColor(colors["axis"])
        self.axis_line_color = QColor(colors["axis_line"])
        self.update()

    def set_parameters(self, parameters):
        self.parameters = parameters
        self.update()

    def set_image_parameters(self, parameters):
        self.image_parameters = parameters
        self.default_view_center = QPointF(
            parameters.scanner_position_x, parameters.scanner_position_y
        )
        self.default_view_size = min(
            max(max(parameters.scan_area_x, parameters.scan_area_y), MIN_VIEW_SIZE_UM),
            MAX_VIEW_SIZE_UM,
        )
        self.reset_view()

    def set_tip_position(self, x, y):
        if not math.isfinite(x) or not math.isfinite(y):
            raise ValueError("Tip position coordinates must be finite.")
        self.tip_position = QPointF(x, y)
        self.update()

    def set_tip_marker_scale(self, scale):
        if not math.isfinite(scale) or scale <= 0:
            raise ValueError("Tip marker scale must be finite and positive.")
        self.tip_marker_scale = scale
        self.update()

    def set_image_data(self, data, channel):
        array = np.squeeze(np.asarray(data, dtype=float))
        if array.ndim != 2:
            raise ValueError(f"Expected 2D image data, got shape {array.shape}.")
        finite = array[np.isfinite(array)]
        if finite.size == 0:
            raise ValueError("Image data contains no finite values.")
        self.image_data = array
        self.image_channel = channel
        self.data_range = (float(finite.min()), float(finite.max()))
        self._rebuild_image()

    def set_colormap(self, name):
        from cmap import Colormap

        samples = np.asarray(Colormap(name)(np.linspace(0.0, 1.0, 256)), dtype=float)
        self._lut = (samples[:, :3] * 255).astype(np.uint8)
        self.colormap_name = name
        self._rebuild_image()

    def set_color_range(self, low, high):
        """Set a manual color scale; None restores the automatic data range."""
        if low is None or high is None:
            self.manual_range = None
        elif high > low:
            self.manual_range = (float(low), float(high))
        else:
            return
        self._rebuild_image()

    def _rebuild_image(self):
        if self._lut is None:
            self.set_colormap(self.colormap_name)
            return
        if self.image_data is None:
            self.update()
            return
        low, high = self.manual_range or self.data_range
        self.image_range = (low, high)
        if high <= low:
            index = np.zeros(self.image_data.shape, dtype=np.intp)
        else:
            scaled = (np.nan_to_num(self.image_data, nan=low) - low) / (high - low)
            index = np.clip(scaled * 255.0, 0, 255).astype(np.intp)
        rgb = np.ascontiguousarray(self._lut[index])
        height, width, _ = rgb.shape
        self.image = QImage(rgb.data, width, height, width * 3, QImage.Format_RGB888).copy()
        self.color_range_changed.emit(low, high)
        self.update()

    def set_active_tool(self, tool):
        self.active_tool = tool
        self.selected_overlay = None
        self.drag_mode = None
        self.drawing_overlay = None
        self.sticky_tool = False
        self.update()

    def _finish_tool(self):
        if not self.sticky_tool:
            self.active_tool = None

    def set_overlay_editing_enabled(self, enabled):
        self.overlay_editing_enabled = enabled
        if not enabled:
            self.selected_overlay = None
            self.drag_mode = None
            self.drawing_overlay = None
            self.update()

    def _canvas_rect(self):
        available = QRectF(72, 24, self.width() - 158, self.height() - 78)
        side = max(min(available.width(), available.height()), 1.0)
        left = available.right() - side
        top = available.top() + (available.height() - side) / 2.0
        return QRectF(left, top, side, side)

    def _physical_bounds(self):
        half = self.view_size / 2.0
        return (
            self.view_center.x() - half,
            self.view_center.x() + half,
            self.view_center.y() - half,
            self.view_center.y() + half,
        )

    def _clamp_view(self):
        half = self.view_size / 2.0
        self.view_center = QPointF(
            min(max(self.view_center.x(), half), MAX_VIEW_SIZE_UM - half),
            min(max(self.view_center.y(), half), MAX_VIEW_SIZE_UM - half),
        )

    def reset_view(self):
        self.view_center = QPointF(self.default_view_center)
        self.view_size = self.default_view_size
        self._clamp_view()
        self.update()

    def zoom_view(self, factor, anchor=None):
        new_size = min(max(self.view_size * factor, MIN_VIEW_SIZE_UM), MAX_VIEW_SIZE_UM)
        factor = new_size / self.view_size
        if anchor is None:
            anchor = self.view_center
        self.view_center = QPointF(
            anchor.x() + (self.view_center.x() - anchor.x()) * factor,
            anchor.y() + (self.view_center.y() - anchor.y()) * factor,
        )
        self.view_size = new_size
        self._clamp_view()
        self.update()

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
        if kind == "scan_region":
            return []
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

    def _hit_test(self, screen_point, reference_only=False):
        for index in range(len(self.overlays) - 1, -1, -1):
            overlay = self.overlays[index]
            kind = overlay["type"]
            if reference_only and overlay is not self.reference_overlay:
                continue
            if self.active_tool == "scan_region" and kind != "scan_region":
                continue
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
            if kind in ("rectangle", "scan_region") and left <= phys.x() <= right and bottom <= phys.y() <= top:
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

    def _active_points(self, overlay):
        """Generated points of an overlay, minus the ones deleted from the point list."""
        excluded = overlay.get("excluded")
        points = self._generated_points(overlay)
        if not excluded:
            return points
        return [point for index, point in enumerate(points) if index not in excluded]

    @staticmethod
    def _reset_excluded_points(overlay):
        # Exclusions are indices into the generated grid; they lose their
        # meaning once the grid is resized or re-spaced. Names are kept by
        # index (see _assign_default_names), so a grown grid keeps its names.
        overlay.pop("excluded", None)

    def _assign_default_names(self):
        """Give every unnamed point the next default name: P1, P2, ...

        The counter only grows, so a name is never reused while points exist;
        it starts again from P1 once no points are left. Naming waits while an
        overlay is being dragged or re-spaced, so intermediate grids do not use
        up numbers.
        """
        if self.drag_mode is not None or self._defer_default_names:
            return
        has_points = False
        for overlay in self.overlays:
            count = len(self._generated_points(overlay))
            names = overlay.get("names")
            if names:
                for index in [index for index in names if index >= count]:
                    del names[index]
            excluded = overlay.get("excluded", ())
            for index in range(count):
                if index in excluded:
                    continue
                has_points = True
                if names is None or index not in names:
                    names = overlay.setdefault("names", {})
                    names[index] = f"P{self._next_point_number}"
                    self._next_point_number += 1
        if not has_points:
            self._next_point_number = 1

    def _point_sources(self):
        """(overlay, generated index) for every listed point, in list order."""
        sources = []
        for overlay in self.overlays:
            excluded = overlay.get("excluded", ())
            for index in range(len(self._generated_points(overlay))):
                if index not in excluded:
                    sources.append((overlay, index))
        return sources

    def overlay_points(self):
        points = []
        for overlay in self.overlays:
            points.extend((point.x(), point.y()) for point in self._active_points(overlay))
        return points

    def overlay_point_records(self):
        """(x, y, name) for every listed point, in the order of overlay_points()."""
        records = []
        for overlay in self.overlays:
            excluded = overlay.get("excluded", ())
            names = overlay.get("names", {})
            for index, point in enumerate(self._generated_points(overlay)):
                if index not in excluded:
                    records.append((point.x(), point.y(), names.get(index, "")))
        return records

    def set_point_name(self, flat_index, name):
        """Name a point by its position in overlay_points()."""
        sources = self._point_sources()
        if not 0 <= flat_index < len(sources):
            return
        overlay, point_index = sources[flat_index]
        # An empty name is kept as such, so a cleared name is not replaced by
        # a default one.
        overlay.setdefault("names", {})[point_index] = name
        self._notify_points()

    def delete_points(self, indices):
        """Remove points by their position in overlay_points().

        A single-point overlay is removed outright; a point generated by a line,
        rectangle or ellipse is excluded from that overlay's grid, and the
        overlay is removed once none of its points remain.
        """
        sources = self._point_sources()
        removed_overlays = []
        for flat_index in sorted(set(indices)):
            if not 0 <= flat_index < len(sources):
                continue
            overlay, point_index = sources[flat_index]
            if overlay["type"] == "point":
                removed_overlays.append(overlay)
                continue
            excluded = overlay.setdefault("excluded", set())
            excluded.add(point_index)
            if len(excluded) >= len(self._generated_points(overlay)):
                removed_overlays.append(overlay)
        if removed_overlays:
            selected = (
                self.overlays[self.selected_overlay]
                if self.selected_overlay is not None and 0 <= self.selected_overlay < len(self.overlays)
                else None
            )
            self.overlays = [
                overlay for overlay in self.overlays
                if not any(overlay is removed for removed in removed_overlays)
            ]
            self.selected_overlay = next(
                (index for index, overlay in enumerate(self.overlays) if overlay is selected),
                None,
            )
            self.drag_mode = None
        self.highlighted_points = []
        self.update()
        self._notify_points()

    def set_highlighted_points(self, indices):
        """Mark points (positions in overlay_points()) chosen in the point list."""
        self.highlighted_points = sorted(set(indices))
        self.update()

    def _notify_points(self):
        self._assign_default_names()
        records = self.overlay_point_records()
        if records != self._reported_points:
            self._reported_points = records
            self.points_changed.emit(records)

    def delete_selected_overlay(self):
        if self.selected_overlay is None:
            return
        reference_deleted = False
        if 0 <= self.selected_overlay < len(self.overlays):
            if self.overlays[self.selected_overlay] is self.reference_overlay:
                self.reference_overlay = None
                reference_deleted = True
            del self.overlays[self.selected_overlay]
        self.selected_overlay = None
        self.drag_mode = None
        self.drawing_overlay = None
        self.update()
        if reference_deleted:
            self.reference_area_deleted.emit()

    def clear_overlays(self):
        self.overlays = [
            overlay for overlay in self.overlays if overlay is self.reference_overlay
        ]
        self.selected_overlay = None
        self.drag_mode = None
        self.drawing_overlay = None
        self.update()

    def set_reference_area(self, parameters):
        if self.reference_overlay is None:
            return
        x, y = parameters.scanner_position_x, parameters.scanner_position_y
        half_x, half_y = parameters.scan_area_x / 2, parameters.scan_area_y / 2
        self.reference_overlay["points"] = [
            QPointF(x - half_x, y - half_y),
            QPointF(x + half_x, y + half_y),
        ]
        self.update()

    def accept_reference_area(self, parameters):
        if self.selected_overlay is None:
            return
        overlay = self.overlays[self.selected_overlay]
        if overlay["type"] != "scan_region":
            return
        if self.reference_overlay is not None and self.reference_overlay is not overlay:
            for index, previous in enumerate(self.overlays):
                if previous is self.reference_overlay:
                    del self.overlays[index]
                    if index < self.selected_overlay:
                        self.selected_overlay -= 1
                    break
        self.reference_overlay = overlay
        self.set_reference_area(parameters)

    def reject_reference_area(self):
        if self.selected_overlay is None:
            return
        overlay = self.overlays[self.selected_overlay]
        if overlay is self.drawing_overlay:
            del self.overlays[self.selected_overlay]
            self.selected_overlay = None
        elif overlay is self.reference_overlay and self.drag_original is not None:
            overlay["points"] = self.drag_original
        self.update()

    def _paint_overlay_grid(self, overlay):
        if overlay["type"] in ("point", "scan_region"):
            return
        if overlay["type"] == "line":
            overlay["spacing"] = PAINT_GRID_SPACING_UM
        else:
            overlay["spacing_x"] = PAINT_GRID_SPACING_UM
            overlay["spacing_y"] = PAINT_GRID_SPACING_UM
        self._reset_excluded_points(overlay)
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
        dialog.setLocale(QLocale.c())
        dialog.setWindowTitle("Point spacing")
        layout = QFormLayout(dialog)
        original_spacing = {
            "spacing": overlay.get("spacing"),
            "spacing_x": overlay.get("spacing_x"),
            "spacing_y": overlay.get("spacing_y"),
            "excluded": overlay.get("excluded"),
            "names": overlay.get("names"),
        }

        def um_to_nm(value):
            return max(value, MIN_OVERLAY_SPACING_UM) * 1000.0

        def apply_spacing():
            spacing_keys = ("spacing",) if overlay["type"] == "line" else ("spacing_x", "spacing_y")
            before = [overlay.get(key) for key in spacing_keys]
            if overlay["type"] == "line":
                overlay["spacing"] = max(dx_input.value() / 1000.0, MIN_OVERLAY_SPACING_UM)
            else:
                overlay["spacing_x"] = max(dx_input.value() / 1000.0, MIN_OVERLAY_SPACING_UM)
                overlay["spacing_y"] = max(dy_input.value() / 1000.0, MIN_OVERLAY_SPACING_UM)
            if [overlay.get(key) for key in spacing_keys] != before:
                self._reset_excluded_points(overlay)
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
        self._defer_default_names = True
        try:
            result = dialog.exec()
        finally:
            self._defer_default_names = False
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
        painter.setPen(QPen(self.axis_line_color, 1))
        painter.drawLine(canvas.left(), canvas.bottom(), canvas.right(), canvas.bottom())
        painter.drawLine(canvas.left(), canvas.top(), canvas.left(), canvas.bottom())

        x_min, x_max, y_min, y_max = self._physical_bounds()
        tick_count = 5
        painter.setPen(self.axis_color)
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
        for point in self._active_points(overlay):
            screen = self._phys_to_screen(point)
            painter.drawEllipse(screen, 3.3, 3.3)

    def _draw_highlighted_points(self, painter):
        if not self.highlighted_points:
            return
        points = self.overlay_points()
        painter.setPen(QPen(QColor("#facc15"), 2))
        painter.setBrush(Qt.NoBrush)
        for index in self.highlighted_points:
            if 0 <= index < len(points):
                painter.drawEllipse(self._phys_to_screen(QPointF(*points[index])), 8, 8)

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
            if kind in ("rectangle", "scan_region"):
                painter.drawRect(rect)
            else:
                painter.drawEllipse(rect)
            self._draw_overlay_points(painter, overlay)

        if selected:
            self._draw_handles(painter, overlay)

    def _draw_tip_position_marker(self, painter, canvas):
        if self.parameters.scan_area_x <= 0 or self.parameters.scan_area_y <= 0:
            return
        position = self._phys_to_screen(self.tip_position)
        if not canvas.contains(position):
            return
        painter.save()
        painter.setClipRect(canvas)
        painter.translate(position)
        painter.scale(self.tip_marker_scale, self.tip_marker_scale)
        painter.setBrush(Qt.NoBrush)
        segments = [
            (-27, 0, -10, 0), (10, 0, 27, 0),
            (0, -27, 0, -10), (0, 10, 0, 27),
            (-5, 0, 5, 0), (0, -5, 0, 5),
        ]
        for x in (-1, 1):
            for y in (-1, 1):
                segments.extend([
                    (x * 8, y * 8, x * 4, y * 8),
                    (x * 8, y * 8, x * 8, y * 4),
                ])
        painter.setPen(QPen(QColor("#ff0000"), 3))
        painter.drawEllipse(QPointF(0, 0), 28, 28)
        painter.setPen(QPen(QColor("#ff0000"), 1.5))
        for x1, y1, x2, y2 in segments:
            painter.drawLine(QPointF(x1, y1), QPointF(x2, y2))
        painter.restore()

    def paintEvent(self, event):
        super().paintEvent(event)

        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)

        canvas = self._canvas_rect()

        painter.fillRect(self.rect(), self.theme_background)
        painter.fillRect(canvas, self.theme_background)
        painter.save()
        painter.setClipRect(canvas)
        if self.image is not None:
            geometry = self.image_parameters or self.parameters
            x_half = geometry.scan_area_x / 2.0
            y_half = geometry.scan_area_y / 2.0
            top_left = self._phys_to_screen(QPointF(
                geometry.scanner_position_x - x_half,
                geometry.scanner_position_y + y_half,
            ))
            bottom_right = self._phys_to_screen(QPointF(
                geometry.scanner_position_x + x_half,
                geometry.scanner_position_y - y_half,
            ))
            painter.drawImage(QRectF(top_left, bottom_right), self.image)
        painter.restore()

        grid_value = 0 if self.image is None and self.theme_background.lightness() > 127 else 255
        grid_color = QColor(grid_value, grid_value, grid_value, 34)
        grid_pen = QPen(grid_color, 1)
        painter.setPen(grid_pen)
        grid_count = 10
        for index in range(1, grid_count):
            x = canvas.left() + canvas.width() * index / grid_count
            y = canvas.top() + canvas.height() * index / grid_count
            painter.drawLine(x, canvas.top(), x, canvas.bottom())
            painter.drawLine(canvas.left(), y, canvas.right(), y)

        self._draw_tip_position_marker(painter, canvas)
        painter.save()
        painter.setClipRect(canvas.adjusted(-6, -6, 6, 6))
        for index, overlay in enumerate(self.overlays):
            self._draw_overlay(painter, overlay, index == self.selected_overlay)
        if self.drawing_overlay is not None:
            self._draw_overlay(painter, self.drawing_overlay, True)
        self._draw_highlighted_points(painter)
        painter.restore()
        if self.selected_overlay is not None:
            self._draw_delete_x(painter)

        painter.setPen(self.theme_text)
        painter.drawText(
            canvas.adjusted(14, 14, -14, -14),
            Qt.AlignTop | Qt.AlignLeft,
            self.image_channel or "Image preview",
        )
        self._draw_axes(painter, canvas)
        self._draw_colorbar(painter, canvas)
        QTimer.singleShot(0, self._notify_points)

    def _draw_colorbar(self, painter, canvas):
        if self.image is None or self.image_range is None:
            return
        low, high = self.image_range
        bar = QRectF(canvas.right() + 10, canvas.top(), 14, canvas.height())
        gradient = QLinearGradient(bar.topLeft(), bar.bottomLeft())
        if self._lut is not None:
            for position in np.linspace(0.0, 1.0, 17):
                r, g, b = self._lut[int(round((1.0 - position) * 255))]
                gradient.setColorAt(float(position), QColor(int(r), int(g), int(b)))
        painter.setPen(Qt.NoPen)
        painter.setBrush(QBrush(gradient))
        painter.drawRect(bar)
        painter.setBrush(Qt.NoBrush)
        painter.setPen(QPen(self.axis_line_color, 1))
        painter.drawRect(bar)
        painter.setPen(self.axis_color)
        metrics = painter.fontMetrics()
        peak = max(abs(low), abs(high))
        exponent = math.floor(math.log10(peak)) if peak > 0 else 0
        if -3 <= exponent <= 3:
            exponent = 0
        scale = 10.0 ** exponent
        if exponent:
            painter.drawText(QPointF(bar.left(), bar.top() - 6), f"\u00d710^{exponent}")
        for fraction in (0.0, 0.25, 0.5, 0.75, 1.0):
            y = bar.bottom() - fraction * bar.height()
            painter.drawLine(QPointF(bar.right(), y), QPointF(bar.right() + 4, y))
            text = f"{(low + fraction * (high - low)) / scale:.3g}"
            painter.drawText(
                QPointF(bar.right() + 7, y + metrics.ascent() / 2.0 - 1), text
            )

    def mouseMoveEvent(self, event):
        canvas = self._canvas_rect()
        if self.pan_last is not None:
            scale = self.view_size / canvas.width()
            delta = event.position() - self.pan_last
            self.pan_last = event.position()
            self.view_center = QPointF(
                self.view_center.x() - delta.x() * scale,
                self.view_center.y() + delta.y() * scale,
            )
            self._clamp_view()
            self.update()
            return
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
                self._reset_excluded_points(overlay)
            elif self.drag_mode == "line_end":
                overlay["points"] = [QPointF(self.drag_original[0]), current]
                self._reset_excluded_points(overlay)
            elif self.drag_mode.startswith("corner_"):
                self._reset_excluded_points(overlay)
                original_overlay = {"points": self.drag_original}
                corners = self._rect_corners(original_overlay)
                corner_index = int(self.drag_mode.split("_")[1])
                opposite = corners[(corner_index + 2) % 4]
                overlay["points"] = [opposite, current]
            self.update()

    def _start_pan(self, position):
        self.pan_last = position
        self.setCursor(Qt.ClosedHandCursor)

    def mousePressEvent(self, event):
        if event.button() == Qt.RightButton:
            self.reset_view()
            return
        if event.button() == Qt.MiddleButton:
            self._start_pan(event.position())
            return
        if event.button() != Qt.LeftButton:
            return
        reference_only = not self.overlay_editing_enabled and self.reference_editing_enabled
        if not self.overlay_editing_enabled and not reference_only:
            self._start_pan(event.position())
            return
        if not self._canvas_rect().contains(event.position()):
            return

        if self.selected_overlay is not None and self._selected_delete_rect().contains(event.position()):
            self.delete_selected_overlay()
            return

        index, mode = self._hit_test(event.position(), reference_only=reference_only)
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

        if reference_only:
            self.selected_overlay = None
            self._start_pan(event.position())
            self.update()
            return

        phys = self._screen_to_phys(event.position())
        if self.active_tool == "point":
            self.overlays.append({"type": "point", "points": [phys]})
            self.selected_overlay = len(self.overlays) - 1
            self._finish_tool()
            self.overlay_drawn.emit()
            self.update()
        elif self.active_tool in ("line", "rectangle", "ellipse", "scan_region"):
            self.drawing_overlay = {
                "type": self.active_tool,
                "points": [phys, QPointF(phys)],
            }
        else:
            self._start_pan(event.position())

    def mouseReleaseEvent(self, event):
        if self.pan_last is not None and event.button() in (Qt.LeftButton, Qt.MiddleButton):
            self.pan_last = None
            self.unsetCursor()
            return
        if event.button() != Qt.LeftButton:
            return

        if self.drawing_overlay is not None:
            points = self.drawing_overlay["points"]
            is_scan_region = self.drawing_overlay["type"] == "scan_region"
            valid_region = not is_scan_region or all(self._area_size(self.drawing_overlay))
            if valid_region and self._point_distance(self._phys_to_screen(points[0]), self._phys_to_screen(points[1])) > 4:
                self._initialize_overlay_spacing(self.drawing_overlay)
                self.overlays.append(self.drawing_overlay)
                self.selected_overlay = len(self.overlays) - 1
                if is_scan_region:
                    self._emit_scan_region(self.drawing_overlay)
                else:
                    self._finish_tool()
                    self.overlay_drawn.emit()
            self.drawing_overlay = None
        elif self.drag_mode is not None and self.selected_overlay is not None:
            overlay = self.overlays[self.selected_overlay]
            if overlay["type"] == "scan_region" and overlay["points"] != self.drag_original:
                if all(self._area_size(overlay)):
                    self._emit_scan_region(overlay)
                else:
                    overlay["points"] = self.drag_original

        self.drag_mode = None
        self.drag_anchor = None
        self.drag_original = None
        self.update()

    def _emit_scan_region(self, overlay):
        left, right, bottom, top = self._normalized_rect(overlay)
        parameters = replace(
            self.parameters,
            scanner_position_x=(left + right) / 2.0,
            scanner_position_y=(bottom + top) / 2.0,
            scan_area_x=right - left,
            scan_area_y=top - bottom,
        )
        self.scan_region_selected.emit(parameters)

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

        if overlay["type"] in ("point", "scan_region"):
            return
        self._show_spacing_dialog(overlay, event.globalPosition())

    def wheelEvent(self, event):
        if event.angleDelta().y() == 0:
            return
        canvas = self._canvas_rect()
        anchor = (
            self._screen_to_phys(event.position())
            if canvas.contains(event.position())
            else None
        )
        self.zoom_view(0.95 ** (event.angleDelta().y() / 120.0), anchor)
        event.accept()


def read_simulated_overview(path, settings):
    """Build channel arrays and measurement parameters from a Gwyddion file."""
    from pySNOM.readers import GwyReader

    fields = GwyReader(str(path)).read()
    data = {}
    geometry = None
    for name, field in fields.items():
        if not name.endswith(" raw"):
            continue
        data[name[: -len(" raw")]] = np.asarray(field["data"], dtype=float).reshape(
            field["yres"], field["xres"]
        )
        geometry = geometry or field
    if not data:
        raise ValueError("No raw channels found in the file.")

    to_um = 1e6
    parameters = replace(
        settings,
        scanner_position_x=(geometry["xoff"] + geometry["xreal"] / 2.0) * to_um,
        scanner_position_y=(geometry["yoff"] + geometry["yreal"] / 2.0) * to_um,
        scan_area_x=geometry["xreal"] * to_um,
        scan_area_y=geometry["yreal"] * to_um,
        pixel_area_x=int(geometry["xres"]),
        pixel_area_y=int(geometry["yres"]),
    )
    return data, parameters


def read_simulated_spectrum(path):
    """Read a neaSNOM spectrum file into the result format of a Fourier scan."""
    from pySNOM.readers import NeaSpectralReader

    data, _ = NeaSpectralReader(str(path)).read()
    spectra = {name: np.asarray(values, dtype=float) for name, values in data.items()}
    if not any(name not in SPECTRUM_AXIS_COLUMNS for name in spectra):
        raise ValueError("No spectral channels found in the file.")
    return {"interferograms": None, "spectra": spectra}


def style_combo_popup(combo, colors, highlight):
    """Theme the dropdown list of a combo box, which Qt draws in a separate window."""
    combo.view().setStyleSheet(
        f"QListView {{ background-color: {colors['input']}; color: {colors['input_text']};"
        f" border: 1px solid {colors['input_border']}; outline: 0; }}"
        f"QListView::item:hover {{ background-color: {colors['button_hover']}; }}"
        f"QListView::item:selected {{ background-color: {highlight};"
        f" color: {colors['button_text']}; }}"
    )
    combo.view().window().setStyleSheet(f"background-color: {colors['input']}; border: none;")
    metrics = combo.fontMetrics()
    widest = max((metrics.horizontalAdvance(combo.itemText(i)) for i in range(combo.count())), default=0)
    combo.view().setMinimumWidth(widest + 40)


class FloatingPanel(QFrame):
    """Rounded popup that opens beside a sidebar button."""

    def __init__(self, owner, name):
        super().__init__(owner, Qt.Popup | Qt.FramelessWindowHint)
        self.setLocale(QLocale.c())
        self.setObjectName(name)
        self.setAttribute(Qt.WA_StyledBackground, True)
        self.setAttribute(Qt.WA_TranslucentBackground, True)
        self._background = "#252526"
        self._border = "#3c3c3c"

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        painter.setPen(QPen(QColor(self._border), 1))
        painter.setBrush(QColor(self._background))
        painter.drawRoundedRect(QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5), 10, 10)

    def apply_theme(self, colors):
        self._background = colors["card"]
        self._border = colors["card_border"]
        self.update()
        name = self.objectName()
        self.setStyleSheet(
            f"#{name} {{ background: transparent; border: none; }}"
            f"#{name} QLabel {{ color: {colors['text']}; background: transparent; }}"
        )

    def show_beside(self, button):
        self.adjustSize()
        origin = button.mapToGlobal(QPoint(0, 0))
        screen = button.screen().availableGeometry()
        x = max(origin.x() - self.width() - 10, screen.left())
        y = origin.y() + button.height() - self.height()
        y = min(max(y, screen.top() + 4), screen.bottom() - self.height() - 4)
        self.move(x, y)
        self.show()


class ColormapPopup(FloatingPanel):
    """Small floating panel to choose the colormap and the color scale limits."""

    colormap_changed = Signal(str)
    range_changed = Signal(object, object)

    def __init__(self, owner):
        super().__init__(owner, "colormapPopup")
        from cmap import Catalog

        names = sorted(
            Catalog().unique_keys(prefer_short_names=True, normalized_names=False),
            key=str.lower,
        )
        layout = QFormLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setVerticalSpacing(6)
        self.colormap_box = QComboBox()
        self.colormap_box.addItems(names)
        self.colormap_box.setCurrentText("gray")
        self.colormap_box.setMaxVisibleItems(15)
        self.min_spin = self._spin()
        self.max_spin = self._spin()
        self.auto_button = QPushButton("Auto")
        layout.addRow("Colormap", self.colormap_box)
        layout.addRow("Min", self.min_spin)
        layout.addRow("Max", self.max_spin)
        layout.addRow(self.auto_button)
        self.colormap_box.currentTextChanged.connect(self.colormap_changed)
        self._editing = False
        self.min_spin.valueChanged.connect(self._emit_range)
        self.max_spin.valueChanged.connect(self._emit_range)
        self.auto_button.clicked.connect(lambda: self.range_changed.emit(None, None))

    def apply_theme(self, colors):
        super().apply_theme(colors)
        style_combo_popup(self.colormap_box, colors, self.palette().highlight().color().name())

    @staticmethod
    def _spin():
        spin = QDoubleSpinBox()
        spin.setLocale(QLocale.c())
        spin.setDecimals(6)
        spin.setRange(-1e30, 1e30)
        spin.setMinimumWidth(130)
        return spin

    def _emit_range(self):
        self._editing = True
        try:
            self.range_changed.emit(self.min_spin.value(), self.max_spin.value())
        finally:
            self._editing = False

    def show_range(self, low, high):
        if self._editing:
            return
        for spin, value in ((self.min_spin, low), (self.max_spin, high)):
            spin.blockSignals(True)
            spin.setDecimals(max(2, min(12, 3 - math.floor(math.log10(abs(high - low))) if high != low else 6)))
            if high > low:
                spin.setSingleStep((high - low) / 50.0)
            spin.setValue(value)
            spin.blockSignals(False)


class OverlayToolButton(QToolButton):
    double_clicked = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self._swallow_release = False

    def mouseDoubleClickEvent(self, event):
        if event.button() != Qt.LeftButton:
            super().mouseDoubleClickEvent(event)
            return
        self._swallow_release = True
        self.double_clicked.emit()

    def mouseReleaseEvent(self, event):
        if self._swallow_release and event.button() == Qt.LeftButton:
            self._swallow_release = False
            event.accept()
            return
        super().mouseReleaseEvent(event)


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


class RapidPointItem(QWidget):
    """One row of the measurement point list: index, editable name, coordinates."""

    name_edited = Signal(str)
    delete_clicked = Signal()

    def __init__(self, number, x, y, name="", parent=None):
        super().__init__(parent)
        self.setLocale(QLocale.c())
        layout = QGridLayout(self)
        layout.setContentsMargins(6, 4, 4, 4)
        layout.setHorizontalSpacing(8)
        layout.setVerticalSpacing(2)

        self.index_label = QLabel()
        self.index_label.setObjectName("pointIndex")
        self.index_label.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        self.index_label.setMinimumWidth(24)

        self.name_edit = QLineEdit()
        self.name_edit.setObjectName("pointName")
        self.name_edit.setPlaceholderText("Point name")
        self.name_edit.setToolTip("Name / title of this measurement point")
        self.name_edit.setClearButtonEnabled(True)
        self.name_edit.textEdited.connect(self.name_edited)

        self.coordinates_label = QLabel()
        self.coordinates_label.setObjectName("pointCoordinates")

        self.delete_button = QToolButton()
        self.delete_button.setObjectName("pointDeleteButton")
        self.delete_button.setText("\u2715")
        self.delete_button.setToolTip("Delete this point")
        self.delete_button.setAccessibleName("Delete point")
        self.delete_button.setFixedSize(24, 24)
        self.delete_button.clicked.connect(self.delete_clicked)

        layout.addWidget(self.index_label, 0, 0)
        layout.addWidget(self.name_edit, 0, 1)
        layout.addWidget(self.delete_button, 0, 2)
        layout.addWidget(self.coordinates_label, 1, 1, 1, 2)
        layout.setColumnStretch(1, 1)
        self.set_point(number, x, y, name)

    def set_point(self, number, x, y, name):
        self.index_label.setText(f"{number}")
        self.coordinates_label.setText(f"x = {x:.4f} um    y = {y:.4f} um")
        # Only touch the editor when the text really differs, so updates that
        # echo the user's own typing never move the cursor.
        if self.name_edit.text() != name:
            self.name_edit.setText(name)

    def name(self):
        return self.name_edit.text()

    def coordinates_text(self):
        return self.coordinates_label.text()


class ParameterPanel(QWidget):
    parameters_changed = Signal(object)
    active_tab_changed = Signal(str)
    rapid_points_delete_requested = Signal(list)
    rapid_points_selection_changed = Signal(list)
    rapid_point_renamed = Signal(int, str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setLocale(QLocale.c())
        self._updating = False
        self._lock_syncing = False
        self._lock_buttons = []
        self._theme_colors = THEMES["Dark"]
        self.overview_map_parameters = WhiteLightScanParameters()
        self._reference_settings = WhiteLightScanParameters()
        self.reference_area_parameters = None
        self.step_scan_parameters = StepScanParameters()
        self._build_ui()
        self._load_parameters()
        self._connect_signals()
        self.parameters = self.current_parameters()

    def set_theme_colors(self, colors):
        self._theme_colors = colors
        for button in self._lock_buttons:
            button.setIcon(self._lock_icon(button.isChecked()))

    def _build_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 12, 8, 12)
        layout.setSpacing(10)

        self.tabs = QTabWidget()
        self.tabs.addTab(self._build_afm_tab(), "Overview Map")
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
        layout.addWidget(self._build_area_select_group())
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
        layout.addWidget(self._build_rapid_drift_group())
        layout.addWidget(self._build_rapid_points_group())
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
        form.setVerticalSpacing(4)

        self.purge_delay = self._int_spin(0, 30)
        form.addRow("Purge delay", self._unit_widget(self.purge_delay, "min"))

        self.scanner_position_x = self._float_spin(0.0, 100.0, decimals=2)
        self.scanner_position_y = self._float_spin(0.0, 100.0, decimals=2)
        form.addRow(
            "Scanner position",
            self._pair_widget(self.scanner_position_x, self.scanner_position_y, "um", lockable=False),
        )

        self.scan_area_x = self._float_spin(0.0, 100.0, decimals=1)
        self.scan_area_y = self._float_spin(0.0, 100.0, decimals=1)
        form.addRow(
            "Scan area",
            self._pair_widget(self.scan_area_x, self.scan_area_y, "um", lockable=False),
        )

        self.pixel_area_x = self._int_spin(0, 1000)
        self.pixel_area_y = self._int_spin(0, 1000)
        form.addRow(
            "Pixel area",
            self._pair_widget(
                self.pixel_area_x, self.pixel_area_y, "px",
                area_spins=(self.scan_area_x, self.scan_area_y),
            ),
        )

        # self.integration_time = self._float_spin(0.1, 50.0, decimals=1)
        self.integration_time_combo = self._integration_time_combo()
        self.rotation = self._float_spin(0.0, 360.0, decimals=1)
        # form.addRow("Integration time", self._unit_widget(self.integration_time, "ms"))
        form.addRow("Integration time", self._unit_widget(self.integration_time_combo, "ms"))
        form.addRow("Rotation", self._unit_widget(self.rotation, "deg"))

        self.mirror_position = self._float_spin(0.0, 800.0, decimals=2)
        form.addRow("Mirror position", self._unit_widget(self.mirror_position, "um"))

        self.scan_start_button = QPushButton("Start")
        form.addRow(self.scan_start_button)

        return group

    def _build_sequence_group(self):
        group = QGroupBox("Step-scan sequence")
        form = QFormLayout(group)
        form.setVerticalSpacing(4)

        self.ifg_start_pos = self._float_spin(-100000.0, 100000.0)
        self.ifg_end_pos = self._float_spin(-100000.0, 100000.0)
        self.num_scans = self._int_spin(1, 100000)
        self.restart_ifg_start_pos = self._float_spin(-100000.0, 100000.0)
        self.restart_ifg_end_pos = self._float_spin(-100000.0, 100000.0)

        form.addRow("IFG start position", self.ifg_start_pos)
        form.addRow("IFG end position", self.ifg_end_pos)
        form.addRow("Number of steps", self.num_scans)
        form.addRow("Restart IFG from", self.restart_ifg_start_pos)
        form.addRow("Restart IFG end", self.restart_ifg_end_pos)

        return group

    def _build_rapid_scan_group(self):
        group = QGroupBox("Rapid scan parameters")
        form = QFormLayout(group)
        form.setVerticalSpacing(4)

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
        self.rapid_drift_enabled = QCheckBox("")
        form.addRow("Drift correction", self.rapid_drift_enabled)

        return group

    def _build_rapid_drift_group(self):
        group = QGroupBox("Drift correction parameters")
        form = QFormLayout(group)
        form.setVerticalSpacing(4)

        self.number_of_repeats = self._int_spin(1, 1000000)
        self.number_of_repeats.setFixedWidth(int(INPUT_WIDTH * 0.8))
        self.number_of_repeats.setValue(1)

        form.addRow(
            "Repeats per point",
            self._unit_widget(self.number_of_repeats, "repeats"),
        )
        return group

    def _build_rapid_points_group(self):
        group = QGroupBox("Measurement points")
        layout = QVBoxLayout(group)
        self._rapid_points = []
        self.rapid_points_list = QListWidget()
        self.rapid_points_list.setObjectName("rapidPointsList")
        self.rapid_points_list.setFixedHeight(230)
        self.rapid_points_list.setVerticalScrollMode(QAbstractItemView.ScrollPerPixel)
        self.rapid_points_list.setToolTip(
            "Points cast by the image overlays.\n"
            "Select points (Shift/Ctrl/Cmd-click for several) and press Delete to remove them."
        )
        self.rapid_points_list.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.rapid_points_list.itemSelectionChanged.connect(self._rapid_points_selection_changed)
        for key in (QKeySequence.Delete, QKeySequence(Qt.Key_Backspace)):
            shortcut = QShortcut(key, self.rapid_points_list)
            shortcut.setContext(Qt.WidgetShortcut)
            shortcut.activated.connect(self.delete_selected_rapid_points)
        layout.addWidget(self.rapid_points_list)

        controls = QHBoxLayout()
        self.rapid_points_count = QLabel("0 points")
        self.rapid_points_delete_button = QPushButton("Delete selected")
        self.rapid_points_delete_button.setToolTip("Remove the selected points from the measurement")
        self.rapid_points_delete_button.setEnabled(False)
        self.rapid_points_delete_button.clicked.connect(self.delete_selected_rapid_points)
        controls.addWidget(self.rapid_points_count)
        controls.addStretch(1)
        controls.addWidget(self.rapid_points_delete_button)
        layout.addLayout(controls)
        return group

    def set_rapid_points(self, points):
        """Show the cast points; each entry is (x, y) or (x, y, name)."""
        records = [
            (float(point[0]), float(point[1]), point[2] if len(point) > 2 else "")
            for point in points
        ]
        previous_count = len(self._rapid_points)
        self._rapid_points = records
        if len(records) == previous_count:
            # Same rows (moved overlay, renamed point): update in place so the
            # selection and a name being typed are kept.
            for row, (x, y, name) in enumerate(records):
                self.rapid_point_widget(row).set_point(row + 1, x, y, name)
        else:
            self.rapid_points_list.clear()
            for row, (x, y, name) in enumerate(records):
                self._add_rapid_point_row(row, x, y, name)
        count = len(records)
        self.rapid_points_count.setText(f"{count} point{'' if count == 1 else 's'}")

    def _add_rapid_point_row(self, row, x, y, name):
        item = QListWidgetItem()
        widget = RapidPointItem(row + 1, x, y, name)
        widget.name_edited.connect(lambda text, item=item: self._rapid_point_name_edited(item, text))
        widget.delete_clicked.connect(
            lambda item=item: self.rapid_points_delete_requested.emit([self.rapid_points_list.row(item)])
        )
        item.setSizeHint(widget.sizeHint())
        self.rapid_points_list.addItem(item)
        self.rapid_points_list.setItemWidget(item, widget)

    def _rapid_point_name_edited(self, item, text):
        row = self.rapid_points_list.row(item)
        if 0 <= row < len(self._rapid_points):
            x, y, _ = self._rapid_points[row]
            self._rapid_points[row] = (x, y, text)
            self.rapid_point_renamed.emit(row, text)

    def rapid_point_widget(self, row):
        return self.rapid_points_list.itemWidget(self.rapid_points_list.item(row))

    def selected_rapid_point_indices(self):
        return sorted(
            self.rapid_points_list.row(item)
            for item in self.rapid_points_list.selectedItems()
        )

    def _rapid_points_selection_changed(self):
        indices = self.selected_rapid_point_indices()
        self.rapid_points_delete_button.setEnabled(bool(indices))
        self.rapid_points_selection_changed.emit(indices)

    def delete_selected_rapid_points(self):
        indices = self.selected_rapid_point_indices()
        if indices:
            self.rapid_points_delete_requested.emit(indices)

    def rapid_point_parameters(self):
        """One parameter set per cast point, using the current rapid scan fields."""
        return [
            RapidScanPointParameters(
                position_x=x,
                position_y=y,
                interferometer_center=self.rapid_interferometer_center.value(),
                interferometer_distance=self.rapid_interferometer_distance.value(),
                spectral_resolution=self.rapid_spectral_resolution.value(),
                pixels_spectral_bandwidth=self.rapid_pixels_spectral_bandwidth.value(),
                averaging=self.rapid_averaging.value(),
                integration_time=self.rapid_integration_time.value(),
                name=name,
            )
            for x, y, name in self._rapid_points
        ]

    def _build_area_select_group(self):
        group = QGroupBox("Drift reference")
        form = QFormLayout(group)
        form.setVerticalSpacing(4)

        self.drift_reference_area = QToolButton()
        self.drift_reference_area.setToolTip("Select reference area")
        self.drift_reference_area.setAccessibleName("Select reference area")
        self.drift_reference_area.setCheckable(True)
        self.drift_reference_area.setIconSize(QPixmap(28, 28).size())
        self.drift_reference_area.setFixedSize(42, 42)
        self.drift_reference_image = QComboBox()
        self.drift_reference_image.setEditable(False)
        self.drift_reference_image.setFixedWidth(88)
        self.drift_reference_image.addItems(["M1A", "M1P", "Z"])
        self.drift_reference_position_x = self._float_spin(0.0, 100.0, decimals=4)
        self.drift_reference_position_y = self._float_spin(0.0, 100.0, decimals=4)
        self.drift_reference_scan_area_x = self._float_spin(0.0, 100.0, decimals=4)
        self.drift_reference_scan_area_y = self._float_spin(0.0, 100.0, decimals=4)
        self.drift_reference_pixel_area_x = self._int_spin(0, 1000)
        self.drift_reference_pixel_area_y = self._int_spin(0, 1000)
        self.drift_reference_integration_time = self._integration_time_combo()
        self.drift_reference_rotation = self._float_spin(0.0, 360.0, decimals=1)
        self.drift_reference_mirror_position = self._float_spin(0.0, 800.0, decimals=2)

        self.reference_position_fields = self._pair_widget(
            self.drift_reference_position_x, self.drift_reference_position_y, "um",
            lockable=False,
        )
        self.reference_area_fields = self._pair_widget(
            self.drift_reference_scan_area_x, self.drift_reference_scan_area_y, "um",
            lockable=False,
        )
        fields = [
            ("Reference area", self.drift_reference_area),
            ("Drift image", self.drift_reference_image),
            ("Scanner position", self.reference_position_fields),
            ("Scan area", self.reference_area_fields),
            ("Pixel area", self._pair_widget(
                self.drift_reference_pixel_area_x, self.drift_reference_pixel_area_y, "px",
                area_spins=(self.drift_reference_scan_area_x, self.drift_reference_scan_area_y),
            )),
            ("Integration time", self._unit_widget(self.drift_reference_integration_time, "ms")),
            ("Rotation", self._unit_widget(self.drift_reference_rotation, "deg")),
            ("Mirror position", self._unit_widget(self.drift_reference_mirror_position, "um")),
        ]
        for label, field in fields:
            form.addRow(label, field)

        self.reference_start_button = QPushButton("Start")
        form.addRow(self.reference_start_button)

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
        spin.setObjectName("parameterSpinBox")
        spin.setRange(minimum, maximum)
        spin.setDecimals(decimals)
        spin.setSingleStep(0.1)
        spin.setFixedWidth(INPUT_WIDTH)
        spin.setButtonSymbols(QAbstractSpinBox.NoButtons)
        return spin

    def _int_spin(self, minimum, maximum):
        spin = QSpinBox()
        spin.setObjectName("parameterSpinBox")
        spin.setRange(minimum, maximum)
        spin.setFixedWidth(INPUT_WIDTH)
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
        minus.setFixedSize(24, 30)
        minus.clicked.connect(lambda checked=False, control=control: self.step_control(control, -1))

        plus = QToolButton()
        plus.setText("+")
        plus.setToolTip("Increase")
        plus.setFixedSize(24, 30)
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
        painter.setPen(QPen(QColor(self._theme_colors["text"]), 1.8))
        painter.setBrush(QColor(self._theme_colors["status_background"]) if locked else Qt.NoBrush)

        painter.drawRoundedRect(QRectF(5, 9, 12, 9), 2, 2)
        if locked:
            painter.drawArc(QRectF(7, 4, 8, 10), 0, 180 * 16)
        else:
            painter.drawArc(QRectF(9, 4, 8, 10), 35 * 16, 150 * 16)
        painter.end()
        return QIcon(pixmap)

    def _sync_pair_value(self, source, target, lock_button, area=None):
        if self._lock_syncing or not lock_button.isChecked():
            return
        self._lock_syncing = True
        if area is None:
            target.setValue(source.value())
        else:
            # Keep the pixel ratio equal to the scan area ratio (area = x, y spinboxes).
            area_x, area_y = area[0].value(), area[1].value()
            if area_x > 0 and area_y > 0:
                factor = area_y / area_x if source is area[2] else area_x / area_y
                target.setValue(round(source.value() * factor))
        self._lock_syncing = False

    def _toggle_pair_lock(self, first, second, lock_button, area=None):
        locked = lock_button.isChecked()
        lock_button.setIcon(self._lock_icon(locked))
        lock_button.setToolTip("Unlock X/Y values" if locked else "Lock X/Y values")
        if locked:
            self._sync_pair_value(first, second, lock_button, area)

    def _pair_widget(self, first, second, unit, adjuster=True, lock_button=None, area_spins=None, lockable=True):
        widget = QWidget()
        layout = QHBoxLayout(widget)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)
        first.setFixedWidth(PAIR_INPUT_WIDTH)
        second.setFixedWidth(PAIR_INPUT_WIDTH)
        separator = QLabel("x")
        separator.setAlignment(Qt.AlignCenter)

        lock_button = None
        if lockable:
            lock_button = QToolButton()
            self._lock_buttons.append(lock_button)
            lock_button.setCheckable(True)
            lock_button.setIcon(self._lock_icon(False))
            lock_button.setIconSize(QPixmap(22, 22).size())
            lock_button.setToolTip("Lock X/Y values")
            lock_button.setFixedSize(28, 28)
            area = (*area_spins, first) if area_spins else None
            lock_button.clicked.connect(
                lambda checked=False: self._toggle_pair_lock(first, second, lock_button, area)
            )
            if area_spins:
                lock_button.toggled.connect(lambda locked: second_widget.setEnabled(not locked))
            first.valueChanged.connect(
                lambda value: self._sync_pair_value(first, second, lock_button, area)
            )
            second.valueChanged.connect(
                lambda value: self._sync_pair_value(
                    first, second, lock_button, area
                ) if area else self._sync_pair_value(second, first, lock_button)
            )
            if area_spins:
                for spin in area_spins:
                    spin.valueChanged.connect(
                        lambda value: self._sync_pair_value(first, second, lock_button, area)
                    )

        second_widget = self._adjuster_widget(second) if adjuster else second
        layout.addWidget(self._adjuster_widget(first) if adjuster else first)
        layout.addWidget(separator)
        layout.addWidget(second_widget)
        if lock_button is not None:
            layout.addWidget(lock_button)
        layout.addWidget(QLabel(unit))
        layout.addStretch(1)
        return widget

    def _load_parameters(self):
        self._updating = True
        overview = self.overview_map_parameters
        reference = self._reference_settings
        step = self.step_scan_parameters
        self.purge_delay.setValue(step.purge_delay)
        self.scanner_position_x.setValue(overview.scanner_position_x)
        self.scanner_position_y.setValue(overview.scanner_position_y)
        self.scan_area_x.setValue(overview.scan_area_x)
        self.scan_area_y.setValue(overview.scan_area_y)
        self.pixel_area_x.setValue(overview.pixel_area_x)
        self.pixel_area_y.setValue(overview.pixel_area_y)

        items = [self.integration_time_combo.itemText(i) for i in range(self.integration_time_combo.count())]

        closest_index = min(
            range(len(items)),
            key=lambda i: abs(float(items[i]) - overview.integration_time)
        )

        self.integration_time_combo.setCurrentIndex(closest_index)
        reference_index = min(
            range(len(items)),
            key=lambda i: abs(float(items[i]) - reference.integration_time)
        )
        self.drift_reference_integration_time.setCurrentIndex(reference_index)
        overview.integration_time = float(self.integration_time_combo.currentText())
        reference.integration_time = float(self.drift_reference_integration_time.currentText())

        self.rotation.setValue(overview.rotation)
        self.mirror_position.setValue(overview.mirror_position)
        self.drift_reference_pixel_area_x.setValue(reference.pixel_area_x)
        self.drift_reference_pixel_area_y.setValue(reference.pixel_area_y)
        self.drift_reference_rotation.setValue(reference.rotation)
        self.drift_reference_mirror_position.setValue(reference.mirror_position)
        self.ifg_start_pos.setValue(step.ifg_start_pos)
        self.ifg_end_pos.setValue(step.ifg_end_pos)
        self.num_scans.setValue(step.num_scans)
        self.restart_ifg_start_pos.setValue(step.restart_ifg_start_pos)
        self.restart_ifg_end_pos.setValue(step.restart_ifg_end_pos)
        self.clear_reference_area()
        self._updating = False

    def clear_reference_area(self):
        self.reference_area_parameters = None
        for fields in (self.reference_position_fields, self.reference_area_fields):
            fields.setEnabled(False)
        for control in (
            self.drift_reference_position_x, self.drift_reference_position_y,
            self.drift_reference_scan_area_x, self.drift_reference_scan_area_y,
        ):
            was_blocked = control.blockSignals(True)
            try:
                control.setMinimum(-1)
                control.setSpecialValueText("Not set")
                control.setValue(-1)
            finally:
                control.blockSignals(was_blocked)

    def _connect_signals(self):
        overview = self.overview_map_parameters
        reference = self._reference_settings
        step = self.step_scan_parameters
        controls = [
            (self.scanner_position_x, overview, "scanner_position_x", True),
            (self.scanner_position_y, overview, "scanner_position_y", True),
            (self.scan_area_x, overview, "scan_area_x", True),
            (self.scan_area_y, overview, "scan_area_y", True),
            (self.pixel_area_x, overview, "pixel_area_x", True),
            (self.pixel_area_y, overview, "pixel_area_y", True),
            (self.integration_time_combo, overview, "integration_time", True),
            (self.rotation, overview, "rotation", True),
            (self.mirror_position, overview, "mirror_position", True),
            (self.drift_reference_position_x, reference, "scanner_position_x", False),
            (self.drift_reference_position_y, reference, "scanner_position_y", False),
            (self.drift_reference_scan_area_x, reference, "scan_area_x", False),
            (self.drift_reference_scan_area_y, reference, "scan_area_y", False),
            (self.drift_reference_pixel_area_x, reference, "pixel_area_x", False),
            (self.drift_reference_pixel_area_y, reference, "pixel_area_y", False),
            (self.drift_reference_integration_time, reference, "integration_time", False),
            (self.drift_reference_rotation, reference, "rotation", False),
            (self.drift_reference_mirror_position, reference, "mirror_position", False),
            (self.purge_delay, step, "purge_delay", True),
            (self.ifg_start_pos, step, "ifg_start_pos", True),
            (self.ifg_end_pos, step, "ifg_end_pos", True),
            (self.num_scans, step, "num_scans", True),
            (self.restart_ifg_start_pos, step, "restart_ifg_start_pos", True),
            (self.restart_ifg_end_pos, step, "restart_ifg_end_pos", True),
        ]

        for control, parameters, name, update_preview in controls:
            if isinstance(control, (QSpinBox, QDoubleSpinBox)):
                control.valueChanged.connect(
                    lambda value, parameters=parameters, name=name, update_preview=update_preview:
                    self._parameter_changed(parameters, name, value, update_preview)
                )
            elif isinstance(control, NoPopUpQComboBox):
                control.currentTextChanged.connect(
                    lambda text, parameters=parameters, name=name, update_preview=update_preview:
                    self._parameter_changed(parameters, name, float(text), update_preview)
                )

    def _parameter_changed(self, parameters, name, value, update_preview):
        if self._updating:
            return
        setattr(parameters, name, value)
        if update_preview:
            self._emit_parameters()

    def _emit_parameters(self):
        if self._updating:
            return
        self.parameters = self.current_parameters()
        self.parameters_changed.emit(self.parameters)

    def rapid_scan_parameters(self):
        return dict(
            interferometer_center=self.rapid_interferometer_center.value(),
            interferometer_distance=self.rapid_interferometer_distance.value(),
            spectral_pixels=self.rapid_pixels_spectral_bandwidth.value(),
            averaging=self.rapid_averaging.value(),
            integration_time=self.rapid_integration_time.value(),
        )

    def current_parameters(self):
        overview = self.overview_map_parameters
        return replace(
            self.step_scan_parameters,
            scanner_position_x=overview.scanner_position_x,
            scanner_position_y=overview.scanner_position_y,
            scan_area_x=overview.scan_area_x,
            scan_area_y=overview.scan_area_y,
            pixel_area_x=overview.pixel_area_x,
            pixel_area_y=overview.pixel_area_y,
            integration_time=overview.integration_time,
            rotation=overview.rotation,
            mirror_position=overview.mirror_position,
        )


class StepScanGui(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setLocale(QLocale.c())
        self.setWindowTitle("Step Scan GUI")
        self.resize(1180, 760)
        self.theme_name = "Dark"
        self.theme_colors = THEMES[self.theme_name]
        self.accent_name = "Blue"
        self.accent_color, _, self.accent_container = STYLE_ACCENTS[self.accent_name]
        self.setStyleSheet(
            material_style(
                self.accent_color, self.accent_container, self.theme_name,
                STYLE_ACCENTS[self.accent_name][2],
            )
        )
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
        self._measurement_label = "Measure Single"
        self._measurement_is_fourier = False
        self.spectrum_data = None
        self._spectrum_channels_data = {}
        self._measurement_parameters = None
        self._image_channels = {}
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
        self.theme_action = QAction("Light theme", self)
        self.theme_action.triggered.connect(self._toggle_theme)
        menu.addAction(self.theme_action)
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
        self.parameter_panel.set_theme_colors(self.theme_colors)
        self.parameter_panel.scan_start_button.clicked.connect(self.start_overview_map)
        self.parameter_panel.reference_start_button.clicked.connect(self.start_reference_scan)
        self.overview_map_parameters = self.parameter_panel.overview_map_parameters
        self.step_scan_parameters = self.parameter_panel.step_scan_parameters
        self._updating_reference_area = False
        self.image_preview = ImagePreview()
        self.image_preview.set_theme_colors(self.theme_colors)
        self.parameter_panel.parameters_changed.connect(self.image_preview.set_parameters)
        self.parameter_panel.active_tab_changed.connect(self._update_overlay_tools_state)
        self.image_preview.scan_region_selected.connect(self._reference_area_selected)
        self.image_preview.overlay_drawn.connect(self._overlay_drawn)
        self.image_preview.points_changed.connect(self.parameter_panel.set_rapid_points)
        self.parameter_panel.rapid_points_delete_requested.connect(self.image_preview.delete_points)
        self.parameter_panel.rapid_points_selection_changed.connect(self.image_preview.set_highlighted_points)
        self.parameter_panel.rapid_point_renamed.connect(self.image_preview.set_point_name)
        self.image_preview.reference_area_deleted.connect(self.parameter_panel.clear_reference_area)
        self.image_preview.set_tip_marker_scale(0.5)
        for control in (
            self.parameter_panel.drift_reference_position_x,
            self.parameter_panel.drift_reference_position_y,
            self.parameter_panel.drift_reference_scan_area_x,
            self.parameter_panel.drift_reference_scan_area_y,
        ):
            control.valueChanged.connect(self._reference_controls_changed)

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

        self.overlay_toolbar = self._build_overlay_toolbar()
        self.spectrum_toolbar = self._build_spectrum_toolbar()
        self.colormap_popup = ColormapPopup(self)
        self.colormap_popup.colormap_changed.connect(self.image_preview.set_colormap)
        self.colormap_popup.range_changed.connect(self.image_preview.set_color_range)
        self.image_preview.color_range_changed.connect(self.colormap_popup.show_range)

        image_panel = QWidget()
        image_layout = QVBoxLayout(image_panel)
        image_layout.setContentsMargins(8, 0, 8, 0)
        image_layout.setSpacing(12)

        image_group = QGroupBox("Image")
        image_group.setObjectName("displayGroup")
        image_group_layout = QVBoxLayout(image_group)
        image_group_layout.setContentsMargins(9, 0, 9, 0)
        image_group_layout.addWidget(self.image_preview, 1)
        image_splitter = QSplitter(Qt.Vertical)
        image_splitter.setChildrenCollapsible(False)
        image_splitter.setHandleWidth(10)
        image_splitter.addWidget(self._with_side_toolbar(image_group, self.overlay_toolbar))
        image_splitter.addWidget(
            self._with_side_toolbar(self._build_spectrum_group(), self.spectrum_toolbar)
        )
        image_splitter.setStretchFactor(0, 3)
        image_splitter.setStretchFactor(1, 1)
        image_layout.addWidget(image_splitter, 1)

        main_layout = QGridLayout()
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(0)
        main_layout.addWidget(left_panel, 0, 0)
        main_layout.addWidget(image_panel, 0, 1)
        main_layout.setColumnMinimumWidth(0, 360)
        main_layout.setColumnStretch(0, 0)
        main_layout.setColumnStretch(1, 1)

        container = QWidget()
        container.setLayout(main_layout)
        self.setCentralWidget(container)

        scroll_width = parameter_scroll.style().pixelMetric(QStyle.PM_ScrollBarExtent)
        left_panel.setFixedWidth(max(
            LEFT_PANEL_WIDTH,
            self.parameter_panel.minimumSizeHint().width() + scroll_width + 8,
        ))

        self._build_status_bar()
        self.image_preview.mouse_position_changed.connect(self.position_status.setText)
        self.image_preview.set_parameters(self.parameter_panel.current_parameters())
        self._update_overlay_tools_state(self.parameter_panel.active_tab_name())
        self._style_combo_popups()

    def _style_combo_popups(self):
        for combo in self.findChildren(QComboBox):
            if not isinstance(combo, NoPopUpQComboBox):
                style_combo_popup(combo, self.theme_colors, self.accent_color)

    def _reference_area_selected(self, parameters):
        panel = self.parameter_panel
        values = (
            (panel.drift_reference_position_x, parameters.scanner_position_x),
            (panel.drift_reference_position_y, parameters.scanner_position_y),
            (panel.drift_reference_scan_area_x, parameters.scan_area_x),
            (panel.drift_reference_scan_area_y, parameters.scan_area_y),
        )
        if any(value < 0 or value > control.maximum() for control, value in values):
            self.statusBar().showMessage("Reference area is outside the permitted control range.", 5000)
            self.image_preview.reject_reference_area()
            return
        if any(float(f"{value:.{control.decimals()}f}") == 0 for control, value in values[2:]):
            self.statusBar().showMessage("Reference area is too small for the control precision.", 5000)
            self.image_preview.reject_reference_area()
            return
        preview = self.image_preview
        if (
            preview.selected_overlay is None
            or preview.overlays[preview.selected_overlay]["type"] != "scan_region"
        ):
            return

        self._updating_reference_area = True
        try:
            for control, value in values:
                control.setSpecialValueText("")
                control.setMinimum(0)
                control.setValue(value)
            for name, (control, _) in zip(
                ("scanner_position_x", "scanner_position_y", "scan_area_x", "scan_area_y"),
                values,
            ):
                setattr(panel._reference_settings, name, control.value())
            panel.reference_area_parameters = panel._reference_settings
            panel.reference_position_fields.setEnabled(True)
            panel.reference_area_fields.setEnabled(True)
        finally:
            self._updating_reference_area = False
        newly_drawn = (
            preview.drawing_overlay is not None
            and preview.selected_overlay is not None
            and preview.overlays[preview.selected_overlay] is preview.drawing_overlay
        )
        preview.accept_reference_area(panel.reference_area_parameters)
        if newly_drawn:
            self._update_overlay_tools_state(panel.active_tab_name())

    def _reference_controls_changed(self):
        if not self._updating_reference_area and self.reference_area_parameters is not None:
            self.image_preview.set_reference_area(self.reference_area_parameters)

    @property
    def reference_area_parameters(self):
        return self.parameter_panel.reference_area_parameters

    @staticmethod
    def _with_side_toolbar(content, toolbar):
        row = QWidget()
        layout = QHBoxLayout(row)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)
        layout.addWidget(content, 1)
        layout.addWidget(toolbar)
        return row

    def _show_colormap_popup(self):
        self.colormap_popup.apply_theme(self.theme_colors)
        self.colormap_popup.show_beside(self.colormap_button)

    def _show_channel_popup(self):
        self.channel_popup.apply_theme(self.theme_colors)
        self.channel_popup.show_beside(self.channel_button)

    def _show_overlay_popup(self):
        self.overlay_popup.apply_theme(self.theme_colors)
        self.overlay_popup.show_beside(self.overlay_menu_button)

    def _show_spectrum_channel_popup(self):
        self.spectrum_channel_popup.apply_theme(self.theme_colors)
        self.spectrum_channel_popup.show_beside(self.spectrum_channel_button)

    def _build_spectrum_toolbar(self):
        panel = QFrame()
        panel.setObjectName("overlayToolbar")
        panel.setFrameShape(QFrame.StyledPanel)
        panel.setFrameShadow(QFrame.Plain)
        panel.setFixedWidth(58)
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(6)

        self.spectrum_channel_button = QToolButton()
        self.spectrum_channel_button.setIcon(self._overlay_tool_icon("channel"))
        self.spectrum_channel_button.setIconSize(QPixmap(28, 28).size())
        self.spectrum_channel_button.setToolTip("Spectrum channel")
        self.spectrum_channel_button.setToolButtonStyle(Qt.ToolButtonIconOnly)
        self.spectrum_channel_button.setFixedSize(42, 42)
        self.spectrum_channel_button.clicked.connect(self._show_spectrum_channel_popup)
        layout.addWidget(self.spectrum_channel_button)

        self.spectrum_channel_popup = FloatingPanel(self, "spectrumChannelPopup")
        channel_layout = QFormLayout(self.spectrum_channel_popup)
        channel_layout.setContentsMargins(12, 12, 12, 12)
        self.spectrum_channel_selector = QComboBox()
        self.spectrum_channel_selector.setMinimumWidth(110)
        self.spectrum_channel_selector.setEnabled(False)
        self.spectrum_channel_selector.setToolTip("Measure a spectrum to choose its channel")
        self.spectrum_channel_selector.currentTextChanged.connect(self._display_spectrum_channel)
        channel_layout.addRow("Channel", self.spectrum_channel_selector)

        layout.addStretch(1)
        return panel

    def _build_overlay_toolbar(self):
        panel = QFrame()
        panel.setObjectName("overlayToolbar")
        panel.setFrameShape(QFrame.StyledPanel)
        panel.setFrameShadow(QFrame.Plain)
        panel.setFixedWidth(58)
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(6)

        self.overlay_menu_button = QToolButton()
        self.overlay_menu_button.setIcon(self._overlay_tool_icon("tools"))
        self.overlay_menu_button.setIconSize(QPixmap(28, 28).size())
        self.overlay_menu_button.setToolTip("Overlay tools")
        self.overlay_menu_button.setToolButtonStyle(Qt.ToolButtonIconOnly)
        self.overlay_menu_button.setFixedSize(42, 42)
        self.overlay_menu_button.clicked.connect(self._show_overlay_popup)
        layout.addWidget(self.overlay_menu_button)

        self.channel_button = QToolButton()
        self.channel_button.setIcon(self._overlay_tool_icon("channel"))
        self.channel_button.setIconSize(QPixmap(28, 28).size())
        self.channel_button.setToolTip("Image channel")
        self.channel_button.setToolButtonStyle(Qt.ToolButtonIconOnly)
        self.channel_button.setFixedSize(42, 42)
        self.channel_button.clicked.connect(self._show_channel_popup)
        layout.addWidget(self.channel_button)

        self.correction_button = QToolButton()
        self.correction_button.setIcon(self._overlay_tool_icon("correction"))
        self.correction_button.setIconSize(QPixmap(28, 28).size())
        self.correction_button.setToolTip("Image correction")
        self.correction_button.setToolButtonStyle(Qt.ToolButtonIconOnly)
        self.correction_button.setFixedSize(42, 42)
        self.correction_button.clicked.connect(self._show_correction_popup)
        layout.addWidget(self.correction_button)
        self._build_correction_popup()

        self.channel_popup = FloatingPanel(self, "channelPopup")
        channel_layout = QFormLayout(self.channel_popup)
        channel_layout.setContentsMargins(12, 12, 12, 12)
        self.image_channel_selector = QComboBox()
        self.image_channel_selector.addItems(["Z", "M1A", "M1P", "O2A"])
        self.image_channel_selector.setMinimumWidth(110)
        self.image_channel_selector.currentTextChanged.connect(self._display_image_channel)
        channel_layout.addRow("Channel", self.image_channel_selector)

        self.colormap_button = QToolButton()
        self.colormap_button.setIcon(self._overlay_tool_icon("colormap"))
        self.colormap_button.setIconSize(QPixmap(28, 28).size())
        self.colormap_button.setToolTip("Colormap and color scale")
        self.colormap_button.setToolButtonStyle(Qt.ToolButtonIconOnly)
        self.colormap_button.setFixedSize(42, 42)
        self.colormap_button.clicked.connect(self._show_colormap_popup)
        layout.addWidget(self.colormap_button)

        self.overlay_popup = FloatingPanel(self, "overlayPopup")
        popup_layout = QVBoxLayout(self.overlay_popup)
        popup_layout.setContentsMargins(8, 8, 8, 8)
        popup_layout.setSpacing(4)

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
            button = OverlayToolButton()
            button.setIcon(self._overlay_tool_icon(tool))
            button.setIconSize(QPixmap(28, 28).size())
            button.setText(label)
            button.setToolTip(f"{label} (double-click to keep active)")
            button.setCheckable(True)
            button.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
            button.setMinimumSize(190, 38)
            button.clicked.connect(lambda checked=False, tool=tool: self._overlay_tool_clicked(tool))
            button.double_clicked.connect(lambda tool=tool: self._overlay_tool_locked(tool))
            self.overlay_button_group.addButton(button)
            self.overlay_tool_buttons[tool] = button
            popup_layout.addWidget(button)

        self.clear_overlays_button = QToolButton()
        self.clear_overlays_button.setIcon(self._overlay_tool_icon("clear"))
        self.clear_overlays_button.setIconSize(QPixmap(28, 28).size())
        self.clear_overlays_button.setText("Clear all")
        self.clear_overlays_button.setToolTip("Clear all (keeps the reference area)")
        self.clear_overlays_button.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        self.clear_overlays_button.setMinimumSize(190, 38)
        self.clear_overlays_button.clicked.connect(self.image_preview.clear_overlays)
        popup_layout.addWidget(self.clear_overlays_button)

        for button in (*self.overlay_tool_buttons.values(), self.clear_overlays_button):
            button.clicked.connect(self.overlay_popup.close)
        for button in self.overlay_tool_buttons.values():
            button.double_clicked.connect(self.overlay_popup.close)

        reference_button = self.parameter_panel.drift_reference_area
        reference_button.setIcon(self._overlay_tool_icon("scan_region"))
        reference_button.clicked.connect(self._activate_reference_area)
        self.overlay_button_group.addButton(reference_button)
        layout.addStretch(1)
        return panel

    def _overlay_drawn(self):
        if not self.image_preview.sticky_tool:
            self._deactivate_overlay_tools()

    def _overlay_tool_clicked(self, tool):
        preview = self.image_preview
        if preview.sticky_tool and preview.active_tool == tool:
            preview.set_active_tool(None)
            self._deactivate_overlay_tools()
            return
        preview.set_active_tool(tool)

    def _overlay_tool_locked(self, tool):
        self.overlay_tool_buttons[tool].setChecked(True)
        self.image_preview.set_active_tool(tool)
        self.image_preview.sticky_tool = True

    def _deactivate_overlay_tools(self):
        group = self.overlay_button_group
        group.setExclusive(False)
        for button in group.buttons():
            button.setChecked(False)
        group.setExclusive(True)

    def _activate_reference_area(self):
        self.image_preview.set_active_tool("scan_region")
        self.image_preview.set_overlay_editing_enabled(True)

    def _update_overlay_tools_state(self, tab_name):
        enabled = tab_name == "Rapid Scan"
        if hasattr(self, "overlay_toolbar"):
            self.overlay_menu_button.setEnabled(enabled)
        self.image_preview.reference_editing_enabled = tab_name == "Overview Map"
        self.image_preview.set_overlay_editing_enabled(enabled)
        self.image_preview.set_active_tool(None)
        self._deactivate_overlay_tools()

    def _toggle_theme(self):
        self.theme_name = "Light" if self.theme_name == "Dark" else "Dark"
        self.theme_action.setText(
            "Dark theme" if self.theme_name == "Light" else "Light theme"
        )
        self._apply_theme()

    def _apply_theme(self):
        self.theme_colors = THEMES[self.theme_name]
        self.accent_color, light_container, dark_container = STYLE_ACCENTS[self.accent_name]
        self.accent_container = (
            dark_container if self.theme_name == "Dark" else light_container
        )
        self.setStyleSheet(
            material_style(
                self.accent_color, self.accent_container, self.theme_name, dark_container
            )
        )

        if hasattr(self, "spectrum_plot"):
            self._apply_spectrum_theme()
        if hasattr(self, "image_preview"):
            self.image_preview.set_theme_colors(self.theme_colors)
        if hasattr(self, "parameter_panel"):
            self.parameter_panel.set_theme_colors(self.theme_colors)
        self._style_combo_popups()
        if hasattr(self, "style_actions"):
            for action_name, action in self.style_actions.items():
                action.setIcon(self._color_swatch_icon(STYLE_ACCENTS[action_name][0]))
                action.setChecked(action_name == self.accent_name)

        if hasattr(self, "connect_action"):
            self.connect_action.setIcon(self._material_icon("connect"))
            self.disconnect_action.setIcon(self._material_icon("disconnect"))
            self.save_parameters_action.setIcon(self._material_icon("save"))
            self.quit_action.setIcon(self._material_icon("quit"))

        if hasattr(self, "get_image_button"):
            self.get_image_button.setIcon(self._material_icon("measure", color="#ffffff"))
            self.start_sequence_button.setIcon(self._material_icon("play"))

        if hasattr(self, "overlay_tool_buttons"):
            for tool, button in self.overlay_tool_buttons.items():
                button.setIcon(self._overlay_tool_icon(tool))
        if hasattr(self, "correction_button"):
            self.correction_button.setIcon(self._overlay_tool_icon("correction"))
            for tool, button in self.correction_buttons.items():
                button.setIcon(self._overlay_tool_icon(tool))
        if hasattr(self, "channel_button"):
            self.channel_button.setIcon(self._overlay_tool_icon("channel"))
        if hasattr(self, "spectrum_channel_button"):
            self.spectrum_channel_button.setIcon(self._overlay_tool_icon("channel"))
        if hasattr(self, "overlay_menu_button"):
            self.overlay_menu_button.setIcon(self._overlay_tool_icon("tools"))
        if hasattr(self, "clear_overlays_button"):
            self.clear_overlays_button.setIcon(self._overlay_tool_icon("clear"))
        if hasattr(self, "parameter_panel"):
            self.parameter_panel.drift_reference_area.setIcon(
                self._overlay_tool_icon("scan_region")
            )

    def _set_accent(self, name):
        self.accent_name = name
        self._apply_theme()

    def _color_swatch_icon(self, color):
        pixmap = QPixmap(18, 18)
        pixmap.fill(Qt.transparent)
        painter = QPainter(pixmap)
        painter.setRenderHint(QPainter.Antialiasing)
        painter.setPen(QPen(QColor(self.theme_colors["text"]), 1))
        painter.setBrush(QColor(color))
        painter.drawRoundedRect(QRectF(2, 2, 14, 14), 3, 3)
        painter.end()
        return QIcon(pixmap)

    def _overlay_tool_icon(self, tool):
        pixmap = QPixmap(28, 28)
        pixmap.fill(Qt.transparent)

        painter = QPainter(pixmap)
        painter.setRenderHint(QPainter.Antialiasing)
        painter.setPen(QPen(QColor(self.theme_colors["text"]), 2))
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
        elif tool == "scan_region":
            painter.drawRect(QRectF(5, 6, 18, 16))
            painter.drawLine(QPointF(11, 14), QPointF(17, 14))
            painter.drawLine(QPointF(14, 11), QPointF(14, 17))
        elif tool == "ellipse":
            painter.drawEllipse(QRectF(5, 7, 18, 14))
            painter.setBrush(QColor("#f97316"))
            for point in (QPointF(14, 10), QPointF(10, 14), QPointF(14, 14), QPointF(18, 14), QPointF(14, 18)):
                painter.drawEllipse(point, 1.8, 1.8)
        elif tool == "correction":
            painter.drawLine(QPointF(5, 20), QPointF(23, 8))
            painter.setBrush(QColor("#f97316"))
            for x, y in ((8, 11), (12, 21), (16, 12), (20, 19)):
                painter.drawEllipse(QPointF(x, y), 1.8, 1.8)
        elif tool == "line_level":
            for i, y in enumerate((6, 10, 14, 18, 22)):
                painter.setPen(QPen(QColor("#1d4ed8" if i % 2 == 0 else "#60a5fa"), 2))
                painter.drawLine(QPointF(5, y), QPointF(23, y))
        elif tool == "plane_level":
            gradient = QLinearGradient(QPointF(5, 5), QPointF(23, 23))
            gradient.setColorAt(0, QColor("#1d4ed8"))
            gradient.setColorAt(1, QColor("#7dd3fc"))
            painter.setBrush(gradient)
            painter.drawRect(QRectF(5, 5, 18, 18))
        elif tool == "channel":
            for offset, color in ((0, "#f97316"), (4, self.accent_color), (8, self.theme_colors["text"])):
                painter.setBrush(QColor(color))
                painter.drawRoundedRect(QRectF(5, 5 + offset, 16, 8), 2, 2)
        elif tool == "colormap":
            gradient = QLinearGradient(QPointF(5, 0), QPointF(23, 0))
            for position, color in ((0, "#440154"), (0.5, "#21918c"), (1, "#fde725")):
                gradient.setColorAt(position, QColor(color))
            painter.setBrush(gradient)
            painter.drawRoundedRect(QRectF(5, 6, 18, 16), 3, 3)
        elif tool == "tools":
            painter.drawLine(QPointF(7, 21), QPointF(18, 10))
            painter.setBrush(QColor(self.accent_color))
            painter.drawEllipse(QPointF(21, 7), 3, 3)
            painter.setBrush(QColor("#f97316"))
            painter.drawEllipse(QPointF(7, 21), 2.4, 2.4)
            painter.drawEllipse(QPointF(21, 21), 2.4, 2.4)
        elif tool == "clear":
            painter.drawLine(QPointF(19, 4), QPointF(14, 13))
            painter.setBrush(QColor(self.accent_color))
            painter.drawPolygon([
                QPointF(11, 12), QPointF(17, 15), QPointF(24, 24),
                QPointF(8, 24), QPointF(8, 16),
            ])
            painter.setPen(QPen(QColor(self.theme_colors["text"]), 1))
            for x in (12, 16, 20):
                painter.drawLine(QPointF(x, 18), QPointF(x - 1, 24))
        elif tool == "paint":
            painter.setPen(QPen(QColor(self.theme_colors["text"]), 1))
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
        self.get_image_button.setIcon(self._material_icon("measure", color="#ffffff"))
        self.start_sequence_button = QPushButton("Start Sequence")
        self.start_sequence_button.setIcon(self._material_icon("play"))

        self.get_image_button.clicked.connect(self.get_image)
        self.start_sequence_button.clicked.connect(self.start_sequence)

        layout.addWidget(self.get_image_button)
        layout.addWidget(self.start_sequence_button)

        return box

    def _build_spectrum_group(self):
        group = QGroupBox("Spectrum")
        group.setObjectName("displayGroup")
        layout = QVBoxLayout(group)
        layout.setContentsMargins(9, 0, 9, 0)
        if pg is None:
            self.spectrum_plot = None
            layout.addWidget(QLabel("Install pyqtgraph to show spectra"))
        else:
            self.spectrum_plot = RoundedPlotWidget()
            self.spectrum_plot.getPlotItem().layout.setContentsMargins(12, 14, 12, 8)
            self.spectrum_plot.setMinimumHeight(60)
            self.spectrum_plot.setLabel("bottom", "Wavenumber", units="cm⁻¹")
            self.spectrum_plot.setLabel("left", "Amplitude", units="a.u.")
            for axis in ("bottom", "left"):
                # Keep the units as written (cm⁻¹, a.u., rad) instead of
                # rescaling them with SI prefixes such as kcm⁻¹.
                self.spectrum_plot.getAxis(axis).enableAutoSIPrefix(False)
            self.spectrum_plot.addLegend()
            layout.addWidget(self.spectrum_plot)
            self._apply_spectrum_theme()
        return group

    def _apply_spectrum_theme(self):
        if self.spectrum_plot is not None:
            self.spectrum_plot.setBackground(self.theme_colors["card"])
            for axis in ("bottom", "left"):
                self.spectrum_plot.getAxis(axis).setPen(self.theme_colors["text"])
                self.spectrum_plot.getAxis(axis).setTextPen(self.theme_colors["text"])
            if getattr(self, "_spectrum_channels_data", None):
                # Redraw so the curve picks up the new accent colour.
                self._draw_spectrum_channel(self.spectrum_channel_selector.currentText())

    @staticmethod
    def _spectrum_channels(data):
        """Plottable signal channels of a spectrum result, in measurement order."""
        channels = []
        for name in data:
            if name in SPECTRUM_AXIS_COLUMNS:
                continue
            try:
                values = np.ravel(np.asarray(data[name], dtype=float))
            except (TypeError, ValueError):
                continue
            if values.size >= 2:
                channels.append(name)
        return channels

    @staticmethod
    def _default_spectrum_channel(channels):
        if DEFAULT_SPECTRUM_CHANNEL in channels:
            return DEFAULT_SPECTRUM_CHANNEL
        amplitudes = [name for name in channels if name.startswith("O") and name.endswith("A")]
        return (amplitudes or channels or [""])[0]

    def _plot_spectrum(self, result):
        """Store a Fourier result, list its channels and plot the selected one."""
        data = result.get("spectra") or result.get("interferograms") or {}
        if not hasattr(data, "get"):
            data = {}
        channels = self._spectrum_channels(data)
        selected = self.spectrum_channel_selector.currentText()
        if selected not in channels:
            selected = self._default_spectrum_channel(channels)
        self._spectrum_channels_data = data
        self.spectrum_channel_selector.blockSignals(True)
        self.spectrum_channel_selector.clear()
        self.spectrum_channel_selector.addItems(channels)
        self.spectrum_channel_selector.setCurrentText(selected)
        self.spectrum_channel_selector.blockSignals(False)
        self.spectrum_channel_selector.setEnabled(bool(channels))
        self.spectrum_channel_selector.setToolTip(
            "Spectrum channel" if channels else "Measure a spectrum to choose its channel"
        )
        self._draw_spectrum_channel(selected)

    @Slot(str)
    def _display_spectrum_channel(self, channel):
        if not channel or not self._spectrum_channels_data:
            return
        self._draw_spectrum_channel(channel)
        self.status_field_2.setText(f"Spectrum: {channel}")

    def _draw_spectrum_channel(self, channel):
        if self.spectrum_plot is None:
            return
        self.spectrum_plot.clear()
        data = self._spectrum_channels_data
        if channel not in data:
            return
        y = np.ravel(np.asarray(data[channel], dtype=float))
        x = data.get("Wavenumber")
        x = None if x is None else np.ravel(np.asarray(x, dtype=float))
        xs = x if x is not None and x.size == y.size else np.arange(y.size)
        is_phase = channel.endswith("P")
        self.spectrum_plot.setLabel(
            "left", "Phase" if is_phase else "Amplitude", units="rad" if is_phase else "a.u."
        )
        self.spectrum_plot.plot(
            xs, y, pen=pg.mkPen(self.accent_color, width=2), name=channel
        )

    def _build_correction_popup(self):
        self.correction_popup = FloatingPanel(self, "correctionPopup")
        layout = QVBoxLayout(self.correction_popup)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(4)
        self.correction_buttons = {}
        for tool, label, tip in (
            ("line_level", "Line levelling", "Apply median line levelling to the displayed image"),
            ("plane_level", "Plane levelling", "Subtract a fitted plane (x and y order 1)"),
        ):
            button = QToolButton()
            button.setIcon(self._overlay_tool_icon(tool))
            button.setIconSize(QPixmap(28, 28).size())
            button.setText(label)
            button.setToolTip(tip)
            button.setCheckable(True)
            button.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
            button.setMinimumSize(190, 38)
            button.toggled.connect(self._processing_toggled)
            self.correction_buttons[tool] = button
            layout.addWidget(button)
        self.line_level_button = self.correction_buttons["line_level"]
        self.plane_level_button = self.correction_buttons["plane_level"]

    def _show_correction_popup(self):
        self.correction_popup.apply_theme(self.theme_colors)
        self.correction_popup.show_beside(self.correction_button)

    def get_image(self):
        panel = self.parameter_panel
        if not self.connected:
            self._show_simulated_spectrum()
            return
        if panel.active_tab_name() == "Rapid Scan":
            self._start_measurement(
                panel.current_parameters(), fourier_parameters=panel.rapid_scan_parameters()
            )
        else:
            self._start_measurement(panel.current_parameters())

    def start_overview_map(self):
        parameters = replace(self.overview_map_parameters)
        if not self.connected:
            self._show_simulated_overview(parameters)
            return
        self._start_measurement(parameters, overview=True)

    def _show_simulated_overview(self, settings):
        if self._measurement_thread is not None:
            self.status_field_4.setText("Measurement in progress")
            return
        try:
            data, parameters = read_simulated_overview(SIMULATED_OVERVIEW_FILE, settings)
        except Exception as error:
            self.status_field_4.setText("Simulated overview failed")
            QMessageBox.warning(self, "Overview Map", f"Could not load simulated overview: {error}")
            return
        self._measurement_label = "Overview Map (simulated)"
        self._measurement_is_fourier = False
        self._measurement_parameters = parameters
        self._single_measurement_succeeded(data, 0.0)

    def _show_simulated_spectrum(self):
        """Without an instrument, Measure Single loads a recorded spectrum."""
        if self._measurement_thread is not None:
            self.status_field_4.setText("Measurement in progress")
            return
        try:
            result = read_simulated_spectrum(SIMULATED_SPECTRUM_FILE)
        except Exception as error:
            self.status_field_4.setText("Simulated spectrum failed")
            QMessageBox.warning(self, "Measure Single", f"Could not load simulated spectrum: {error}")
            return
        self._measurement_label = "Measure Single (simulated)"
        self._measurement_is_fourier = True
        self._single_measurement_succeeded(result, 0.0)

    def start_reference_scan(self):
        reference = self.reference_area_parameters
        if reference is None:
            self.status_field_4.setText("Draw a reference rectangle first")
            QMessageBox.warning(self, "Reference", "Draw a rectangle to define the reference scan first.")
            return
        if reference.scan_area_x <= 0 or reference.scan_area_y <= 0:
            self.status_field_4.setText("Invalid reference area")
            QMessageBox.warning(self, "Reference", "Reference scan area must be greater than zero.")
            return
        self._start_measurement(replace(reference), reference=True)

    def _start_measurement(
        self, parameters, *, overview=False, reference=False, fourier_parameters=None
    ):
        label = (
            "Reference" if reference else "Overview Map" if overview
            else "Measure Single (Fourier)" if fourier_parameters else "Measure Single"
        )
        if not self.connected:
            self.status_field_4.setText("Connect first")
            QMessageBox.warning(self, label, "Connect to the instrument first.")
            return
        if self._disconnect_thread is not None:
            self.status_field_4.setText("Disconnect in progress")
            return
        if self._measurement_thread is not None:
            self.status_field_4.setText("Measurement in progress")
            return

        self._measurement_label = label
        self._measurement_parameters = parameters
        self._measurement_is_fourier = fourier_parameters is not None
        if fourier_parameters:
            self.status_field_2.setText("Measuring: 1 x 1 px")
            self.status_field_3.setText(f"{fourier_parameters['integration_time']:.1f} ms/px")
        else:
            self.status_field_2.setText(
                f"Measuring: {parameters.pixel_area_x} x {parameters.pixel_area_y} px"
            )
            self.status_field_3.setText(f"{parameters.integration_time:.1f} ms/px")
        self.status_field_4.setText(f"{label} running")
        self.get_image_button.setEnabled(False)
        self.parameter_panel.scan_start_button.setEnabled(False)
        self.parameter_panel.reference_start_button.setEnabled(False)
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
            overview=overview,
            reference=reference,
            fourier_parameters=fourier_parameters,
        )
        self._measurement_worker.moveToThread(self._measurement_thread)
        self._measurement_thread.started.connect(self._measurement_worker.run)
        self._measurement_worker.measured.connect(self._single_measurement_succeeded)
        self._measurement_worker.failed.connect(self._single_measurement_failed)
        self._measurement_worker.finished.connect(self._measurement_thread.quit)
        self._measurement_worker.finished.connect(self._measurement_worker.deleteLater)
        self._measurement_thread.finished.connect(self._single_measurement_finished)
        self._measurement_thread.finished.connect(self._measurement_thread.deleteLater)
        self._measurement_thread.start()

    @Slot(object, float)
    def _single_measurement_succeeded(self, image_data, elapsed_seconds):
        if getattr(self, "_measurement_is_fourier", False):
            self.spectrum_data = image_data
            self._plot_spectrum(image_data)
            self.status_field_2.setText("Measured: Fourier spectrum")
            self.status_field_3.setText(f"{elapsed_seconds / 60.0:.1f} min")
            self.status_field_4.setText(f"{self._measurement_label} complete")
            return
        try:
            if not image_data:
                raise ValueError("Scan finished, but no data was returned.")
            selected_channel = self.image_channel_selector.currentText()
            channel = (
                selected_channel if selected_channel in image_data else next(iter(image_data))
            )
            self.image_preview.set_image_data(self._display_data(image_data[channel]), channel)
            if self._measurement_parameters is not None:
                self.image_preview.set_image_parameters(
                    replace(self._measurement_parameters)
                )
        except Exception as error:
            self.status_field_4.setText("Preview failed")
            QMessageBox.warning(self, "Preview failed", str(error))
            return
        self._image_channels = image_data
        self.image_channel_selector.blockSignals(True)
        self.image_channel_selector.clear()
        self.image_channel_selector.addItems(list(image_data))
        self.image_channel_selector.setCurrentText(channel)
        self.image_channel_selector.blockSignals(False)
        self.image_channel_selector.setEnabled(True)
        self.status_field_2.setText(
            f"Measured: {channel}"
        )
        self.status_field_3.setText(f"{elapsed_seconds / 60.0:.1f} min")
        if selected_channel and selected_channel != channel:
            self.status_field_4.setText(f"{selected_channel} unavailable; showing {channel}")
        else:
            self.status_field_4.setText(f"{self._measurement_label} complete")

    @Slot(str)
    def _display_image_channel(self, channel):
        if not channel or not self._image_channels:
            return
        try:
            self.image_preview.set_image_data(
                self._display_data(self._image_channels[channel]), channel
            )
        except Exception as error:
            self.image_channel_selector.blockSignals(True)
            self.image_channel_selector.setCurrentText(self.image_preview.image_channel)
            self.image_channel_selector.blockSignals(False)
            self.status_field_4.setText("Preview failed")
            QMessageBox.warning(self, "Preview failed", str(error))
            return
        self.status_field_2.setText(f"Measured: {channel}")

    def _display_data(self, data):
        line_level = self.line_level_button.isChecked()
        plane = self.plane_level_button.isChecked()
        if not line_level and not plane:
            return data
        if BackgroundPolyFit is None or LineLevel is None:
            raise RuntimeError("Image processing requires pySNOM, which is not installed.")
        result = np.asarray(data, dtype=float)
        if line_level:
            result = self._transform_result(LineLevel(method="median").transform(result))
        if plane:
            result = self._transform_result(
                BackgroundPolyFit(xorder=1, yorder=1).transform(result)
            )
        return result

    @staticmethod
    def _transform_result(output):
        return output[0] if isinstance(output, tuple) else output

    def _processing_toggled(self, *_):
        channel = self.image_channel_selector.currentText()
        if not self._image_channels or channel not in self._image_channels:
            return
        try:
            self.image_preview.set_image_data(
                self._display_data(self._image_channels[channel]), channel
            )
        except Exception as error:
            self._reset_corrections()
            self.status_field_4.setText("Image processing failed")
            QMessageBox.warning(self, "Image processing failed", str(error))
            return
        applied = []
        if self.line_level_button.isChecked():
            applied.append("line levelling")
        if self.plane_level_button.isChecked():
            applied.append("plane levelling")
        self.status_field_4.setText(
            "Applied: " + ", ".join(applied) if applied else "Showing original data"
        )

    def _reset_corrections(self):
        for button in self.correction_buttons.values():
            button.blockSignals(True)
            button.setChecked(False)
            button.blockSignals(False)

    @Slot(str)
    def _single_measurement_failed(self, message):
        self.status_field_4.setText(f"{self._measurement_label} failed")
        QMessageBox.critical(self, f"{self._measurement_label} failed", message)

    @Slot()
    def _single_measurement_finished(self):
        self._measurement_thread.wait()
        self._measurement_thread = None
        self._measurement_worker = None
        self.get_image_button.setEnabled(True)
        self.parameter_panel.scan_start_button.setEnabled(True)
        self.parameter_panel.reference_start_button.setEnabled(True)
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
