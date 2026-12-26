#!/usr/bin/env python
# coding: utf-8

"""
GUI scaffold for the whitelight step-scan workflow.

The microscope measurement stack is imported lazily when connecting, so the GUI
can still open on machines without the neaSNOM SDK.
"""

import sys
import math
import logging
import threading
import functools
from pathlib import Path
from dataclasses import dataclass, replace
from time import monotonic

import app_logging
import startup_splash
from collapsible import CollapsibleGroupBox

if __name__ == "__main__":
    # First, so that errors of the slow imports below are logged as well.
    app_logging.setup_logging()
    # Before the slow imports below, which are most of the startup time.
    startup_splash.show_splash()

import numpy as np
from PySide6.QtCore import QLocale, QObject, QPoint, QPointF, QThread, QRectF, Qt, QTimer, QUrl, Signal, Slot
from PySide6.QtGui import (
    QAction, QBrush, QColor, QDesktopServices, QIcon, QImage, QKeySequence, QShortcut, QLinearGradient, QPainter, QPainterPath, QPalette, QPen, QPixmap, QPolygonF, QRegion,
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
    QFileDialog,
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
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSplitter,
    QSpinBox,
    QStatusBar,
    QStyle,
    QTabWidget,
    QToolButton,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from scan_control import (
    MIRROR_POSITION_MAX,
    MIRROR_POSITION_MIN,
    TIP_APPROACHING,
    TIP_IN_CONTACT,
    TIP_RETRACTED,
    CustomWhiteLightScan,
    LiveImageMonitor,
    ScanProgressMonitor,
    TipPositionMonitor,
    move_tip,
    TipStateMonitor,
    interferometer_range,
    neaSNOM,
    partial_image,
    read_tip_state,
)
from rapid_scan_sequence import (
    POINT,
    DriftCorrectedRapidScan,
    MicroscopeRapidScanner,
    RapidPoint,
    SimulatedRapidScanner,
    OPTICAL_CHANNELS,
    average_spectra,
    fourier_scan,
    simulated_interferogram_updates,
    simulated_interferograms,
)
from step_scan_sequence import (
    DRIFT_CHANNEL,
    DriftCorrectedStepScan,
    MicroscopeStepScanner,
    SimulatedStepScanner,
    StepScanStopped,
    estimated_duration,
    spectral_bandwidth,
    spectral_resolution,
    step_scan_positions,
)
from step_scan_style import STYLE_ACCENTS, THEMES, material_style

try:
    import pyqtgraph as pg
except ImportError:
    pg = None

# step_scan_app, also when run as a script (__name__ is then "__main__").
log = logging.getLogger("step_scan_app")

# pySNOM is optional. On Python 3.9 pip installs a release that needs 3.10
# (it uses match statements), which raises SyntaxError on import.
PYSNOM_PROBLEM = None
try:
    from pySNOM.images import BackgroundPolyFit, LineLevel
except (ImportError, SyntaxError) as error:
    BackgroundPolyFit = None
    LineLevel = None
    if isinstance(error, SyntaxError):
        PYSNOM_PROBLEM = (
            f"the installed pySNOM does not support Python "
            f"{sys.version_info.major}.{sys.version_info.minor}"
        )
    else:
        PYSNOM_PROBLEM = f"pySNOM could not be imported ({error})"

try:
    from pySNOM.spectra import DataTypes, NormalizeSpectrum
except (ImportError, SyntaxError):
    DataTypes = None
    NormalizeSpectrum = None

try:
    from pySNOM.spectra import RotatePhase
except (ImportError, SyntaxError):
    RotatePhase = None


HOST = "nea-server"
FINGERPRINT = "af3b0d0f-cdbb-4555-9bdb-6fe200b64b51"
PATH_TO_DLL = ""
INPUT_WIDTH = 92
PAIR_INPUT_WIDTH = 84
LEFT_PANEL_WIDTH = 520
MIN_OVERLAY_SPACING_UM = 0.005
DEFAULT_OVERLAY_POINT_COUNT = 4
PAINT_GRID_SPACING_UM = 0.05
# Columns of nano-FTIR data that are axes or indices, not signal channels.
SPECTRUM_AXIS_COLUMNS = {"Wavenumber", "Row", "Column", "Omega", "Run", "Depth", "M"}
DEFAULT_SPECTRUM_CHANNEL = "O2A"
# Ring around points selected in the point list that have no spectrum plotted.
HIGHLIGHT_RING_COLOR = "#facc15"
# Default image colormap per kind of channel: names ending in A are
# amplitudes, names ending in P are phases (e.g. O2A, R-M1P); others, like Z.
DEFAULT_CHANNEL_COLORMAPS = {"amplitude": "blackbody", "phase": "seismic", "other": "gray"}
# Colours of point spectra plotted from the point list (a single measured
# spectrum uses the accent colour). They must read on the list's selection.
# "Distinct colors" in the spectrum colour tool; a colormap can be chosen instead.
SPECTRUM_DISTINCT_COLORS = "Distinct colors"
# Measurement state of a point in the point list, shown as an icon on its row.
POINT_PENDING, POINT_MEASURING, POINT_MEASURED = "pending", "measuring", "measured"
POINT_STATUS_TOOLTIPS = {
    POINT_PENDING: "Not measured",
    POINT_MEASURING: "Measuring",
    POINT_MEASURED: "Measured",
}
# Point names: a prefix (P<list number>, <linescan>_P<place on the line> or
# <areascan>_P<row><column>) and the user's text joined by this separator.
POINT_NAME_SEPARATOR = "_"
# Overlays whose points are listed as a group, with the key of the group's
# name in the overlay and the default name.
SCAN_GROUPS = {
    "line": ("linescan_name", "Linescan"),
    "rectangle": ("areascan_name", "Areascan"),
    "ellipse": ("areascan_name", "Areascan"),
}


def point_display_name(prefix, text):
    """`prefix`, followed by the user's text when there is one: P3_Gold edge."""
    return f"{prefix}{POINT_NAME_SEPARATOR}{text}" if text else prefix


# Check badge drawn beside measured points on the image (screen pixels).
MEASURED_CHECK_RADIUS = 6.0
MEASURED_CHECK_OFFSET = 8.0
POINT_STATUS_COLORS = {
    POINT_PENDING: "#94a3b8",
    POINT_MEASURING: "#3b82f6",
    POINT_MEASURED: "#22c55e",
}
# Time of one simulated point spectrum of the rapid scan.
SIMULATED_RAPID_POINT_MS = 1000
# Time of one simulated image of the step-scan sequence.
SIMULATED_STEP_SCAN_MS = 1000
STEP_SCAN_TAB = "Step Scan"
# Tabs on which Measure Single and Start Sequence are available.
ACQUISITION_TABS = ("Rapid Scan", STEP_SCAN_TAB)
ACQUISITION_TAB_TOOLTIP = "Available on the Rapid Scan and Step Scan tabs"
# Measurements do not approach the sample: they start only in contact.
TIP_OUT_OF_CONTACT_MESSAGE = (
    "The tip is out of contact with the sample.\n\n"
    "Approach the sample before starting the measurement.\n\n"
    "neaSCAN may still show contact if another program retracted the tip. If so, "
    "retract the tip in neaSCAN and approach again."
)
TIP_APPROACHING_MESSAGE = (
    "The tip is still approaching the sample.\n\n"
    "Wait until it is in contact before starting the measurement."
)
# Measure Single on the Step Scan tab: a scan of the drift reference area.
DRIFT_REFERENCE_SINGLE_LABEL = "Measure Single (drift reference)"
# Tip state field in the status bar: text and the colour of its dot.
TIP_STATE_DISPLAY = {
    TIP_APPROACHING: ("Approaching\u2026", "#f59e0b"),
    TIP_IN_CONTACT: ("In contact", "#22c55e"),
    TIP_RETRACTED: ("Retracted", "#94a3b8"),
}
# Time the offline Measure Single and Overview Map take, to show progress.
SIMULATED_SINGLE_MS = 3000
# Longest wait for disconnecting when the window closes.
DISCONNECT_ON_CLOSE_SECONDS = 10
SIMULATED_OVERVIEW_MS = 5000
# How often simulated progress is redrawn.
SIMULATED_PROGRESS_TICK_MS = 100


def pixel_size_text(area_um, pixels):
    """One pixel of `area_um` um over `pixels` pixels: in nm below 1 um,
    else in um; an em dash without pixels or area."""
    if pixels <= 0 or area_um <= 0:
        return "\u2014"
    size_um = area_um / pixels
    if size_um < 1.0:
        size_nm = size_um * 1000.0
        return f"{size_nm:.1f} nm" if size_nm >= 10 else f"{size_nm:.2f} nm"
    return f"{size_um:.3f} \u00b5m"


def scan_speed_text(area_x_um, pixels_x, integration_time_ms):
    """Speed of the tip along x: the x size over the time of one line
    (pixels x integration time per pixel), e.g. "1.52 \u00b5m/s"; an em
    dash without size, pixels or integration time."""
    if area_x_um <= 0 or pixels_x <= 0 or integration_time_ms <= 0:
        return "\u2014"
    speed = area_x_um / (pixels_x * integration_time_ms / 1000.0)
    if speed < 1.0:
        return f"{speed * 1000.0:.3g} nm/s"
    return f"{speed:.3g} \u00b5m/s"


def rapid_point_seconds(spectral_pixels, averaging, integration_time_ms):
    """Estimated time (s) of one rapid-scan spectrum: spectral pixels x
    averaging x integration time per pixel, without scanner overhead.
    Rounded to the microsecond, so float fuzz does not add a second."""
    seconds = max(0, spectral_pixels) * max(0, averaging) * max(0.0, integration_time_ms) / 1000.0
    return round(seconds, 6)


def _combo_milliseconds(combo):
    """The integration time (ms) chosen in `combo`; 0 if none."""
    try:
        return float(combo.currentText())
    except ValueError:
        return 0.0


def format_pixel_size(area_x, pixels_x, area_y, pixels_y):
    """Pixel size along x and y: "x 14.9 nm \u00b7 y 14.9 nm"."""
    return f"x {pixel_size_text(area_x, pixels_x)} \u00b7 y {pixel_size_text(area_y, pixels_y)}"


def format_duration(seconds):
    """Seconds as m:ss, or h:mm:ss from an hour on (rounded up)."""
    total = max(0, int(math.ceil(seconds)))
    hours, rest = divmod(total, 3600)
    minutes, secs = divmod(rest, 60)
    return f"{hours}:{minutes:02d}:{secs:02d}" if hours else f"{minutes}:{secs:02d}"


def format_hms(seconds):
    """Seconds as h:mm:ss (rounded up), e.g. 0:05:00."""
    total = max(0, int(math.ceil(seconds)))
    hours, rest = divmod(total, 3600)
    minutes, secs = divmod(rest, 60)
    return f"{hours}:{minutes:02d}:{secs:02d}"


def format_progress(fraction, remaining_seconds=None):
    """Status bar text of a running acquisition, e.g. "42 % · 3:15 left"."""
    text = f"{min(max(fraction, 0.0), 1.0) * 100:.0f} %"
    if remaining_seconds is not None and math.isfinite(remaining_seconds):
        text += f" \u00b7 {format_duration(remaining_seconds)} left"
    return text
# Curves of the Sequence drift plot.
DRIFT_CURVE_COLORS = {"x": "#f97316", "y": "#38bdf8"}
SPECTRUM_CURVE_COLORS = (
    "#f97316", "#22c55e", "#e11d48", "#a855f7", "#eab308",
    "#14b8a6", "#ec4899", "#84cc16", "#38bdf8", "#94a3b8",
)


class InstrumentConnectionWorker(QObject):
    connected = Signal(object, object, object, object, object)
    failed = Signal(str)
    finished = Signal()

    def __init__(self, host, fingerprint, path_to_dll):
        super().__init__()
        self.host = host
        self.fingerprint = fingerprint
        self.path_to_dll = path_to_dll
        # The connected instrument, for closing it if nobody takes it.
        self.handler = None

    @Slot()
    def run(self):
        try:
            handler = neaSNOM(self.path_to_dll, self.fingerprint, self.host)
            handler.connect_to_sensor()
            self.handler = handler
        except Exception as error:
            log.exception("Connecting to %s failed", self.host)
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
                self.handler.close()
        except Exception as error:
            log.exception("Disconnecting failed")
            self.failed.emit(str(error))
        else:
            self.disconnected.emit()
        finally:
            self.finished.emit()


class SingleMeasurementWorker(QObject):
    measured = Signal(object, float)
    failed = Signal(str)
    finished = Signal()
    # Scan progress: fraction 0..1 and remaining seconds (None if unknown).
    progress = Signal(float, object)
    # Spectrum averaged so far, finished averaging runs and their total.
    partial = Signal(object, int, int)
    # Interferogram of an averaging run (so far), the run, the number of runs
    # and whether the run is finished.
    interferogram = Signal(object, int, int, bool)
    # Channels of a white-light image so far; NaN where not measured yet.
    image_partial = Signal(object)

    def __init__(
        self, handler, context, parameters, *, overview=False, reference=False,
        fourier_parameters=None,
    ):
        super().__init__()
        self.fourier_parameters = fourier_parameters
        self.handler = handler
        self.context = context
        self.parameters = parameters
        self.overview = overview
        self.reference = reference
        self._scan = None
        self._stop = threading.Event()

    def request_stop(self):
        """Cancel the running scan. Called from the GUI thread."""
        self._stop.set()
        scan = self._scan
        if scan is not None:
            try:
                scan.cancel_scan()
            except Exception:
                log.warning("Cancelling the scan failed; it may still run", exc_info=True)

    def stop_requested(self):
        return self._stop.is_set()

    def _scan_started(self, scan):
        self._scan = scan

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
                    # No light source: the scan keeps the one active in neaSCAN.
                    LaserSource=None,
                    **scan_parameters,
                )
            else:
                measurement = CustomWhiteLightScan(
                    self.handler,
                    mirror_position,
                    **scan_parameters,
                )

            start = time()
            with LiveImageMonitor(self.context, self.image_partial.emit), \
                    measurement as white_light:
                white_light.scan()
                self._scan_started(white_light)
                with ScanProgressMonitor(white_light, self.context, self.progress.emit):
                    white_light.wait_for_scan()
                if custom_scan and not white_light.is_completed:
                    name = "Reference" if self.reference else "Overview Map"
                    raise RuntimeError(f"{name} scan did not complete.")
                data = white_light.data

            if not data:
                raise RuntimeError("Scan finished, but no data was returned.")

            self.measured.emit(data, time() - start)
        except Exception as error:
            log.exception("Measurement failed")
            self.failed.emit(str(error))
        finally:
            self.finished.emit()


    def _run_fourier_scan(self):
        from time import time

        start = time()
        result = fourier_scan(
            self.handler, self.context, "Single_Fourier",
            self.parameters.scanner_position_x, self.parameters.scanner_position_y,
            self.fourier_parameters, rotation=self.parameters.rotation,
            progress=self.progress.emit, partial=self.partial.emit,
            interferogram=self.interferogram.emit, started=self._scan_started,
        )
        self.measured.emit(result, time() - start)


class NoReferenceAreaError(ValueError):
    """The step scan needs a drift reference area, and none is selected."""


NO_REFERENCE_AREA_MESSAGE = (
    "Select a drift reference area first. The step scan measures its images "
    "with the reference area's settings: draw it with the Reference area tool "
    "under Drift reference in the Overview Map tab."
)


class SequenceWorker(QObject):
    """Runs a measurement sequence in a worker thread (base of the step-scan
    and rapid-scan workers).

    After the purge delay the sequence's measurements run. The tip is neither
    approached nor departed: the sequence measures in the current tip state.
    Exactly one of completed, stopped or failed is emitted, then finished.
    Subclasses set `sequence` and `scanners` (with cancel()) and give the
    overall progress in _fraction.
    """

    step_started = Signal(object)
    step_measured = Signal(object, object)
    # Progress of the whole sequence: fraction 0..1, remaining seconds or None.
    progress = Signal(float, object)
    # Remaining purge delay in seconds.
    purging = Signal(float)
    completed = Signal(object, float)
    stopped = Signal(object)
    failed = Signal(str)
    finished = Signal()

    def __init__(self, sequence, scanners, *, purge_seconds=0.0):
        super().__init__()
        self.sequence = sequence
        self.scanners = [scanner for scanner in scanners if scanner is not None]
        for scanner in self.scanners:
            scanner.progress = self._scan_progress
        self.purge_seconds = max(0.0, float(purge_seconds))
        self._stop = threading.Event()
        self._started = None

    def request_stop(self):
        """Stop after cancelling the running scan. Called from the GUI thread."""
        self._stop.set()
        for scanner in self.scanners:
            scanner.cancel()

    def stop_requested(self):
        return self._stop.is_set()

    def _run_sequence(self):
        self.sequence.run(self._stop, self._step_started, self._step_measured)

    @Slot()
    def run(self):
        outcome = None
        try:
            deadline = monotonic() + self.purge_seconds
            while (remaining := deadline - monotonic()) > 0:
                self.purging.emit(remaining)
                if self._stop.wait(min(1.0, remaining)):
                    raise StepScanStopped()
            if self._stop.is_set():
                raise StepScanStopped()
            self._started = monotonic()
            self._run_sequence()
            outcome = ("completed", monotonic() - self._started)
        except StepScanStopped:
            outcome = ("stopped",)
        except Exception as error:
            if self._stop.is_set():
                log.info("Error while the sequence was stopping", exc_info=True)
                outcome = ("stopped",)
            else:
                log.exception("Sequence failed")
                outcome = ("failed", str(error))
        finally:
            if outcome is None:
                outcome = ("failed", "The sequence was interrupted.")
            if outcome[0] == "completed":
                self.completed.emit(self.sequence, outcome[1])
            elif outcome[0] == "stopped":
                self.stopped.emit(self.sequence)
            else:
                self.failed.emit(outcome[1])
            self.finished.emit()

    def _step_started(self, step):
        self.step_started.emit(step)
        self._scan_progress(0.0, None)

    def _step_measured(self, step, data):
        self.step_measured.emit(step, data)
        self._scan_progress(0.0)

    def _fraction(self, fraction):
        """Overall progress 0..1 with the running scan `fraction` done."""
        raise NotImplementedError

    def _scan_progress(self, fraction, _remaining=None):
        if self._started is None:
            return
        done = self._fraction(fraction)
        elapsed = monotonic() - self._started
        remaining = elapsed * (1.0 - done) / done if done > 0 else None
        self.progress.emit(done, remaining)


class StepScanSequenceWorker(SequenceWorker):
    """Runs a drift-corrected step-scan sequence in a worker thread."""

    # The image being measured and its channels so far.
    image_partial = Signal(object, object)

    def __init__(self, parameters, positions, scanner, *, purge_seconds=0.0):
        super().__init__(
            DriftCorrectedStepScan(parameters, positions, scanner), [scanner],
            purge_seconds=purge_seconds,
        )
        self.scanner = scanner
        scanner.partial = self.image_partial.emit

    def _fraction(self, fraction):
        sequence = self.sequence
        return (sequence.measured + min(max(float(fraction), 0.0), 1.0)) / sequence.total


class RapidScanSequenceWorker(SequenceWorker):
    """Runs a (drift-corrected) rapid scan in a worker thread. Points whose
    keys are passed to skip_points() before their turn are left out."""

    # Step, its spectrum averaged so far, finished averaging runs and total.
    step_partial = Signal(object, object, int, int)
    # Step, interferogram of one of its averaging runs (so far), the run, the
    # number of runs and whether the run is finished.
    step_interferogram = Signal(object, object, int, int, bool)
    # Progress of the running spectrum alone: fraction, remaining seconds.
    scan_progress = Signal(float, object)

    def __init__(self, sequence, point_scanner, reference_scanner=None):
        super().__init__(sequence, [point_scanner, reference_scanner])
        point_scanner.partial = self.step_partial.emit
        point_scanner.interferogram = self.step_interferogram.emit
        point_scanner.progress = self._spectrum_progress
        self._skipped = set()
        self._skipped_lock = threading.Lock()

    def skip_points(self, keys):
        """Leave out these points (e.g. deleted). Called from the GUI thread."""
        with self._skipped_lock:
            self._skipped.update(keys)

    def _spectrum_progress(self, fraction, remaining=None):
        self.scan_progress.emit(fraction, remaining)
        self._scan_progress(fraction, remaining)

    def _skip(self, point):
        with self._skipped_lock:
            return point.key in self._skipped

    def _run_sequence(self):
        self.sequence.run(self._stop, self._step_started, self._step_measured, skip=self._skip)

    def _fraction(self, fraction):
        return self.sequence.fraction(fraction)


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
    num_scans: int = 801
    restart_ifg_start_pos: float = 800.0
    restart_ifg_end_pos: float = 0.0


SIMULATED_OVERVIEW_FILE = Path(__file__).resolve().parent / "test_image.gwy"
SIMULATED_SEQUENCE_FOLDER = Path(__file__).resolve().parent / "test_spectrumdata"
SIMULATED_SEQUENCE_OVERVIEW_FILE = (
    SIMULATED_SEQUENCE_FOLDER
    / "2025-02-01 204401 WL TiO2-Ta2O5-850-air"
    / "2025-02-01 204401 WL TiO2-Ta2O5-850-air.gwy"
)
SIMULATED_SPECTRUM_FILE = (
    Path(__file__).resolve().parent
    / "test_spectrumdata"
    / "2025-02-01 210211 NF S TiO2-Ta2O5-850-air-s1-dark"
    / "2025-02-01 210211 NF S NORM TiO2-Ta2O5-850-air-s1-dark Spectra.txt"
)
# Reference spectrum added to the reference list by the simulated sequence.
SIMULATED_REFERENCE_FILE = (
    Path(__file__).resolve().parent / "2025-02-01 214307 NF S TiO2-Ta2O5-SiRef Spectra.txt"
)
# Largest pixel area of a scan, per axis.
MAX_PIXELS = 10000
# Height (px) of the Rapid Scan measurement points list, which the user can
# drag between the minimum and maximum.
RAPID_POINTS_DEFAULT_HEIGHT = 230
RAPID_POINTS_MIN_HEIGHT = 80
RAPID_POINTS_MAX_HEIGHT = 1200
DEFAULT_VIEW_SIZE_UM = 5.0
MIN_VIEW_SIZE_UM = 0.05
MAX_VIEW_SIZE_UM = 100.0
# Qt's largest widget size (QWIDGETSIZE_MAX): no maximum.
QWIDGETSIZE_MAX = 16777215
# Outline of the overview scan area in the image.
SCAN_AREA_COLOR = "#facc15"
# Radius (px) of the tip marker's ring at scale 1.
TIP_MARKER_RADIUS = 28
# The tip can be dragged within this range (um) of the scanner, x and y.
TIP_RANGE_UM = (0.0, 100.0)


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
    point_statuses_changed = Signal(list)
    color_range_changed = Signal(float, float)
    colormap_applied = Signal(str)
    # The tip marker was dragged to (x, y) in um and released.
    tip_move_requested = Signal(float, float)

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
        self.colormap_name = DEFAULT_CHANNEL_COLORMAPS["other"]
        # Colormap per kind of channel; a colormap chosen by the user replaces
        # the default for the kind of channel on display.
        self.channel_colormaps = dict(DEFAULT_CHANNEL_COLORMAPS)
        self.manual_range = None
        self._lut = None
        self.theme_background = QColor("#1e1e1e")
        self.theme_text = QColor("#cccccc")
        self.axis_color = QColor("#a6a6a6")
        self.axis_line_color = QColor("#737373")
        self.tip_position = QPointF(50.0, 50.0)
        # Where on the screen the tip marker was last drawn; None if outside.
        self._drawn_tip = None
        # Whether the overview scan area (of `parameters`) is outlined.
        self.scan_area_visible = False
        self.tip_marker_scale = 1.0
        # Whether the tip marker may be dragged now.
        self.tip_drag_allowed = lambda: True
        # While dragging the tip marker: where it is dragged to (um), and the
        # mouse position (px) and its distance to the tip (um) at the press.
        self.tip_target = None
        self._tip_press = None
        self._tip_grab_offset = None
        self._tip_hovered = False
        self.active_tool = None
        self.sticky_tool = False
        self.overlay_editing_enabled = False
        self.reference_editing_enabled = False
        self.overlays = []
        self._reported_points = []
        self.highlighted_points = []
        self.highlight_colors = {}
        self._next_linescan_number = 1
        self._next_areascan_number = 1
        # List order of the point units (see point_units); empty = drawing order.
        self._unit_order = []
        self._next_overlay_uid = 0
        self.reference_overlay = None
        # The latest drift reference scan, drawn in the reference rectangle.
        self.reference_image = None
        self.reference_image_channel = ""
        self._reference_image_bounds = None
        self._luts = {}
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

    def set_scan_area_visible(self, visible):
        """Outline the area of the overview parameters. It is no overlay: only
        the parameters change it, the mouse does not."""
        self.scan_area_visible = visible
        self.update()

    def scan_area_rect(self):
        """Screen rectangle of the outlined overview scan area; None if it is
        not shown or has no size."""
        area = self.parameters
        if not self.scan_area_visible or area.scan_area_x <= 0 or area.scan_area_y <= 0:
            return None
        half = QPointF(area.scan_area_x / 2.0, area.scan_area_y / 2.0)
        center = QPointF(area.scanner_position_x, area.scanner_position_y)
        return QRectF(
            self._phys_to_screen(center - half), self._phys_to_screen(center + half)
        ).normalized()

    def set_image_parameters(self, parameters, reset_view=True):
        self.image_parameters = parameters
        if not reset_view:
            self.update()
            return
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
        position = self._phys_to_screen(self.tip_position)
        if not self._canvas_rect().contains(position):
            position = None
        drawn = self._drawn_tip
        # Repaint only for a visible move: the position is set many times a
        # second and is never quite still.
        if position is None or drawn is None:
            moved = position is not drawn
        else:
            moved = math.hypot(position.x() - drawn.x(), position.y() - drawn.y()) >= 0.5
        if moved:
            self.update()

    def _tip_hit(self, screen_point):
        """Whether pressing at `screen_point` grabs the tip marker. Drawing
        tools, points and the handles of overlays come first; the inside of
        an overlay does not, as the tip often is within a scan area."""
        if self.active_tool is not None or not self.tip_drag_allowed():
            return False
        canvas = self._canvas_rect()
        position = self._phys_to_screen(self.tip_position)
        if not canvas.contains(screen_point) or not canvas.contains(position):
            return False
        if self._point_distance(screen_point, position) > TIP_MARKER_RADIUS * self.tip_marker_scale:
            return False
        if not (self.overlay_editing_enabled or self.reference_editing_enabled):
            return True
        if self.selected_overlay is not None and self._selected_delete_rect().contains(screen_point):
            return False
        _, mode = self._hit_test(screen_point, reference_only=not self.overlay_editing_enabled)
        return mode in (None, "move")

    def _start_tip_drag(self, position):
        phys = self._screen_to_phys(position)
        self._tip_press = QPointF(position)
        self._tip_grab_offset = phys - self.tip_position
        self.tip_target = QPointF(self.tip_position)
        self.setCursor(Qt.ClosedHandCursor)
        self.update()

    def _drag_tip(self, position):
        low, high = TIP_RANGE_UM
        target = self._screen_to_phys(position) - self._tip_grab_offset
        self.tip_target = QPointF(
            min(max(target.x(), low), high), min(max(target.y(), low), high)
        )
        self.mouse_position_changed.emit(
            f"Tip to x: {self.tip_target.x():.2f} um, y: {self.tip_target.y():.2f} um"
        )
        self.update()

    def cancel_tip_drag(self):
        self.tip_target = self._tip_press = self._tip_grab_offset = None
        self._tip_hovered = False
        self.unsetCursor()
        self.update()

    def _finish_tip_drag(self, position):
        """Request the move, unless the marker was only clicked, released
        outside the image or may no longer be moved."""
        self._drag_tip(position)
        target = self.tip_target
        dragged = self._point_distance(position, self._tip_press) > 4
        self.cancel_tip_drag()
        if dragged and self._canvas_rect().contains(position) and self.tip_drag_allowed():
            self.tip_move_requested.emit(target.x(), target.y())

    def _update_tip_hover(self, position):
        """An open hand over the tip marker shows that it can be dragged."""
        hovered = self._tip_hit(position)
        if hovered != self._tip_hovered:
            self._tip_hovered = hovered
            if hovered:
                self.setCursor(Qt.OpenHandCursor)
            else:
                self.unsetCursor()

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
        colormap = self.channel_colormaps[self.channel_kind(channel)]
        if colormap != self.colormap_name or self._lut is None:
            self._load_colormap(colormap)
        self._rebuild_image()

    @staticmethod
    def channel_kind(channel):
        """'amplitude' for channels ending in A, 'phase' for P, else 'other'."""
        if channel.endswith("A"):
            return "amplitude"
        if channel.endswith("P"):
            return "phase"
        return "other"

    def _load_colormap(self, name):
        self._lut = self._colormap_lut(name)
        self.colormap_name = name
        self.colormap_applied.emit(name)

    def _colormap_lut(self, name):
        lut = self._luts.get(name)
        if lut is None:
            from cmap import Colormap

            samples = np.asarray(Colormap(name)(np.linspace(0.0, 1.0, 256)), dtype=float)
            lut = self._luts[name] = (samples[:, :3] * 255).astype(np.uint8)
        return lut

    def set_reference_image(self, data, channel, parameters):
        """Show a drift reference scan over the image, in the area that
        `parameters` (scanner position, scan area) give: the reference
        rectangle. It uses the colormap of its kind of channel and its own
        data range. It is hidden once the reference rectangle is moved,
        resized or deleted, as the scan no longer shows that area."""
        array = np.squeeze(np.asarray(data, dtype=float))
        if array.ndim != 2:
            raise ValueError(f"Expected 2D image data, got shape {array.shape}.")
        finite = array[np.isfinite(array)]
        if finite.size == 0:
            raise ValueError("Image data contains no finite values.")
        low, high = float(finite.min()), float(finite.max())
        if high <= low:
            index = np.zeros(array.shape, dtype=np.intp)
        else:
            scaled = (np.nan_to_num(array, nan=low) - low) / (high - low)
            index = np.clip(scaled * 255.0, 0, 255).astype(np.intp)
        lut = self._colormap_lut(self.channel_colormaps[self.channel_kind(channel)])
        # Row 0 at the top, as the main image.
        rgb = np.ascontiguousarray(lut[index])
        height, width, _ = rgb.shape
        self.reference_image = QImage(rgb.data, width, height, width * 3, QImage.Format_RGB888).copy()
        self.reference_image_channel = channel
        half_x, half_y = parameters.scan_area_x / 2.0, parameters.scan_area_y / 2.0
        x, y = parameters.scanner_position_x, parameters.scanner_position_y
        self._reference_image_bounds = (QPointF(x - half_x, y - half_y), QPointF(x + half_x, y + half_y))
        self.update()

    def clear_reference_image(self):
        if self.reference_image is not None:
            self.reference_image = None
            self.reference_image_channel = ""
            self._reference_image_bounds = None
            self.update()

    def reference_image_rect(self):
        """Screen rectangle the reference scan is drawn in, or None when there
        is none or the reference rectangle no longer shows the scanned area."""
        if self.reference_image is None:
            return None
        low, high = self._reference_image_bounds
        if self.reference_overlay is not None:
            corners = self.reference_overlay["points"]
            if len(corners) < 2:
                return None
            left, right = sorted((corners[0].x(), corners[1].x()))
            bottom, top = sorted((corners[0].y(), corners[1].y()))
            tolerance = 1e-6 * max(1.0, high.x() - low.x(), high.y() - low.y())
            if max(
                abs(left - low.x()), abs(right - high.x()), abs(bottom - low.y()), abs(top - high.y())
            ) > tolerance:
                return None
        return QRectF(self._phys_to_screen(low), self._phys_to_screen(high)).normalized()

    def set_colormap(self, name):
        """Apply a colormap chosen by the user; it is kept for this kind of channel."""
        self._load_colormap(name)
        if self.image_channel:
            self.channel_colormaps[self.channel_kind(self.image_channel)] = name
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
            self._load_colormap(self.colormap_name)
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
        # The y axis points down on screen, so data row 0 (low y) is drawn at
        # the top of the scan area. Only the display is affected: the data and
        # physical coordinates of the axes, overlays and points are unchanged.
        # Pixels without a value (not measured yet) are transparent.
        height, width = index.shape
        rgba = np.empty((height, width, 4), dtype=np.uint8)
        rgba[..., :3] = self._lut[index]
        rgba[..., 3] = np.where(np.isnan(self.image_data), 0, 255)
        self.image = QImage(rgba.data, width, height, width * 4, QImage.Format_RGBA8888).copy()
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

    # Display convention: x grows to the right and y grows downwards (y_min at
    # the top of the canvas). Every screen position goes through these two.
    def _screen_to_phys(self, point):
        canvas = self._canvas_rect()
        x_min, x_max, y_min, y_max = self._physical_bounds()
        x = x_min + (point.x() - canvas.left()) / canvas.width() * (x_max - x_min)
        y = y_min + (point.y() - canvas.top()) / canvas.height() * (y_max - y_min)
        return QPointF(x, y)

    def _phys_to_screen(self, point):
        canvas = self._canvas_rect()
        x_min, x_max, y_min, y_max = self._physical_bounds()
        x = canvas.left() + (point.x() - x_min) / (x_max - x_min) * canvas.width()
        y = canvas.top() + (point.y() - y_min) / (y_max - y_min) * canvas.height()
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

        return self._area_grid(overlay)[0]

    def _area_grid(self, overlay):
        """(points, (row, column) of each point, rows, columns) of a rectangle
        or ellipse grid. Rows run from the corner the area was drawn from;
        an ellipse leaves out the cells outside it."""
        anchor, moving = overlay["points"]
        left, right, bottom, top = self._normalized_rect(overlay)
        points = []
        cells = []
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
        for row, y in enumerate(y_values):
            for column, x in enumerate(x_values):
                if overlay["type"] == "ellipse":
                    rx = max((right - left) / 2.0, 1e-9)
                    ry = max((top - bottom) / 2.0, 1e-9)
                    cx = (left + right) / 2.0
                    cy = (bottom + top) / 2.0
                    if ((x - cx) / rx) ** 2 + ((y - cy) / ry) ** 2 > 1.0:
                        continue
                points.append(QPointF(x, y))
                cells.append((row, column))
        return points, cells, len(y_values), len(x_values)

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
        """Give every new line or area its group name: Linescan 1, Linescan 2,
        ... and Areascan 1, Areascan 2, ...

        Each counter only grows, so a name is never reused while such
        overlays exist; it starts again from 1 once none is left. Naming waits
        while an overlay is being dragged. Point names need no defaults: they
        start with P<list number> or are made from the group's name (see
        overlay_point_records). Names typed for points beyond a shrunk grid
        are dropped.
        """
        if self.drag_mode is not None:
            return
        counters = {"Linescan": "_next_linescan_number", "Areascan": "_next_areascan_number"}
        present = set()
        for overlay in self.overlays:
            group = SCAN_GROUPS.get(overlay["type"])
            if group is not None:
                key, default = group
                present.add(default)
                if key not in overlay:
                    counter = counters[default]
                    overlay[key] = f"{default} {getattr(self, counter)}"
                    setattr(self, counter, getattr(self, counter) + 1)
                overlay.pop("names", None)
                continue
            names = overlay.get("names")
            if names:
                count = len(self._generated_points(overlay))
                for index in [index for index in names if index >= count]:
                    del names[index]
        for default, counter in counters.items():
            if default not in present:
                setattr(self, counter, 1)

    def _overlay_uid(self, overlay):
        """A stable id for an overlay (Python ids can be reused once it is gone)."""
        if "uid" not in overlay:
            self._next_overlay_uid += 1
            overlay["uid"] = self._next_overlay_uid
        return overlay["uid"]

    def _natural_units(self):
        """List units in drawing order: (key, overlay, generated indices). A
        line or area is one unit (its linescan or areascan); every other point
        is a unit of its own."""
        units = []
        for overlay in self.overlays:
            excluded = overlay.get("excluded", ())
            listed = [
                index for index in range(len(self._generated_points(overlay))) if index not in excluded
            ]
            if not listed:
                continue
            uid = self._overlay_uid(overlay)
            if overlay["type"] in SCAN_GROUPS:
                units.append((("group", uid), overlay, listed))
            else:
                units.extend((("point", uid, index), overlay, [index]) for index in listed)
        return units

    def point_units(self):
        """List units in list order: (key, overlay, generated indices).

        The order is the drawing order until rows are moved (reorder_points).
        Moved units keep their place; a new unit is placed after the unit
        drawn before it, so a new overlay goes to the end and a grown grid
        keeps its new points beside the old ones.
        """
        natural = self._natural_units()
        by_key = {unit[0]: unit for unit in natural}
        order = [key for key in self._unit_order if key in by_key]
        placed = set(order)
        previous = None
        for key, _, _ in natural:
            if key not in placed:
                position = order.index(previous) + 1 if previous is not None else 0
                order.insert(position, key)
                placed.add(key)
            previous = key
        self._unit_order = order
        return [by_key[key] for key in order]

    def reorder_points(self, permutation):
        """Put the list units (see point_units) in the order `permutation`
        gives as positions in the current order. Numbering follows the list."""
        units = self.point_units()
        if sorted(permutation) != list(range(len(units))):
            return
        self._unit_order = [units[position][0] for position in permutation]
        self.highlighted_points = []
        self.highlight_colors = {}
        self.update()
        self._notify_points()

    def _point_sources(self):
        """(overlay, generated index) for every listed point, in list order."""
        return [(overlay, index) for _, overlay, indices in self.point_units() for index in indices]

    def overlay_points(self):
        """(x, y) of every listed point, in list order."""
        generated = {}
        points = []
        for overlay, index in self._point_sources():
            if id(overlay) not in generated:
                generated[id(overlay)] = self._generated_points(overlay)
            point = generated[id(overlay)][index]
            points.append((point.x(), point.y()))
        return points

    @staticmethod
    def scan_name(overlay):
        """Name of the linescan or areascan an overlay casts ("" for others)."""
        group = SCAN_GROUPS.get(overlay["type"])
        return overlay.get(group[0], "") if group else ""

    @staticmethod
    def linescan_point_name(overlay, index):
        """Name of point `index` of a line: the linescan name followed by the
        point's place on the line, e.g. "Gold edge_P3". Places count along
        the line's grid, so deleting a point does not rename the others."""
        name = overlay.get("linescan_name", "")
        return point_display_name(name, f"P{index + 1}") if name else f"P{index + 1}"

    def areascan_point_name(self, overlay, index):
        """Name of point `index` of a rectangle or ellipse: the areascan name
        followed by the point's row and column, counted from 0: the point in
        the first row and second column of "Areascan 1" is "Areascan 1_P01".
        Rows and columns get as many digits as the larger of them needs."""
        return self._group_point_namer(overlay)(index)

    def _group_point_namer(self, overlay):
        """A function giving the name of point `index` of a line or area
        (the area's grid is worked out once, not for every point)."""
        if overlay["type"] == "line":
            return lambda index: self.linescan_point_name(overlay, index)
        _, cells, rows, columns = self._area_grid(overlay)
        width = len(str(max(rows, columns) - 1))
        name = overlay.get("areascan_name", "")

        def namer(index):
            row, column = cells[index]
            place = f"P{row:0{width}d}{column:0{width}d}"
            return point_display_name(name, place) if name else place
        return namer

    def point_name_texts(self):
        """The user's part of each listed point's name, in list order: the
        text after P<number> for a point, None for a linescan or areascan
        point (whose name is made from its group's)."""
        return [
            None if overlay["type"] in SCAN_GROUPS else overlay.get("names", {}).get(index, "")
            for overlay, index in self._point_sources()
        ]

    def overlay_point_records(self):
        """(x, y, name) for every listed point, in the order of overlay_points().

        A point is named P<its number in the list>, followed by the text typed
        for it (P3_Gold edge), so its name follows the list when points are
        reordered or deleted. A linescan point is <linescan>_P<place>, an
        areascan point <areascan>_P<row><column>."""
        records = []
        namers = {}
        sources = self._point_sources()
        for position, ((x, y), (overlay, index)) in enumerate(zip(self.overlay_points(), sources)):
            if overlay["type"] in SCAN_GROUPS:
                if id(overlay) not in namers:
                    namers[id(overlay)] = self._group_point_namer(overlay)
                name = namers[id(overlay)](index)
            else:
                name = point_display_name(f"P{position + 1}", overlay.get("names", {}).get(index, ""))
            records.append((x, y, name))
        return records

    def point_name(self, overlay, index):
        """Full name of a listed point, as in overlay_point_records ("" if not listed)."""
        for position, source in enumerate(self._point_sources()):
            if source[0] is overlay and source[1] == index:
                return self.overlay_point_records()[position][2]
        return ""

    def point_groups(self):
        """Scan group of each listed point, in list order: None for single
        points, else a dict with the group's `kind` ("line" or "area"), `key`
        (stable while the overlay exists), `number` (1, 2, ... per kind, in
        list order), `name` and listed point `count`; a linescan adds its
        `length` (um) and `angle` (degrees, counter-clockwise from +x), an
        areascan its `rows`, `columns`, `width` and `height` (um)."""
        groups = []
        numbers = {"line": 0, "area": 0}
        for _, overlay, indices in self.point_units():
            group = None
            if overlay["type"] in SCAN_GROUPS:
                kind = "line" if overlay["type"] == "line" else "area"
                numbers[kind] += 1
                group = {
                    "kind": kind,
                    "key": id(overlay),
                    "number": numbers[kind],
                    "name": self.scan_name(overlay),
                    "count": len(indices),
                }
                if kind == "line":
                    start, end = overlay["points"]
                    group["length"] = self._line_length(overlay)
                    group["angle"] = math.degrees(math.atan2(end.y() - start.y(), end.x() - start.x()))
                else:
                    _, _, rows, columns = self._area_grid(overlay)
                    width, height = self._area_size(overlay)
                    group.update(rows=rows, columns=columns, width=width, height=height)
            groups.extend([group] * len(indices))
        return groups

    def point_spectra(self):
        """Spectrum channels recorded at each listed point (None if none), in list order."""
        return [overlay.get("spectra", {}).get(index) for overlay, index in self._point_sources()]

    @staticmethod
    def _point_status(overlay, index):
        status = overlay.get("status", {}).get(index)
        if status is not None:
            return status
        return POINT_MEASURED if overlay.get("spectra", {}).get(index) is not None else POINT_PENDING

    @classmethod
    def overlay_locked(cls, overlay):
        """True once any point of the overlay is being measured or has been
        measured: its geometry, and so the measured positions, stay fixed."""
        indices = set(overlay.get("status", {})) | set(overlay.get("spectra", {}))
        return any(cls._point_status(overlay, index) != POINT_PENDING for index in indices)

    def point_statuses(self):
        """Measurement state of each listed point, in list order. A point
        without an explicit state is measured when it has a spectrum."""
        return [self._point_status(overlay, index) for overlay, index in self._point_sources()]

    def point_sources(self):
        """(overlay, index) of every listed point; stays valid while points
        before it are deleted, unlike positions in the list."""
        return self._point_sources()

    def set_point_state(self, overlay, index, status, spectrum=None):
        """Set a point's measurement state and, if given, its spectrum.
        Points no longer on the image are ignored."""
        if not any(overlay is known for known in self.overlays):
            return False
        overlay.setdefault("status", {})[index] = status
        if spectrum is not None:
            overlay.setdefault("spectra", {})[index] = spectrum
        if self.selected_overlay is not None and self.overlays[self.selected_overlay] is overlay:
            # A point that starts measuring mid-drag stays where it is measured.
            if self.drag_mode is not None and self.drag_original is not None:
                overlay["points"] = list(self.drag_original)
            self.drag_mode = None
        self.update()
        self.point_statuses_changed.emit(self.point_statuses())
        return True

    def set_scan_name(self, key, name):
        """Name the linescan or areascan whose point_groups key is `key`."""
        for overlay in self.overlays:
            if id(overlay) == key and overlay["type"] in SCAN_GROUPS:
                # An empty name is kept, as for points.
                overlay[SCAN_GROUPS[overlay["type"]][0]] = name
                self._notify_points()
                return

    set_linescan_name = set_scan_name

    def set_point_name(self, flat_index, name):
        """Set the text after P<number> of a point, by its position in overlay_points()."""
        sources = self._point_sources()
        if not 0 <= flat_index < len(sources):
            return
        overlay, point_index = sources[flat_index]
        if overlay["type"] in SCAN_GROUPS:
            # Linescan and areascan points are named after their group.
            return
        # `name` is the text after the P<number> prefix.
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
        self.highlight_colors = {}
        self.update()
        self._notify_points()

    def set_highlighted_points(self, indices):
        """Mark points (positions in overlay_points()) chosen in the point list.

        A new selection drops the ring colours; set_highlight_colors gives the
        rings the colours of the points' spectra.
        """
        self.highlighted_points = sorted(set(indices))
        self.highlight_colors = {}
        self.update()

    def set_highlight_colors(self, colors):
        """Ring colours by point position ({index: colour}); others stay the default."""
        self.highlight_colors = dict(colors)
        self.update()

    def _notify_points(self):
        self._assign_default_names()
        # (x, y, name, linescan, typed text) per point; see point_groups and
        # point_name_texts.
        records = [
            record + (group, text)
            for record, group, text in zip(
                self.overlay_point_records(), self.point_groups(), self.point_name_texts()
            )
        ]
        if records != self._reported_points:
            self._reported_points = records
            self.points_changed.emit(records)
            self.point_statuses_changed.emit(self.point_statuses())

    def delete_selected_overlay(self):
        if self.selected_overlay is None:
            return
        reference_deleted = False
        if 0 <= self.selected_overlay < len(self.overlays):
            if self.overlays[self.selected_overlay] is self.reference_overlay:
                self.reference_overlay = None
                self.clear_reference_image()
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

    def clear_points(self):
        """Remove every point overlay (points, lines, rectangles, ellipses)
        with their names, states and spectra. Scan regions, the drift
        reference area among them, are kept."""
        selected = (
            self.overlays[self.selected_overlay]
            if self.selected_overlay is not None and 0 <= self.selected_overlay < len(self.overlays)
            else None
        )
        self.overlays = [overlay for overlay in self.overlays if overlay["type"] == "scan_region"]
        self.selected_overlay = next(
            (index for index, overlay in enumerate(self.overlays) if overlay is selected), None
        )
        if self.drawing_overlay is not None and self.drawing_overlay["type"] != "scan_region":
            self.drawing_overlay = None
        self.drag_mode = None
        self.highlighted_points = []
        self.highlight_colors = {}
        self.update()
        self._notify_points()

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
        self.clear_reference_image()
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
        dialog.setObjectName("spacingDialog")
        dialog.setLocale(QLocale.c())
        is_line = overlay["type"] == "line"
        dialog.setWindowTitle("Line" if is_line else "Point spacing")
        layout = QFormLayout(dialog)
        layout.setContentsMargins(14, 14, 14, 12)
        layout.setHorizontalSpacing(12)
        layout.setVerticalSpacing(8)
        layout.setLabelAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        layout.setFieldGrowthPolicy(QFormLayout.AllNonFixedFieldsGrow)
        # The fields edit nothing until OK: the overlay, and so the points on
        # the image and in the point list, change only when the edit is accepted.

        def um_to_nm(value):
            return max(value, MIN_OVERLAY_SPACING_UM) * 1000.0

        def apply_edits(target):
            """Apply the field values to `target` (the overlay or a copy)."""
            if is_line:
                # Length and angle move the end point; the start point stays.
                start = target["points"][0]
                if (length_input.value(), angle_input.value()) == shown_geometry:
                    # Unedited (or edited back): keep the exact end point
                    # rather than one rebuilt from the rounded field values.
                    end = QPointF(overlay["points"][1])
                else:
                    angle = math.radians(angle_input.value())
                    end = QPointF(
                        start.x() + length_input.value() * math.cos(angle),
                        start.y() + length_input.value() * math.sin(angle),
                    )
                if end != target["points"][1]:
                    target["points"] = [QPointF(start), end]
                    self._reset_excluded_points(target)
            spacing = {"spacing": dx_input} if is_line else {"spacing_x": dx_input, "spacing_y": dy_input}
            for key, spin in spacing.items():
                value = max(spin.value() / 1000.0, MIN_OVERLAY_SPACING_UM)
                if target.get(key) != value:
                    target[key] = value
                    self._reset_excluded_points(target)
            return target

        def show_count():
            preview = dict(overlay, points=list(overlay["points"]))
            count = len(self._active_points(apply_edits(preview)))
            count_label.setText(f"{count} point{'' if count == 1 else 's'}")

        def number_input(value, decimals, minimum, maximum, step, suffix, tooltip, name):
            spin = QDoubleSpinBox()
            # Styled like the parameter fields: with plain NoButtons the
            # stylesheet leaves no room for the text and the number vanishes.
            spin.setObjectName("parameterSpinBox")
            spin.setAccessibleName(name)
            spin.setLocale(QLocale.c())
            spin.setDecimals(decimals)
            spin.setRange(minimum, maximum)
            spin.setSingleStep(step)
            spin.setSuffix(suffix)
            spin.setButtonSymbols(QAbstractSpinBox.NoButtons)
            spin.setKeyboardTracking(True)
            spin.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
            spin.setMinimumWidth(150)
            spin.setValue(value)
            spin.setToolTip(tooltip)
            return spin

        def spacing_input(value_um, tooltip, name):
            return number_input(
                um_to_nm(value_um), 1, 5.0, 1000000.0, 5.0, " nm", tooltip, name
            )

        count_label = QLabel()
        count_label.setObjectName("spacingCount")
        length_input = angle_input = None
        if is_line:
            start, end = overlay["points"]
            length_input = number_input(
                self._line_length(overlay), 3, MIN_OVERLAY_SPACING_UM, 2 * MAX_VIEW_SIZE_UM, 0.1,
                " um", "Length of the line; its start point stays in place", "length",
            )
            angle_input = number_input(
                math.degrees(math.atan2(end.y() - start.y(), end.x() - start.x())),
                1, -180.0, 180.0, 1.0, "\u00b0",
                "Direction of the line from its start point, counter-clockwise from +x",
                "angle",
            )
            angle_input.setWrapping(True)
            shown_geometry = (length_input.value(), angle_input.value())
            dx_input = spacing_input(
                overlay.get("spacing", MIN_OVERLAY_SPACING_UM),
                "Distance between points along the line", "spacing",
            )
            dy_input = None
            layout.addRow("Length", length_input)
            layout.addRow("Angle", angle_input)
            layout.addRow("Spacing", dx_input)
        else:
            dx_input = spacing_input(
                overlay.get("spacing_x", MIN_OVERLAY_SPACING_UM), "Distance between points along x", "dx"
            )
            dy_input = spacing_input(
                overlay.get("spacing_y", MIN_OVERLAY_SPACING_UM), "Distance between points along y", "dy"
            )
            layout.addRow("dx", dx_input)
            layout.addRow("dy", dy_input)
        layout.addRow("Points", count_label)
        show_count()

        for spin in (dx_input, dy_input, length_input, angle_input):
            if spin is not None:
                spin.valueChanged.connect(show_count)

        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel, dialog)
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        layout.addRow(buttons)
        dialog.adjustSize()

        dialog.move(global_position.toPoint())
        if dialog.exec() != QDialog.Accepted:
            return

        for spin in (dx_input, dy_input, length_input, angle_input):
            if spin is not None:
                spin.interpretText()
        apply_edits(overlay)
        self.update()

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

            y = canvas.top() + canvas.height() * t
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

    def _draw_measured_checks(self, painter, overlay):
        """A green check badge beside every measured point of the overlay,
        as in the point list."""
        excluded = overlay.get("excluded", ())
        points = self._generated_points(overlay)
        measured = [
            point for index, point in enumerate(points)
            if index not in excluded and self._point_status(overlay, index) == POINT_MEASURED
        ]
        if not measured:
            return
        painter.save()
        check = QPen(QColor(POINT_STATUS_COLORS[POINT_MEASURED]), 2)
        check.setCapStyle(Qt.RoundCap)
        check.setJoinStyle(Qt.RoundJoin)
        for point in measured:
            # Above right of the point, on a dark disc that keeps it readable
            # on any colormap.
            center = self._phys_to_screen(point) + QPointF(
                MEASURED_CHECK_OFFSET, -MEASURED_CHECK_OFFSET
            )
            painter.setPen(Qt.NoPen)
            painter.setBrush(QColor(15, 23, 42, 200))
            painter.drawEllipse(center, MEASURED_CHECK_RADIUS, MEASURED_CHECK_RADIUS)
            painter.setPen(check)
            painter.setBrush(Qt.NoBrush)
            r = MEASURED_CHECK_RADIUS
            painter.drawPolyline(QPolygonF([
                center + QPointF(-0.55 * r, 0.0),
                center + QPointF(-0.15 * r, 0.42 * r),
                center + QPointF(0.6 * r, -0.45 * r),
            ]))
        painter.restore()

    def _draw_highlighted_points(self, painter):
        if not self.highlighted_points:
            return
        points = self.overlay_points()
        painter.setBrush(Qt.NoBrush)
        # A dark halo under each ring keeps any colour readable on any colormap.
        halo = QPen(QColor(0, 0, 0, 150), 4)
        for index in self.highlighted_points:
            if not 0 <= index < len(points):
                continue
            center = self._phys_to_screen(QPointF(*points[index]))
            painter.setPen(halo)
            painter.drawEllipse(center, 8, 8)
            painter.setPen(QPen(QColor(self.highlight_colors.get(index, HIGHLIGHT_RING_COLOR)), 2))
            painter.drawEllipse(center, 8, 8)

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

        self._draw_measured_checks(painter, overlay)
        # A locked overlay cannot be reshaped, so it shows no handles.
        if selected and not self.overlay_locked(overlay):
            self._draw_handles(painter, overlay)

    def _draw_scan_area(self, painter, canvas):
        """The overview scan area, dashed, with a cross at its center."""
        rect = self.scan_area_rect()
        if rect is None:
            return
        painter.save()
        painter.setClipRect(canvas.adjusted(-2, -2, 2, 2))
        painter.setBrush(Qt.NoBrush)
        center = rect.center()
        # A dark line below keeps it readable on any colormap.
        for pen in (QPen(QColor(0, 0, 0, 150), 4), QPen(QColor(SCAN_AREA_COLOR), 2, Qt.DashLine)):
            painter.setPen(pen)
            painter.drawRect(rect)
            pen.setStyle(Qt.SolidLine)
            painter.setPen(pen)
            painter.drawLine(center - QPointF(6, 0), center + QPointF(6, 0))
            painter.drawLine(center - QPointF(0, 6), center + QPointF(0, 6))
        painter.restore()

    def _draw_tip_position_marker(self, painter, canvas):
        self._drawn_tip = None
        if self.parameters.scan_area_x <= 0 or self.parameters.scan_area_y <= 0:
            return
        position = self._phys_to_screen(self.tip_position)
        if not canvas.contains(position):
            return
        self._drawn_tip = position
        if self.tip_target is None:
            self._draw_tip_marker(painter, canvas, position)
        else:
            # The tip itself stays, faded, until the marker is released.
            self._draw_tip_marker(painter, canvas, position, opacity=0.35)
            self._draw_tip_marker(painter, canvas, self._phys_to_screen(self.tip_target))

    def _draw_tip_marker(self, painter, canvas, position, opacity=1.0):
        painter.save()
        painter.setOpacity(opacity)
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
        painter.drawEllipse(QPointF(0, 0), TIP_MARKER_RADIUS, TIP_MARKER_RADIUS)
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
            low = self._phys_to_screen(QPointF(
                geometry.scanner_position_x - x_half,
                geometry.scanner_position_y - y_half,
            ))
            high = self._phys_to_screen(QPointF(
                geometry.scanner_position_x + x_half,
                geometry.scanner_position_y + y_half,
            ))
            painter.drawImage(QRectF(low, high).normalized(), self.image)
        reference_rect = self.reference_image_rect()
        if reference_rect is not None:
            painter.drawImage(reference_rect, self.reference_image)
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

        self._draw_scan_area(painter, canvas)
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
                self.view_center.y() - delta.y() * scale,
            )
            self._clamp_view()
            self.update()
            return
        if self.tip_target is not None:
            self._drag_tip(event.position())
            return
        if self.drawing_overlay is None and self.drag_mode is None:
            self._update_tip_hover(event.position())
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
        if self.tip_target is not None:
            # Another button while dragging the tip: do not move it.
            self.cancel_tip_drag()
            return
        if event.button() == Qt.RightButton:
            self.reset_view()
            return
        if event.button() == Qt.MiddleButton:
            self._start_pan(event.position())
            return
        if event.button() != Qt.LeftButton:
            return
        if self._tip_hit(event.position()):
            self._start_tip_drag(event.position())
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
            if self.overlay_locked(self.overlays[index]):
                # Measured points stay where they were measured: the overlay
                # can be selected (and deleted) but not moved, resized or
                # re-gridded.
                self.drag_mode = None
                self.update()
                return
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
        if self.tip_target is not None:
            self._finish_tip_drag(event.position())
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
        if self.overlay_locked(overlay):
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
    return {"spectra": spectra}


def read_reference_spectrum(path):
    """Read a neaSNOM spectrum file to use as a reference spectrum.

    Returns a dict with the reference's name (the header's Description, or
    the file name), its channels and the file path.
    """
    from pySNOM.readers import NeaSpectralReader

    path = Path(path)
    data, params = NeaSpectralReader(str(path)).read()
    spectra = {name: np.asarray(values, dtype=float) for name, values in data.items()}
    if not any(name not in SPECTRUM_AXIS_COLUMNS for name in spectra):
        raise ValueError("No spectral channels found in the file.")
    description = params.get("Description") if hasattr(params, "get") else None
    return {"name": str(description or path.stem), "spectra": spectra, "path": path, "source": path.name}


def is_spectrum(data):
    """Whether `data` holds a signal channel of a spectrum, i.e. more than
    axes."""
    return bool(data) and any(name not in SPECTRUM_AXIS_COLUMNS for name in data)


def fourier_result_channels(result):
    """(channels, problem) of a Fourier scan result: its spectrum and "", or,
    without a spectrum, {} and the reason."""
    if not hasattr(result, "get"):
        return {}, "no data"
    spectra = result.get("spectra")
    if is_spectrum(spectra):
        return spectra, ""
    return {}, result.get("spectrum_error") or "the scan returned no spectral channels"


def spectrum_datatype(channel):
    """pySNOM DataType of a spectrum channel: a name ending in A after the
    harmonic number is an amplitude (O2A), one ending in P a phase (O2P).
    Other channels (Z, ...) return None and are not normalized."""
    if DataTypes is None or len(channel) < 2 or not channel[-2].isdigit():
        return None
    return {"A": DataTypes.Amplitude, "P": DataTypes.Phase}.get(channel[-1])


def read_simulated_sequence_spectra(folder):
    """Read the raw (not normalised) spectra of every "NF S" measurement in a folder.

    Each subfolder whose name contains "NF S" holds one point spectrum; only
    its files named "...NF S ... Spectra..." are read, not the normalised
    "...NF S NORM ..." ones. Subfolders are
    taken in name order, which is acquisition order (names start with the
    date and time). Returns one dict per file with the point's name
    (the header's Description), its scanner position in um, the spectrum
    channels and the header parameters.
    """
    from pySNOM.readers import NeaSpectralReader

    folder = Path(folder)
    if not folder.is_dir():
        raise FileNotFoundError(f"Folder not found: {folder}")
    records = []
    for subfolder in sorted(path for path in folder.iterdir() if path.is_dir() and "NF S" in path.name):
        for path in sorted(subfolder.iterdir()):
            name = path.name
            if not (path.is_file() and "NF S" in name and "Spectra" in name and "NORM" not in name):
                continue
            data, params = NeaSpectralReader(str(path)).read()
            x, y = (float(value) for value in params["ScannerCenterPosition"][:2])
            records.append({
                "name": str(params.get("Description") or path.stem),
                "position": (x, y),
                "spectra": {name: np.asarray(values, dtype=float) for name, values in data.items()},
                "parameters": params,
                "path": path,
            })
    if not records:
        raise ValueError(f"No 'NF S' spectra files (without NORM) found in {folder}")
    return records


@functools.lru_cache(maxsize=1)
def colormap_names():
    """Names of the colormaps offered in the colormap choosers, alphabetical."""
    from cmap import Catalog

    return tuple(sorted(
        Catalog().unique_keys(prefer_short_names=True, normalized_names=False),
        key=str.lower,
    ))


def colormap_colors(name, count):
    """`count` colours (hex) evenly spaced along a colormap, from start to end."""
    from cmap import Colormap

    if count <= 0:
        return []
    positions = np.linspace(0.0, 1.0, count) if count > 1 else np.array([0.5])
    samples = np.asarray(Colormap(name)(positions), dtype=float)
    return [QColor.fromRgbF(*sample[:3]).name() for sample in samples]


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
        names = colormap_names()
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

    def show_colormap(self, name):
        """Show the colormap in use without re-applying it."""
        self.colormap_box.blockSignals(True)
        self.colormap_box.setCurrentText(name)
        self.colormap_box.blockSignals(False)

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


class AxisLimitsPopup(FloatingPanel):
    """Floating panel to fix the spectrum plot's x and y axis limits.

    Editing a limit fixes that axis. Unticking "Fixed" only unlocks it: the
    view stays where it is and the mouse can move it again. "Auto" and
    "Autoscale Y" rescale on request. limits_changed carries the axis ("x" or
    "y") and its (low, high) limits, or None when the axis is unlocked.
    """

    limits_changed = Signal(str, object)
    autoscale_requested = Signal()
    autoscale_y_requested = Signal()

    AXES = (("x", "X (cm⁻¹)", 2), ("y", "Y", 6))

    def __init__(self, owner):
        super().__init__(owner, "axisLimitsPopup")
        layout = QGridLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setHorizontalSpacing(8)
        layout.setVerticalSpacing(6)
        layout.addWidget(QLabel("Min"), 0, 1)
        layout.addWidget(QLabel("Max"), 0, 2)
        self.min_spins, self.max_spins, self.fixed_boxes = {}, {}, {}
        for row, (axis, label, decimals) in enumerate(self.AXES, start=1):
            low, high = self._spin(decimals), self._spin(decimals)
            fixed = QCheckBox("Fixed")
            fixed.setToolTip(f"Keep the {axis} axis at these limits")
            layout.addWidget(QLabel(label), row, 0)
            layout.addWidget(low, row, 1)
            layout.addWidget(high, row, 2)
            layout.addWidget(fixed, row, 3)
            self.min_spins[axis], self.max_spins[axis], self.fixed_boxes[axis] = low, high, fixed
            low.valueChanged.connect(lambda _value, axis=axis: self._limit_edited(axis))
            high.valueChanged.connect(lambda _value, axis=axis: self._limit_edited(axis))
            fixed.toggled.connect(lambda checked, axis=axis: self._fixed_toggled(axis, checked))
        self.autoscale_y_button = QPushButton("Autoscale Y")
        self.autoscale_y_button.setToolTip(
            "Lock the x axis at the displayed range and fit y to the data shown"
        )
        self.autoscale_y_button.clicked.connect(self.autoscale_y_requested)
        self.auto_button = QPushButton("Auto")
        self.auto_button.setToolTip("Scale both axes automatically")
        self.auto_button.clicked.connect(self.reset_to_auto)
        buttons = QHBoxLayout()
        buttons.addWidget(self.autoscale_y_button)
        buttons.addWidget(self.auto_button)
        layout.addLayout(buttons, len(self.AXES) + 1, 0, 1, 4)

    @staticmethod
    def _spin(decimals):
        spin = QDoubleSpinBox()
        spin.setLocale(QLocale.c())
        spin.setDecimals(decimals)
        spin.setRange(-1e12, 1e12)
        spin.setKeyboardTracking(False)
        spin.setMinimumWidth(110)
        return spin

    def limits(self, axis):
        low, high = self.min_spins[axis].value(), self.max_spins[axis].value()
        return (low, high) if high > low else None

    def _limit_edited(self, axis):
        if self.fixed_boxes[axis].isChecked():
            self._emit(axis)
        else:
            # Checking the box emits the limits through _fixed_toggled.
            self.fixed_boxes[axis].setChecked(True)

    def _fixed_toggled(self, axis, checked):
        if checked:
            self._emit(axis)
        else:
            self.limits_changed.emit(axis, None)

    def _emit(self, axis):
        limits = self.limits(axis)
        if limits is not None:  # Wait until max is above min.
            self.limits_changed.emit(axis, limits)

    def apply_theme(self, colors):
        super().apply_theme(colors)
        # Colour the checkbox text through the palette: a stylesheet rule would
        # replace the native indicator and hide the unchecked box.
        for box in self.fixed_boxes.values():
            palette = box.palette()
            palette.setColor(QPalette.WindowText, QColor(colors["text"]))
            box.setPalette(palette)

    def set_fixed_limits(self, axis, limits):
        """Fix an axis at (low, high) as if typed in, and report it."""
        low, high = limits
        for spin, value in ((self.min_spins[axis], low), (self.max_spins[axis], high)):
            spin.blockSignals(True)
            spin.setValue(value)
            spin.blockSignals(False)
        box = self.fixed_boxes[axis]
        box.blockSignals(True)
        box.setChecked(True)
        box.blockSignals(False)
        self._emit(axis)

    def reset_to_auto(self):
        for box in self.fixed_boxes.values():
            box.setChecked(False)
        self.autoscale_requested.emit()

    def show_view_range(self, x_range, y_range):
        """Show the plotted range in the editors of axes that are not fixed."""
        for axis, (low, high) in (("x", x_range), ("y", y_range)):
            if self.fixed_boxes[axis].isChecked():
                continue
            for spin, value in ((self.min_spins[axis], low), (self.max_spins[axis], high)):
                spin.blockSignals(True)
                spin.setValue(value)
                spin.blockSignals(False)


class PhaseRotationPopup(FloatingPanel):
    """Floating panel with the parameters of pySNOM's RotatePhase.

    The rotation is `degree` at `wn_ref` and scales linearly with wavenumber,
    or, with "Constant shift", is `degree` everywhere (wn_ref is then unused).
    Editing a parameter switches the rotation on. `changed` is emitted on
    every change.
    """

    changed = Signal()

    def __init__(self, owner):
        super().__init__(owner, "phaseRotationPopup")
        layout = QFormLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setVerticalSpacing(6)

        self.enabled_box = QCheckBox("Rotate phase")
        self.enabled_box.setToolTip("Apply the phase rotation to the displayed phase spectra")
        self.degree_spin = self._spin(-3600.0, 3600.0, 2, " \u00b0")
        self.degree_spin.setValue(0.0)
        self.degree_spin.setToolTip(
            "Rotation in degrees: at Ref ({} cm\u207b\u00b9) (scaled linearly with wavenumber),\n"
            "or everywhere with a constant shift"
        )
        self.wn_ref_spin = self._spin(0.01, 100000.0, 1, " cm\u207b\u00b9")
        self.wn_ref_spin.setValue(1000.0)
        self.wn_ref_spin.setToolTip("Reference wavenumber at which the rotation equals the degree")
        self.constant_box = QCheckBox("Constant shift")
        self.constant_box.setToolTip("Shift the phase by the same angle at every wavenumber")
        self.note_label = QLabel("Applies to phase channels (\u2026P) only")
        self.note_label.setObjectName("popupNote")

        layout.addRow(self.enabled_box)
        layout.addRow("Angle", self.degree_spin)
        layout.addRow("Ref", self.wn_ref_spin)
        layout.addRow(self.constant_box)
        layout.addRow(self.note_label)

        self.enabled_box.toggled.connect(self._emit_changed)
        self.constant_box.toggled.connect(self._constant_toggled)
        self.degree_spin.valueChanged.connect(self._parameter_edited)
        self.wn_ref_spin.valueChanged.connect(self._parameter_edited)

    @staticmethod
    def _spin(minimum, maximum, decimals, suffix):
        spin = QDoubleSpinBox()
        spin.setLocale(QLocale.c())
        spin.setRange(minimum, maximum)
        spin.setDecimals(decimals)
        spin.setSuffix(suffix)
        spin.setKeyboardTracking(False)
        spin.setMinimumWidth(130)
        return spin

    def is_enabled(self):
        return self.enabled_box.isChecked()

    def parameters(self):
        """Keyword arguments for RotatePhase."""
        return {
            "degree": self.degree_spin.value(),
            "wn_ref": self.wn_ref_spin.value(),
            "constant_shift": self.constant_box.isChecked(),
        }

    def _constant_toggled(self, checked):
        self.wn_ref_spin.setEnabled(not checked)
        self._parameter_edited()

    def _parameter_edited(self, *_):
        if self.enabled_box.isChecked():
            self._emit_changed()
        else:
            # Checking the box emits changed through its toggled signal.
            self.enabled_box.setChecked(True)

    def _emit_changed(self, *_):
        self.changed.emit()

    def apply_theme(self, colors):
        super().apply_theme(colors)
        # As in AxisLimitsPopup: colour checkbox text through the palette.
        for box in (self.enabled_box, self.constant_box):
            palette = box.palette()
            palette.setColor(QPalette.WindowText, QColor(colors["text"]))
            box.setPalette(palette)
        self.note_label.setStyleSheet(f"color: {colors['muted']}; font-size: 11px;")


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


def point_status_pixmap(status, size=16):
    """Icon of a point's measurement state: a grey open circle when not
    measured, a blue hourglass while measuring, a green check when measured."""
    ratio = 2.0
    pixmap = QPixmap(int(size * ratio), int(size * ratio))
    pixmap.setDevicePixelRatio(ratio)
    pixmap.fill(Qt.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.Antialiasing)
    color = QColor(POINT_STATUS_COLORS.get(status, POINT_STATUS_COLORS[POINT_PENDING]))
    s = float(size)
    pen = QPen(color, s * 0.12)
    pen.setCapStyle(Qt.RoundCap)
    pen.setJoinStyle(Qt.RoundJoin)
    painter.setPen(pen)
    if status == POINT_MEASURED:
        painter.drawPolyline(QPolygonF([
            QPointF(s * 0.18, s * 0.52), QPointF(s * 0.40, s * 0.74), QPointF(s * 0.82, s * 0.28),
        ]))
    elif status == POINT_MEASURING:
        top, bottom, left, right = s * 0.14, s * 0.86, s * 0.24, s * 0.76
        painter.drawLine(QPointF(left - s * 0.04, top), QPointF(right + s * 0.04, top))
        painter.drawLine(QPointF(left - s * 0.04, bottom), QPointF(right + s * 0.04, bottom))
        painter.drawPolyline(QPolygonF([
            QPointF(left, top), QPointF(right, top), QPointF(s * 0.5, s * 0.5),
            QPointF(right, bottom), QPointF(left, bottom), QPointF(s * 0.5, s * 0.5),
            QPointF(left, top),
        ]))
        painter.setPen(Qt.NoPen)
        painter.setBrush(color)
        # Sand: some left in the top bulb, a heap in the bottom one.
        painter.drawPolygon(QPolygonF([
            QPointF(s * 0.36, s * 0.30), QPointF(s * 0.64, s * 0.30), QPointF(s * 0.5, s * 0.44),
        ]))
        painter.drawPolygon(QPolygonF([
            QPointF(s * 0.30, s * 0.82), QPointF(s * 0.70, s * 0.82), QPointF(s * 0.5, s * 0.66),
        ]))
    else:
        painter.drawEllipse(QPointF(s * 0.5, s * 0.5), s * 0.32, s * 0.32)
    painter.end()
    return pixmap


class ListRowItem(QWidget):
    """One row of a list in the parameter panel: index, editable name, a
    detail line and a delete button."""

    name_edited = Signal(str)
    delete_clicked = Signal()

    NAME_PLACEHOLDER = "Name"
    NAME_TOOLTIP = ""
    DELETE_TOOLTIP = "Delete this row"
    DELETE_NAME = "Delete row"

    def __init__(self, parent=None):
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
        self.name_edit.setPlaceholderText(self.NAME_PLACEHOLDER)
        self.name_edit.setToolTip(self.NAME_TOOLTIP)
        self.name_edit.setClearButtonEnabled(True)
        self.name_edit.textEdited.connect(self.name_edited)

        self.coordinates_label = QLabel()
        self.coordinates_label.setObjectName("pointCoordinates")

        self.delete_button = QToolButton()
        self.delete_button.setObjectName("pointDeleteButton")
        self.delete_button.setText("\u2715")
        self.delete_button.setToolTip(self.DELETE_TOOLTIP)
        self.delete_button.setAccessibleName(self.DELETE_NAME)
        self.delete_button.setFixedSize(24, 24)
        self.delete_button.clicked.connect(self.delete_clicked)

        layout.addWidget(self.index_label, 0, 0)
        layout.addWidget(self.name_edit, 0, 1)
        # Column 2 is left for an optional status icon.
        layout.addWidget(self.delete_button, 0, 3)
        layout.addWidget(self.coordinates_label, 1, 1, 1, 3)
        layout.setColumnStretch(1, 1)
        self._layout = layout

    def set_row(self, number, name, detail):
        self.index_label.setText(f"{number}")
        self.coordinates_label.setText(detail)
        # Only touch the editor when the text really differs, so updates that
        # echo the user's own typing never move the cursor.
        if self.name_edit.text() != name:
            self.name_edit.setText(name)

    def set_marker_color(self, color):
        """Colour the point number like its curve in the spectrum plot (None resets)."""
        self.index_label.setStyleSheet(f"color: {color}; font-weight: 700;" if color else "")

    def set_name_editable(self, editable, tooltip=None):
        self.name_edit.setReadOnly(not editable)
        self.name_edit.setClearButtonEnabled(editable)
        self.name_edit.setFocusPolicy(Qt.StrongFocus if editable else Qt.NoFocus)
        self.name_edit.setToolTip(self.NAME_TOOLTIP if tooltip is None else tooltip)

    def name(self):
        return self.name_edit.text()

    def coordinates_text(self):
        return self.coordinates_label.text()


class RapidPointItem(ListRowItem):
    """One row of the measurement point list: index, name, coordinates.

    A point's name is a fixed prefix (P<number>) shown beside the field,
    followed by the text typed in the field. A linescan point shows its whole
    name, read-only, and no prefix."""

    NAME_PLACEHOLDER = "Name"
    NAME_TOOLTIP = "Added to the point's P number: P3 and Gold edge make P3_Gold edge"
    DELETE_TOOLTIP = "Delete this point"
    DELETE_NAME = "Delete point"

    def __init__(self, number, x, y, name="", status=POINT_PENDING, parent=None, prefix=""):
        super().__init__(parent)
        self.status = None
        self.prefix_label = QLabel()
        self.prefix_label.setObjectName("pointPrefix")
        name_box = QWidget()
        name_layout = QHBoxLayout(name_box)
        name_layout.setContentsMargins(0, 0, 0, 0)
        name_layout.setSpacing(4)
        self._layout.removeWidget(self.name_edit)
        name_layout.addWidget(self.prefix_label)
        name_layout.addWidget(self.name_edit, 1)
        self._layout.addWidget(name_box, 0, 1)
        self.status_label = QLabel()
        self.status_label.setObjectName("pointStatus")
        self.status_label.setFixedSize(18, 18)
        self.status_label.setAlignment(Qt.AlignCenter)
        self._layout.addWidget(self.status_label, 0, 2)
        self.set_point(number, x, y, name, prefix)
        self.set_status(status)

    def set_point(self, number, x, y, name, prefix=""):
        """`name` is the field's text: the typed part, or a linescan point's whole name."""
        self.prefix_label.setText(prefix)
        self.prefix_label.setVisible(bool(prefix))
        self.set_row(number, name, f"x = {x:.4f} um    y = {y:.4f} um")

    def full_name(self):
        return point_display_name(self.prefix_label.text(), self.name()) if self.prefix_label.text() else self.name()

    def set_status(self, status):
        """Show the measurement state: POINT_PENDING, POINT_MEASURING or POINT_MEASURED."""
        if status == self.status:
            return
        self.status = status
        self.status_label.setPixmap(point_status_pixmap(status))
        tooltip = POINT_STATUS_TOOLTIPS.get(status, "")
        self.status_label.setToolTip(tooltip)
        self.status_label.setAccessibleName(tooltip)


def linescan_status(statuses):
    """One state for a linescan or areascan: measured when all its points are, measuring
    while any point is or once some are measured, else pending."""
    if statuses and all(status == POINT_MEASURED for status in statuses):
        return POINT_MEASURED
    if any(status in (POINT_MEASURING, POINT_MEASURED) for status in statuses):
        return POINT_MEASURING
    return POINT_PENDING


class ScanGroupItem(QWidget):
    """Header row of the points cast by one line (a linescan) or one
    rectangle or ellipse (an areascan): a chevron that shows or hides the
    points, the group's editable name, its geometry, a status icon summing up
    its points and a delete button for the whole group."""

    KIND_WORDS = {"line": "linescan", "area": "areascan"}

    toggled = Signal()
    delete_clicked = Signal()
    name_edited = Signal(str)

    def __init__(self, group, parent=None):
        super().__init__(parent)
        self.setLocale(QLocale.c())
        self.status = None
        self.statuses = []
        self.kind = group.get("kind", "line")
        word = self.KIND_WORDS[self.kind]
        layout = QGridLayout(self)
        layout.setContentsMargins(2, 4, 4, 4)
        layout.setHorizontalSpacing(6)
        layout.setVerticalSpacing(2)

        self.toggle_button = QToolButton()
        self.toggle_button.setObjectName("linescanToggle")
        self.toggle_button.setFixedSize(22, 22)
        self.toggle_button.setAutoRaise(True)
        self.toggle_button.clicked.connect(self.toggled)

        self.name_edit = QLineEdit()
        self.name_edit.setObjectName("linescanName")
        self.name_edit.setPlaceholderText(f"{word.capitalize()} name")
        self.name_edit.setToolTip(f"Name / title of this {word}; its points are named after it")
        self.name_edit.setClearButtonEnabled(True)
        self.name_edit.textEdited.connect(self.name_edited)
        self.detail_label = QLabel()
        self.detail_label.setObjectName("pointCoordinates")

        self.status_label = QLabel()
        self.status_label.setObjectName("pointStatus")
        self.status_label.setFixedSize(18, 18)
        self.status_label.setAlignment(Qt.AlignCenter)

        self.delete_button = QToolButton()
        self.delete_button.setObjectName("pointDeleteButton")
        self.delete_button.setText("✕")
        self.delete_button.setToolTip(f"Delete this {word} and all its points")
        self.delete_button.setAccessibleName(f"Delete {word}")
        self.delete_button.setFixedSize(24, 24)
        self.delete_button.clicked.connect(self.delete_clicked)

        layout.addWidget(self.toggle_button, 0, 0)
        layout.addWidget(self.name_edit, 0, 1)
        layout.addWidget(self.status_label, 0, 2)
        layout.addWidget(self.delete_button, 0, 3)
        layout.addWidget(self.detail_label, 1, 1, 1, 3)
        layout.setColumnStretch(1, 1)
        self.set_expanded(False)
        self.set_group(group)
        self.set_statuses([POINT_PENDING] * group["count"])

    def set_group(self, group):
        self.group = group
        name = group.get("name", "")
        # Only touch the editor when the text differs, so updates that echo
        # the user's own typing never move the cursor.
        if self.name_edit.text() != name:
            self.name_edit.setText(name)
        self._show_detail()

    def _show_detail(self):
        group = self.group
        count = group["count"]
        measured = sum(status == POINT_MEASURED for status in self.statuses)
        progress = f"{measured}/{count} measured · " if 0 < measured < count else ""
        if self.kind == "line":
            geometry = f"{group['length']:.3f} um \u00b7 {group['angle']:.1f}\u00b0"
        else:
            geometry = (
                f"{group['rows']} \u00d7 {group['columns']} grid \u00b7 "
                f"{group['width']:.3f} \u00d7 {group['height']:.3f} um"
            )
        self.detail_label.setText(
            f"{progress}{count} point{'' if count == 1 else 's'} \u00b7 {geometry}"
        )

    def set_expanded(self, expanded):
        self.expanded = expanded
        self.toggle_button.setArrowType(Qt.DownArrow if expanded else Qt.RightArrow)
        self.toggle_button.setToolTip("Hide the points" if expanded else "Show the points")

    def set_statuses(self, statuses):
        self.statuses = list(statuses)
        status = linescan_status(self.statuses)
        if status != self.status:
            self.status = status
            self.status_label.setPixmap(point_status_pixmap(status))
            tooltip = POINT_STATUS_TOOLTIPS.get(status, "")
            self.status_label.setToolTip(tooltip)
            self.status_label.setAccessibleName(tooltip)
        self._show_detail()

    def title(self):
        return self.name_edit.text()

    def detail_text(self):
        return self.detail_label.text()


LinescanItem = ScanGroupItem


class RapidPointTree(QTreeWidget):
    """The measurement point list. Its top-level rows (single points and
    linescans) can be dragged into a new order; the points inside a
    linescan cannot, and nothing can be dropped into a linescan.

    A drop does not move the rows itself: it emits `rows_moved` with the new
    order of the top-level rows, and the list is rebuilt from the points in
    their new order (item widgets would not survive a move anyway)."""

    rows_moved = Signal(list)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setDragEnabled(True)
        self.setAcceptDrops(True)
        self.setDropIndicatorShown(True)
        self.setDragDropMode(QAbstractItemView.InternalMove)
        self.setDefaultDropAction(Qt.MoveAction)

    @staticmethod
    def moved_order(count, rows, target):
        """Order of `count` rows after moving `rows` before row `target`
        (count = to the end): the moved rows keep their own order."""
        rows = sorted(set(row for row in rows if 0 <= row < count))
        rest = [row for row in range(count) if row not in rows]
        position = target - sum(1 for row in rows if row < target)
        return rest[:position] + rows + rest[position:]

    def move_rows(self, rows, target):
        """Move the top-level `rows` before top-level row `target`."""
        order = self.moved_order(self.topLevelItemCount(), rows, target)
        if order != list(range(self.topLevelItemCount())):
            self.rows_moved.emit(order)

    def _dragged_rows(self):
        return sorted(
            self.indexOfTopLevelItem(item) for item in self.selectedItems() if item.parent() is None
        )

    def _drop_target(self, event):
        """Top-level row the drop goes before, or None where it may not go."""
        position = event.position().toPoint()
        item = self.itemAt(position)
        if item is None:
            return self.topLevelItemCount()
        if item.parent() is not None:
            return None  # inside a linescan
        row = self.indexOfTopLevelItem(item)
        rect = self.visualItemRect(item)
        return row + 1 if position.y() > rect.center().y() else row

    def dragMoveEvent(self, event):
        if event.source() is not self or not self._dragged_rows() or self._drop_target(event) is None:
            event.ignore()
            return
        super().dragMoveEvent(event)
        event.accept()

    def dropEvent(self, event):
        target = self._drop_target(event) if event.source() is self else None
        rows = self._dragged_rows()
        # Ignored, so Qt neither moves nor removes the dragged rows; the list
        # is rebuilt in the new order once the drag is over.
        event.setDropAction(Qt.IgnoreAction)
        event.ignore()
        if target is not None and rows:
            QTimer.singleShot(0, lambda: self.move_rows(rows, target))


class VerticalResizeGrip(QWidget):
    """A thin handle below `target`: dragging it up or down sets the
    target's height between `minimum` and `maximum` pixels; a double click
    restores the height it had when the grip was made."""

    resized = Signal(int)

    def __init__(self, target, minimum, maximum, parent=None):
        super().__init__(parent)
        self.target = target
        self.minimum = minimum
        self.maximum = maximum
        self.default_height = self.target_height()
        self._drag_start = None
        self._color = QColor("#a6a6a6")
        self.setFixedHeight(10)
        self.setCursor(Qt.SizeVerCursor)
        self.setToolTip("Drag to resize the list; double-click to restore its size")
        self.setAccessibleName("Resize list")

    def set_color(self, color):
        self._color = QColor(color)
        self.update()

    def target_height(self):
        """The target's (fixed) height, also before it is laid out."""
        target = self.target
        if target.minimumHeight() == target.maximumHeight():
            return target.minimumHeight()
        return max(target.height(), self.minimum)

    def set_target_height(self, height):
        height = int(round(min(max(height, self.minimum), self.maximum)))
        if height != self.target_height() or self.target.maximumHeight() != height:
            self.target.setFixedHeight(height)
            self.resized.emit(height)
        return height

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            self._drag_start = (event.globalPosition().y(), self.target_height())
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self._drag_start is not None:
            start_y, start_height = self._drag_start
            self.set_target_height(start_height + event.globalPosition().y() - start_y)
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.LeftButton and self._drag_start is not None:
            self._drag_start = None
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def mouseDoubleClickEvent(self, event):
        if event.button() == Qt.LeftButton:
            self.set_target_height(self.default_height)
            event.accept()
            return
        super().mouseDoubleClickEvent(event)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        painter.setPen(Qt.NoPen)
        painter.setBrush(self._color)
        width = 36
        x = (self.width() - width) / 2
        for offset in (-2, 1):
            painter.drawRoundedRect(QRectF(x, self.height() / 2 + offset, width, 1.5), 0.75, 0.75)


class DriftPlot(QWidget):
    """Overall drift in x and y during a drift-corrected sequence: the sum of
    the drifts measured up to each step, one point per measured drift. A
    legend above the plot never covers the curves. Without pyqtgraph only a
    note is shown, and the drifts are still kept."""

    def __init__(self, x_label, theme_colors, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self._drifts = []
        self.curves = {}
        self.plot = None
        self.zero_line = None
        if pg is None:
            layout.addWidget(QLabel("Install pyqtgraph to show the drift"))
            return
        plot = RoundedPlotWidget()
        plot.getPlotItem().layout.setContentsMargins(8, 10, 10, 6)
        plot.setFixedHeight(220)
        plot.setLabel("bottom", x_label)
        plot.setLabel("left", "Overall drift", units="\u00b5m")
        for axis in ("bottom", "left"):
            plot.getAxis(axis).enableAutoSIPrefix(False)
        self.zero_line = plot.addLine(y=0)
        for axis, color in DRIFT_CURVE_COLORS.items():
            self.curves[axis] = plot.plot(
                [], [], name=axis,
                pen=pg.mkPen(color, width=2),
                symbol="o", symbolSize=5, symbolPen=None, symbolBrush=color,
            )
        self.plot = plot
        self.legend = QLabel(
            " &nbsp; ".join(
                f'<span style="color:{color}">\u25cf</span> {axis}'
                for axis, color in DRIFT_CURVE_COLORS.items()
            )
        )
        self.legend.setObjectName("sequenceDriftLegend")
        self.legend.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        layout.addWidget(self.legend)
        layout.addWidget(plot)
        self.set_theme_colors(theme_colors)

    def set_theme_colors(self, colors):
        if self.plot is None:
            return
        self.plot.setBackground(colors["card"])
        for axis in ("bottom", "left"):
            self.plot.getAxis(axis).setPen(colors["text"])
            self.plot.getAxis(axis).setTextPen(colors["text"])
        self.zero_line.setPen(pg.mkPen(colors["muted"], width=1, style=Qt.DashLine))

    def clear(self):
        self._drifts = []
        self._draw()

    def add(self, index, drift):
        """Add the drift (x, y) in um measured at step `index`."""
        self._drifts.append((index, float(drift[0]), float(drift[1])))
        self._draw()

    def drifts(self):
        """The drifts measured at each step as (index, x, y) tuples."""
        return list(self._drifts)

    def overall(self):
        """Overall drift (x, y) in um at each step, as plotted: the sum of the
        drifts measured up to that step (an array of shape (steps, 2))."""
        steps = np.array([(x, y) for _, x, y in self._drifts], dtype=float).reshape(-1, 2)
        return np.cumsum(steps, axis=0)

    def _draw(self):
        if self.plot is None:
            return
        indices = [index for index, _, _ in self._drifts]
        overall = self.overall()
        self.curves["x"].setData(indices, overall[:, 0])
        self.curves["y"].setData(indices, overall[:, 1])
        # Fit x to all steps so far after every new drift, also after the
        # plot was zoomed or panned (which switches automatic ranging off).
        self.plot.getViewBox().enableAutoRange(axis=pg.ViewBox.XAxis, enable=True)


class LiveScanWindow(QDialog):
    """Follows a running Fourier scan, next to the main window: the
    interferogram of the newest averaging run (never averaged), growing while
    it is measured, above the spectrum averaged so far, both of the channel
    chosen beside them, with the settings and progress.

    begin() opens it for a measurement (one spectrum, or a rapid scan of
    many) and start_scan() announces each spectrum of it. The plots keep the
    last data until newer arrive; their titles tell what they show. Closed by
    the user, it stays closed until the next begin(). It only shows data and
    keeps none but the newest, for changing the channel.
    """

    def __init__(self, colors, accent, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Live scan")
        self.setWindowFlags(
            Qt.Window | Qt.WindowTitleHint | Qt.WindowSystemMenuHint
            | Qt.WindowMinMaxButtonsHint | Qt.WindowCloseButtonHint
        )
        # Do not take the keyboard from the main window.
        self.setAttribute(Qt.WA_ShowWithoutActivating)
        self._started = 0.0
        self._runs = 0
        self._name = ""
        # Newest data to plot: (channels, description), or None.
        self._interferogram = self._spectrum = None

        plots = QVBoxLayout()
        self.interferogram_title, self.interferogram_plot = self._add_plot(
            plots, "Mirror position", "\u00b5m"
        )
        self.spectrum_title, self.spectrum_plot = self._add_plot(plots, "Wavenumber", "cm\u207b\u00b9")
        self.interferogram_curve = self.spectrum_curve = None
        if pg is not None:
            self.interferogram_curve = self.interferogram_plot.plot([], [])
            self.spectrum_curve = self.spectrum_plot.plot([], [])

        display_box = CollapsibleGroupBox("Display")
        display = QFormLayout(display_box)
        self.channel_selector = QComboBox()
        self.channel_selector.addItems(OPTICAL_CHANNELS)
        self.channel_selector.setCurrentText(DEFAULT_SPECTRUM_CHANNEL)
        self.channel_selector.setToolTip("Channel of the interferogram and the spectrum")
        self.channel_selector.currentTextChanged.connect(self._show_channel)
        display.addRow("Channel", self.channel_selector)

        self.parameter_box = CollapsibleGroupBox("Measurement")
        self.parameter_form = QFormLayout(self.parameter_box)
        self.parameter_labels = {}

        progress_box = CollapsibleGroupBox("Progress")
        progress = QFormLayout(progress_box)
        self.state_label, self.scan_label, self.run_label = QLabel(), QLabel(), QLabel()
        self.elapsed_label, self.remaining_label = QLabel(), QLabel()
        self.scan_bar, self.total_bar = QProgressBar(), QProgressBar()
        self.state_label.setWordWrap(True)
        progress.addRow("State", self.state_label)
        progress.addRow("Spectrum", self.scan_label)
        progress.addRow("Runs", self.run_label)
        progress.addRow("This spectrum", self.scan_bar)
        self.total_name = QLabel("All spectra")
        progress.addRow(self.total_name, self.total_bar)
        progress.addRow("Elapsed", self.elapsed_label)
        progress.addRow("Remaining", self.remaining_label)

        side = QVBoxLayout()
        side.addWidget(display_box)
        side.addWidget(self.parameter_box)
        side.addWidget(progress_box)
        side.addStretch(1)
        side_widget = QWidget()
        side_widget.setLayout(side)
        side_widget.setFixedWidth(340)
        layout = QHBoxLayout(self)
        layout.addLayout(plots, 1)
        layout.addWidget(side_widget)
        self.resize(1000, 680)
        self.set_theme(colors, accent)
        self._show_channel()

    @staticmethod
    def _add_plot(layout, x_label, x_units):
        """(title label, plot) added to `layout`; without pyqtgraph the plot
        is None and a note is shown."""
        title = QLabel()
        layout.addWidget(title)
        if pg is None:
            layout.addWidget(QLabel("Install pyqtgraph to show the plot"), 1)
            return title, None
        plot = RoundedPlotWidget()
        plot.getPlotItem().layout.setContentsMargins(8, 10, 14, 6)
        plot.setLabel("bottom", x_label, units=x_units)
        for axis in ("bottom", "left"):
            plot.getAxis(axis).enableAutoSIPrefix(False)
        layout.addWidget(plot, 1)
        return title, plot

    def set_theme(self, colors, accent):
        style_combo_popup(self.channel_selector, colors, accent)
        for plot, curve in (
            (self.interferogram_plot, self.interferogram_curve), (self.spectrum_plot, self.spectrum_curve),
        ):
            if plot is None:
                continue
            plot.setBackground(colors["card"])
            for axis in ("bottom", "left"):
                plot.getAxis(axis).setPen(colors["text"])
                plot.getAxis(axis).setTextPen(colors["text"])
            curve.setPen(pg.mkPen(accent, width=1.5))

    def begin(self, parameters, mirror_range, scans=1):
        """Open for a new measurement of `scans` spectra with the settings
        `parameters`, a dict name -> text, and interferograms over the
        (low, high) um `mirror_range`."""
        while self.parameter_form.rowCount():
            self.parameter_form.removeRow(0)
        self.parameter_labels = {}
        for name, text in parameters.items():
            label = QLabel(text)
            label.setWordWrap(True)
            self.parameter_form.addRow(name, label)
            self.parameter_labels[name] = label
        self._started = monotonic()
        self._interferogram = self._spectrum = None
        self._show_channel()
        if self.interferogram_plot is not None and mirror_range[0] < mirror_range[1]:
            # The whole range from the start: the curve grows into it.
            self.interferogram_plot.setXRange(*mirror_range, padding=0.02)
        for bar in (self.scan_bar, self.total_bar):
            bar.setValue(0)
        for widget in (self.total_name, self.total_bar):
            widget.setVisible(scans > 1)
        self.scan_label.setText("")
        self.run_label.setText("")
        self.elapsed_label.setText(format_duration(0))
        self.remaining_label.setText("")
        self.set_state("Starting\u2026")
        if self.isMinimized():
            self.showNormal()
        else:
            self.show()
        self.raise_()

    def set_state(self, text):
        self.state_label.setText(text)

    def start_scan(self, name, runs, number=1, scans=1, position=None):
        """The next spectrum, `number` of `scans`, is now measured."""
        self._name = name
        self._runs = runs
        self.set_state("Measuring")
        self.scan_label.setText(f"{name} ({number} of {scans})" if scans > 1 else name)
        self.run_label.setText(f"0 of {runs} done")
        self.scan_bar.setValue(0)
        if position is not None and "Position" in self.parameter_labels:
            self.parameter_labels["Position"].setText(position)

    def channel(self):
        """The channel shown in both plots."""
        return self.channel_selector.currentText()

    @Slot()
    def _show_channel(self):
        """Show the newest data of the chosen channel, fitted to the plots."""
        label, units = StepScanGui._spectrum_axis_label(self.channel())
        for plot in (self.interferogram_plot, self.spectrum_plot):
            if plot is not None:
                plot.setLabel("left", label, units=units)
                plot.getViewBox().enableAutoRange(axis=pg.ViewBox.YAxis)
        if self.spectrum_plot is not None:
            self.spectrum_plot.getViewBox().enableAutoRange(axis=pg.ViewBox.XAxis)
        self._draw_interferogram()
        self._draw_spectrum()

    def _draw_interferogram(self):
        self._draw(self.interferogram_curve, self.interferogram_title, "interferogram", "M", self._interferogram)

    def _draw_spectrum(self):
        self._draw(self.spectrum_curve, self.spectrum_title, "spectrum", "Wavenumber", self._spectrum)

    def _draw(self, curve, title, kind, axis, newest):
        """Plot the chosen channel of `newest`, (channels, description)."""
        channel, x, y = self.channel(), [], []
        text = f"{channel} {kind}"
        if newest is not None:
            data, description = newest
            text += f" \u00b7 {description}"
            if channel in data and axis in data:
                x, y = (np.ravel(np.asarray(data[name], dtype=float)) for name in (axis, channel))
            else:
                text += " (channel not measured)"
        title.setText(text)
        if curve is not None:
            size = min(len(x), len(y))
            curve.setData(x[:size], y[:size])

    @Slot(object, int, int, bool)
    def show_interferogram(self, data, run, total, finished=True):
        """Plot the interferogram of averaging run `run` in place of the last:
        all of it, or the points measured so far."""
        text = f"{self._name}, run {run} of {total}"
        if not finished:
            text += f" \u00b7 measuring, {np.size(data['M'])} points"
        self._interferogram = (data, text)
        self._draw_interferogram()
        self.run_label.setText(f"{run if finished else run - 1} of {total} done")

    def show_spectrum(self, spectra, done, total):
        """Plot the spectrum averaged over the `done` finished runs."""
        runs = "run 1" if done == 1 else f"average of runs 1\u2013{done}"
        self._spectrum = (spectra, f"{self._name}, {runs} of {total}")
        self._draw_spectrum()

    def scan_measured(self, spectra):
        """The running spectrum is complete; `spectra` is empty if missing."""
        self.scan_bar.setValue(100)
        self.run_label.setText(f"{self._runs} of {self._runs} done")
        if spectra:
            self.show_spectrum(spectra, self._runs, self._runs)

    @Slot(float, object)
    def set_scan_progress(self, fraction, _remaining=None):
        self.scan_bar.setValue(round(min(max(fraction, 0.0), 1.0) * 100))

    @Slot(float, object)
    def set_total_progress(self, fraction, remaining=None):
        """Progress of the whole measurement."""
        self.total_bar.setValue(round(min(max(fraction, 0.0), 1.0) * 100))
        self.elapsed_label.setText(format_duration(monotonic() - self._started))
        if remaining is not None and math.isfinite(remaining):
            self.remaining_label.setText(format_duration(remaining))

    def finish(self, text):
        """The measurement ended: "Complete", "Stopped", ..."""
        self.set_state(text)
        self.elapsed_label.setText(format_duration(monotonic() - self._started))
        self.remaining_label.setText("")


class ReferenceSpectrumItem(ListRowItem):
    """One row of the reference spectrum list: index, editable name, file name."""

    NAME_PLACEHOLDER = "Reference name"
    NAME_TOOLTIP = "Name of this reference spectrum"
    DELETE_TOOLTIP = "Remove this reference spectrum"
    DELETE_NAME = "Remove reference spectrum"

    def __init__(self, number, name, source, parent=None):
        super().__init__(parent)
        self.set_row(number, name, source)
        # Long file names are clipped to the row; the tooltip shows them whole.
        self.coordinates_label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.coordinates_label.setToolTip(source)


class ParameterPanel(QWidget):
    parameters_changed = Signal(object)
    active_tab_changed = Signal(str)
    rapid_points_delete_requested = Signal(list)
    rapid_points_selection_changed = Signal(list)
    rapid_point_renamed = Signal(int, str)
    linescan_renamed = Signal(object, str)
    rapid_points_reordered = Signal(list)
    # Selected points whose spectra should be added to the reference list.
    rapid_points_add_reference_requested = Signal(list)
    # Selected reference spectrum or Apply state changed.
    reference_spectrum_changed = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setLocale(QLocale.c())
        self._updating = False
        self._lock_syncing = False
        self._lock_buttons = []
        self._theme_colors = THEMES["Dark"]
        self.overview_map_parameters = WhiteLightScanParameters(
            scan_area_x=5.0, scan_area_y=5.0, pixel_area_x=100, pixel_area_y=100,
            integration_time=3.3,
        )
        self._reference_settings = WhiteLightScanParameters(integration_time=3.3)
        self._reference_area_parameters = None
        self.step_scan_parameters = StepScanParameters()
        self._build_ui()
        self._load_parameters()
        self._connect_signals()
        self.parameters = self.current_parameters()
        self._update_sequence_info()

    def set_theme_colors(self, colors):
        self._theme_colors = colors
        for button in self._lock_buttons:
            button.setIcon(self._lock_icon(button.isChecked()))
        self.show_scan_area_button.setIcon(self._scan_area_icon())
        self._apply_drift_plot_theme()
        if hasattr(self, "rapid_points_grip"):
            self.rapid_points_grip.set_color(colors["muted"])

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
        layout.addWidget(self._build_sequence_info_group())
        layout.addWidget(self._build_sequence_drift_group())
        layout.addStretch(1)
        return tab

    def _build_sequence_drift_group(self):
        """Overall drift of the running step-scan sequence in x and y: the sum
        of the drifts measured up to each image."""
        group = CollapsibleGroupBox("Sequence drift")
        group.setObjectName("sequenceDrift")
        layout = QVBoxLayout(group)
        self.sequence_drift = DriftPlot("Image", self._theme_colors)
        self.drift_curves = self.sequence_drift.curves
        self.sequence_drift_plot = self.sequence_drift.plot
        layout.addWidget(self.sequence_drift)
        return group

    def _apply_drift_plot_theme(self):
        for name in ("sequence_drift", "rapid_drift"):
            plot = getattr(self, name, None)
            if plot is not None:
                plot.set_theme_colors(self._theme_colors)

    def clear_sequence_drift(self):
        self.sequence_drift.clear()

    def add_sequence_drift(self, image_index, drift):
        """Add the drift (x, y) in um measured before image `image_index`."""
        self.sequence_drift.add(image_index, drift)

    def sequence_drifts(self):
        """The drifts measured at each step as (image index, x, y) tuples."""
        return self.sequence_drift.drifts()

    def overall_sequence_drift(self):
        """Overall drift (x, y) in um at each step, as plotted: the sum of the
        drifts measured up to that step (an array of shape (steps, 2))."""
        return self.sequence_drift.overall()

    def clear_rapid_drift(self):
        self.rapid_drift.clear()

    def add_rapid_drift(self, reference, drift):
        """Add the drift (x, y) in um measured by drift reference `reference`
        (numbered from 0; the first one has no drift)."""
        self.rapid_drift.add(reference, drift)

    def rapid_drifts(self):
        """The drifts measured by each drift reference as (reference, x, y)."""
        return self.rapid_drift.drifts()

    def overall_rapid_drift(self):
        """Overall drift (x, y) in um after each drift reference, as plotted:
        the drift correction of the rapid scan at that reference."""
        return self.rapid_drift.overall()

    def _build_rapid_scan_tab(self):
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setContentsMargins(0, 10, 0, 0)
        layout.setSpacing(10)
        layout.addWidget(self._build_rapid_scan_group())
        layout.addWidget(self._build_rapid_drift_group())
        layout.addWidget(self._build_rapid_points_group())
        layout.addWidget(self._build_reference_spectra_group())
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
        group = CollapsibleGroupBox("Scan parameters")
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
        scan_area_fields = self._pair_widget(
            self.scan_area_x, self.scan_area_y, "um", lockable=False
        )
        self.show_scan_area_button = QToolButton()
        self.show_scan_area_button.setCheckable(True)
        self.show_scan_area_button.setIcon(self._scan_area_icon())
        self.show_scan_area_button.setIconSize(QPixmap(22, 22).size())
        self.show_scan_area_button.setToolTip("Show the scan area in the image")
        self.show_scan_area_button.setAccessibleName("Show the scan area in the image")
        self.show_scan_area_button.setFixedSize(28, 28)
        # Before the unit, above the lock button of the pixel area.
        row = scan_area_fields.layout()
        row.insertWidget(row.count() - 2, self.show_scan_area_button)
        form.addRow("Scan area", scan_area_fields)

        self.pixel_area_x = self._int_spin(0, MAX_PIXELS)
        self.pixel_area_y = self._int_spin(0, MAX_PIXELS)
        self.pixel_size_label = self._pixel_size_label(
            self.scan_area_x, self.scan_area_y, self.pixel_area_x, self.pixel_area_y
        )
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
        self.scan_time_label = self._scan_time_label(
            self.pixel_area_x, self.pixel_area_y, self.integration_time_combo
        )
        # form.addRow("Integration time", self._unit_widget(self.integration_time, "ms"))
        form.addRow("Integration time", self._unit_widget(self.integration_time_combo, "ms"))
        form.addRow("Rotation", self._unit_widget(self.rotation, "deg"))

        self.mirror_position = self._mirror_spin(decimals=2)
        form.addRow("Mirror position", self._unit_widget(self.mirror_position, "um"))
        # In the field column, aligned with the fields' left edge.
        self.scan_speed_label = self._scan_speed_label(
            self.scan_area_x, self.pixel_area_x, self.integration_time_combo
        )
        form.addRow("", self._info_block(
            self.pixel_size_label, self.scan_speed_label, self.scan_time_label
        ))

        self.scan_start_button = QPushButton("Start")
        form.addRow(self.scan_start_button)

        return group

    def _build_sequence_group(self):
        group = CollapsibleGroupBox("Step-scan sequence")
        form = QFormLayout(group)
        form.setVerticalSpacing(4)
        # Labels centred on their fields, which are taller than the text.
        form.setLabelAlignment(Qt.AlignLeft | Qt.AlignVCenter)

        self.ifg_start_pos = self._mirror_spin()
        self.ifg_end_pos = self._mirror_spin()
        self.num_scans = self._int_spin(1, 100000)
        self.restart_ifg_start_pos = self._mirror_spin()
        self.restart_ifg_end_pos = self._mirror_spin()

        self.sequence_name = QLineEdit()
        self.sequence_name.setObjectName("sequenceName")
        self.sequence_name.setPlaceholderText("Sequence name")
        self.sequence_name.setToolTip("Name of the step-scan sequence")
        self.sequence_name.setClearButtonEnabled(True)

        form.addRow("Name", self.sequence_name)
        form.addRow("IFG start position", self._unit_widget(self.ifg_start_pos, "um"))
        form.addRow("IFG end position", self._unit_widget(self.ifg_end_pos, "um"))
        form.addRow("Number of steps", self._unit_widget(self.num_scans, "steps"))
        form.addRow("Restart IFG from", self._unit_widget(self.restart_ifg_start_pos, "um"))
        form.addRow("Restart IFG end", self._unit_widget(self.restart_ifg_end_pos, "um"))
        return group

    def _build_sequence_info_group(self):
        """What the step-scan fields give: positions, spectral resolution and
        bandwidth, and the estimated measurement time."""
        group = CollapsibleGroupBox("Sequence info")
        group.setObjectName("sequenceInfo")
        form = QFormLayout(group)
        form.setVerticalSpacing(6)
        form.setLabelAlignment(Qt.AlignLeft | Qt.AlignVCenter)

        def value(tooltip):
            label = QLabel()
            label.setObjectName("sequenceInfoValue")
            label.setTextInteractionFlags(Qt.TextSelectableByMouse)
            label.setToolTip(tooltip)
            return label

        self.info_positions = value(
            "Mirror positions on the interferogram grid, plus one drift reference image first"
        )
        self.info_step = value("Mirror step between the positions")
        self.info_resolution = value("1 / (2 \u00d7 |IFG start position \u2212 IFG end position|)")
        self.info_bandwidth = value("1 / (2 \u00d7 step) / 2")
        self.info_image = value("Image settings of the sequence: those of the drift reference area")
        self.info_duration = value(
            "2 \u00d7 pixels \u00d7 integration time of every image (back and forth scan), "
            "plus the purge delay. "
            "Scanner overhead is not included."
        )
        self.info_message = QLabel()
        self.info_message.setObjectName("sequenceInfoMessage")
        self.info_message.setWordWrap(True)

        form.addRow("Positions", self.info_positions)
        form.addRow("Step", self.info_step)
        form.addRow("Resolution", self.info_resolution)
        form.addRow("Bandwidth", self.info_bandwidth)
        form.addRow("Image", self.info_image)
        form.addRow("Estimated time", self.info_duration)
        form.addRow(self.info_message)
        self._update_sequence_info()
        return group

    def step_scan_positions(self):
        """Mirror positions and step of the step-scan sequence from the
        fields (ValueError if they do not form a sequence)."""
        return step_scan_positions(
            self.ifg_start_pos.value(),
            self.ifg_end_pos.value(),
            self.num_scans.value(),
            self.restart_ifg_start_pos.value(),
            self.restart_ifg_end_pos.value(),
        )

    @property
    def reference_area_parameters(self):
        return self._reference_area_parameters

    @reference_area_parameters.setter
    def reference_area_parameters(self, parameters):
        self._reference_area_parameters = parameters
        self._update_sequence_info()

    def sequence_info(self):
        """The step-scan sequence the fields give, as a dict: positions, step
        (um), resolution and bandwidth (cm^-1), images, image parameters and
        estimated seconds. ValueError if the fields give no sequence. The
        image parameters and seconds are None without a drift reference area."""
        positions, step = self.step_scan_positions()
        images = len(positions) + 1
        try:
            parameters = self.step_scan_image_parameters()
        except NoReferenceAreaError:
            parameters = None
        return {
            "positions": positions,
            "step": step,
            "resolution": spectral_resolution(self.ifg_start_pos.value(), self.ifg_end_pos.value()),
            "bandwidth": spectral_bandwidth(step),
            "images": images,
            "parameters": parameters,
            "seconds": None if parameters is None else estimated_duration(
                images, parameters.pixel_area_x, parameters.pixel_area_y,
                parameters.integration_time, parameters.purge_delay,
            ),
        }

    def _update_sequence_info(self, *_):
        if not hasattr(self, "info_duration") or not hasattr(self, "step_scan_parameters"):
            return
        values = (
            self.info_positions, self.info_step, self.info_resolution,
            self.info_bandwidth, self.info_image, self.info_duration,
        )
        try:
            info = self.sequence_info()
        except ValueError as error:
            for label in values:
                label.setText("\u2014")
            self.info_message.setText(str(error))
            self.info_message.show()
            return
        positions = info["positions"]
        parameters = info["parameters"]
        self.info_positions.setText(
            f"{len(positions)} + 1 reference \u00b7 {positions[0]:.3f} \u2192 {positions[-1]:.3f} um"
        )
        self.info_step.setText(f"{abs(info['step']):.4f} um")
        self.info_resolution.setText(f"{info['resolution']:.2f} cm\u207b\u00b9")
        self.info_bandwidth.setText(f"{info['bandwidth']:.0f} cm\u207b\u00b9")
        if parameters is None:
            self.info_image.setText("No drift reference area")
            self.info_duration.setText("\u2014")
            self.info_message.setText("Select a drift reference area in the Overview Map tab.")
            self.info_message.show()
            return
        self.info_message.hide()
        self.info_image.setText(
            f"{parameters.pixel_area_x} \u00d7 {parameters.pixel_area_y} px \u00b7 "
            f"{parameters.integration_time:g} ms \u00b7 {parameters.rotation:g}\u00b0"
        )
        self.info_duration.setText(format_hms(info["seconds"]))

    def _build_rapid_scan_group(self):
        group = CollapsibleGroupBox("Rapid scan parameters")
        form = QFormLayout(group)
        form.setVerticalSpacing(4)

        # The interferogram runs from center - distance / 2 to center +
        # distance / 2, within the mirror travel: the distance is shortened
        # to fit the center, and the center is never moved
        # (_limit_rapid_distance).
        self.rapid_interferometer_center = self._mirror_spin(decimals=2)
        self.rapid_interferometer_center.setFixedWidth(int(INPUT_WIDTH * 0.8))
        self.rapid_interferometer_center.setSingleStep(0.01)
        self.rapid_interferometer_center.setValue(400.00)

        self.rapid_interferometer_distance = self._float_spin(
            0.0, MIRROR_POSITION_MAX - MIRROR_POSITION_MIN, decimals=2
        )
        self.rapid_interferometer_distance.setFixedWidth(int(INPUT_WIDTH * 0.8))
        self.rapid_interferometer_distance.setSingleStep(0.01)
        self.rapid_interferometer_distance.setValue(800.00)
        self.rapid_interferometer_center.valueChanged.connect(self._rapid_center_edited)
        self.rapid_interferometer_distance.valueChanged.connect(self._rapid_distance_edited)
        self.rapid_interferometer_range = QLabel()
        self.rapid_interferometer_range.setObjectName("rapidInterferometerRange")
        self.rapid_interferometer_range.setToolTip(
            "Mirror positions of the interferogram: center \u2213 distance / 2, "
            f"within {MIRROR_POSITION_MIN:g}\u2013{MIRROR_POSITION_MAX:g} um"
        )
        self._update_rapid_range()

        self.rapid_spectral_resolution = self._float_spin(0.001, 100000.0, decimals=3)
        self.rapid_spectral_resolution.setFixedWidth(int(INPUT_WIDTH * 0.8))
        self.rapid_spectral_resolution.setSingleStep(0.001)
        self.rapid_spectral_resolution.setValue(6.246)

        self.rapid_pixels_spectral_bandwidth = self._int_spin(1, 1000000)
        self.rapid_pixels_spectral_bandwidth.setFixedWidth(int(INPUT_WIDTH * 0.8))
        self.rapid_pixels_spectral_bandwidth.setValue(1024)

        self.rapid_averaging = self._int_spin(1, 1000000)
        self.rapid_averaging.setFixedWidth(int(INPUT_WIDTH * 0.8))
        self.rapid_averaging.setValue(16)

        self.rapid_integration_time = self._integration_time_combo()
        self.rapid_integration_time.removeItem(0)  # 0 ms measures nothing
        self.rapid_integration_time.setCurrentText("20.1")

        form.addRow(
            "Interferometer Center",
            self._unit_widget(self.rapid_interferometer_center, "um"),
        )
        form.addRow(
            "Interferometer Distance",
            self._unit_widget(self.rapid_interferometer_distance, "um"),
        )
        form.addRow("Mirror range", self.rapid_interferometer_range)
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

        self.rapid_point_time_label = self._info_label(
            "Estimated time of one spectrum: spectral pixels \u00d7 averaging \u00d7 "
            "integration time per pixel.\nScanner and interferometer overhead is not included."
        )
        self.rapid_total_time_label = self._info_label(
            "Estimated time of all measurement points: their number \u00d7 the time per point"
        )
        form.addRow("", self._info_block(self.rapid_point_time_label, self.rapid_total_time_label))
        for control in (self.rapid_pixels_spectral_bandwidth, self.rapid_averaging):
            control.valueChanged.connect(self._update_rapid_time)
        self.rapid_integration_time.currentTextChanged.connect(self._update_rapid_time)
        self._update_rapid_time()

        return group

    def _update_rapid_time(self, *_):
        """Estimated time of one rapid-scan spectrum and of all points."""
        per_point = rapid_point_seconds(
            self.rapid_pixels_spectral_bandwidth.value(), self.rapid_averaging.value(),
            _combo_milliseconds(self.rapid_integration_time),
        )
        self.rapid_point_time_label.setText(f"Time per point \u2248 {format_hms(per_point)}")
        count = len(getattr(self, "_rapid_points", ()))
        if count:
            points = f"{count} point{'' if count == 1 else 's'}"
            self.rapid_total_time_label.setText(
                f"Measurement time ({points}) \u2248 {format_hms(count * per_point)}"
            )
        else:
            self.rapid_total_time_label.setText("Measurement time \u2014 no points")

    def _rapid_center_edited(self, _center):
        """A new center keeps its value: the distance shrinks, if needed, so
        that the range stays within the mirror travel."""
        self._limit_rapid_distance()

    def _rapid_distance_edited(self, _distance):
        """The center never moves for a new distance: a distance too long
        for the center becomes the longest that fits."""
        self._limit_rapid_distance()

    def _limit_rapid_distance(self):
        """Shorten the distance to the longest whose range, center -/+
        distance / 2, stays within the mirror travel."""
        center = self.rapid_interferometer_center.value()
        longest = 2.0 * min(center - MIRROR_POSITION_MIN, MIRROR_POSITION_MAX - center)
        if self.rapid_interferometer_distance.value() > longest:
            # Emits valueChanged again, with a distance that fits.
            self.rapid_interferometer_distance.setValue(longest)
        self._update_rapid_range()

    def rapid_interferometer_range_values(self):
        """(low, high) mirror positions (um) of the rapid-scan interferogram."""
        return interferometer_range(
            self.rapid_interferometer_center.value(), self.rapid_interferometer_distance.value()
        )

    def _update_rapid_range(self):
        if not hasattr(self, "rapid_interferometer_range"):
            return
        low, high = self.rapid_interferometer_range_values()
        self.rapid_interferometer_range.setText(f"{low:.2f} \u2013 {high:.2f} um")

    def _build_rapid_drift_group(self):
        group = CollapsibleGroupBox("Drift correction parameters")
        form = QFormLayout(group)
        form.setVerticalSpacing(4)

        self.number_of_repeats = self._int_spin(1, 1000000)
        self.number_of_repeats.setFixedWidth(int(INPUT_WIDTH * 0.8))
        self.number_of_repeats.setValue(1)

        form.addRow(
            "Repeats per point",
            self._unit_widget(self.number_of_repeats, "repeats"),
        )

        self.reference_after_points = self._int_spin(1, 1000000)
        self.reference_after_points.setFixedWidth(int(INPUT_WIDTH * 0.8))
        self.reference_after_points.setValue(1)
        self.reference_after_points.setToolTip(
            "Measure the drift reference after this many measurement points"
        )
        form.addRow(
            "Reference after",
            self._unit_widget(self.reference_after_points, "points"),
        )
        # Overall drift after each new drift reference of the rapid scan.
        self.rapid_drift = DriftPlot("Drift reference", self._theme_colors)
        self.rapid_drift.setObjectName("rapidDrift")
        self.rapid_drift.setToolTip(
            "Overall drift since the first drift reference of the rapid scan:\n"
            "the drift correction applied to the points after each reference"
        )
        self.rapid_drift_plot = self.rapid_drift.plot
        self.rapid_drift_curves = self.rapid_drift.curves
        form.addRow(self.rapid_drift)
        return group

    def _build_rapid_points_group(self):
        group = CollapsibleGroupBox("Measurement points")
        layout = QVBoxLayout(group)
        self._rapid_points = []
        self._rapid_point_groups = []
        self._rapid_point_texts = []
        self._rapid_point_items = []
        self._linescan_items = {}
        self._linescan_expanded = {}
        # A tree: single points are top-level rows; the points cast by a line
        # sit under its collapsible Linescan row. Point rows are numbered in
        # point order (positions in ImagePreview.overlay_points()).
        self._rebuild_rapid_points = False
        self.rapid_points_list = RapidPointTree()
        self.rapid_points_list.setObjectName("rapidPointsList")
        self.rapid_points_list.rows_moved.connect(self._rapid_point_rows_moved)
        self.rapid_points_list.setHeaderHidden(True)
        self.rapid_points_list.setColumnCount(1)
        self.rapid_points_list.setRootIsDecorated(False)
        self.rapid_points_list.setIndentation(16)
        self.rapid_points_list.setExpandsOnDoubleClick(False)
        self.rapid_points_list.setFixedHeight(RAPID_POINTS_DEFAULT_HEIGHT)
        self.rapid_points_list.setVerticalScrollMode(QAbstractItemView.ScrollPerPixel)
        self.rapid_points_list.setToolTip(
            "Points cast by the image overlays; the points of a line are grouped as a linescan,\n"
            "those of a rectangle or ellipse as an areascan.\n"
            "Drag points and scans to change the measurement order.\n"
            "Select points or scans (Shift/Ctrl/Cmd-click for several) and press Delete to remove them."
        )
        self.rapid_points_list.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.rapid_points_list.itemSelectionChanged.connect(self._rapid_points_selection_changed)
        self.rapid_points_list.itemExpanded.connect(lambda item: self._linescan_expansion_changed(item, True))
        self.rapid_points_list.itemCollapsed.connect(lambda item: self._linescan_expansion_changed(item, False))
        for key in (QKeySequence.Delete, QKeySequence(Qt.Key_Backspace)):
            shortcut = QShortcut(key, self.rapid_points_list)
            shortcut.setContext(Qt.WidgetShortcut)
            shortcut.activated.connect(self.delete_selected_rapid_points)
        layout.addWidget(self.rapid_points_list)
        # The list is as tall as the user drags it: more rows without scrolling.
        self.rapid_points_grip = VerticalResizeGrip(
            self.rapid_points_list, RAPID_POINTS_MIN_HEIGHT, RAPID_POINTS_MAX_HEIGHT
        )
        layout.addWidget(self.rapid_points_grip)

        controls = QHBoxLayout()
        self.rapid_points_count = QLabel("0 points")
        self.rapid_points_delete_button = QPushButton("Delete selected")
        self.rapid_points_delete_button.setToolTip("Remove the selected points from the measurement")
        self.rapid_points_delete_button.setEnabled(False)
        self.rapid_points_delete_button.clicked.connect(self.delete_selected_rapid_points)
        self.rapid_points_add_reference_button = QPushButton("Add to references")
        self.rapid_points_add_reference_button.setToolTip(
            "Add the spectra of the selected points to the reference spectra list"
        )
        self.rapid_points_add_reference_button.setEnabled(False)
        self.rapid_points_add_reference_button.clicked.connect(
            lambda: self.rapid_points_add_reference_requested.emit(self.selected_rapid_point_indices())
        )
        controls.addWidget(self.rapid_points_count)
        controls.addStretch(1)
        controls.addWidget(self.rapid_points_add_reference_button)
        controls.addWidget(self.rapid_points_delete_button)
        layout.addLayout(controls)
        return group

    def set_rapid_points(self, points):
        """Show the cast points; each entry is (x, y), (x, y, name) or
        (x, y, name, linescan, typed text) with linescan as in
        ImagePreview.point_groups and the typed text as in point_name_texts."""
        records = [
            (float(point[0]), float(point[1]), point[2] if len(point) > 2 else "")
            for point in points
        ]
        groups = [point[3] if len(point) > 3 else None for point in points]
        self._rapid_point_texts = [point[4] if len(point) > 4 else None for point in points]
        keys = [group and group["key"] for group in groups]
        same_rows = (
            keys == [group and group["key"] for group in self._rapid_point_groups]
            and not self._rebuild_rapid_points
        )
        self._rebuild_rapid_points = False
        self._rapid_points = records
        self._rapid_point_groups = groups
        if same_rows:
            # Same rows (moved overlay, renamed point): update in place so the
            # selection, the open linescans and a name being typed are kept.
            for row, (x, y, name) in enumerate(records):
                self.rapid_point_widget(row).set_point(row + 1, x, y, *self._rapid_point_label(row))
            for group in groups:
                if group is not None:
                    self._linescan_widget(group["key"]).set_group(group)
        else:
            self._rebuild_rapid_point_rows()
        count = len(records)
        text = f"{count} point{'' if count == 1 else 's'}"
        for kind, word in ScanGroupItem.KIND_WORDS.items():
            groups = sum(1 for widget in self._scan_group_widgets() if widget.kind == kind)
            if groups:
                text += f" \u00b7 {groups} {word}{'' if groups == 1 else 's'}"
        self.rapid_points_count.setText(text)
        self._update_rapid_time()

    def _rapid_point_label(self, row):
        """(field text, prefix) of a point row: the typed text after P<number>,
        or a linescan point's whole name without a prefix."""
        text = self._rapid_point_texts[row] if row < len(self._rapid_point_texts) else None
        if text is None:
            return self._rapid_points[row][2], ""
        return text, f"P{row + 1}"

    def _rebuild_rapid_point_rows(self):
        tree = self.rapid_points_list
        tree.clear()
        self._rapid_point_items = []
        self._linescan_items = {}
        for row, ((x, y, name), group) in enumerate(zip(self._rapid_points, self._rapid_point_groups)):
            parent = None
            if group is not None:
                parent = self._linescan_items.get(group["key"])
                if parent is None:
                    parent = self._add_linescan_row(group)
            self._add_rapid_point_row(row, x, y, name, parent)
        # Forget the open state of linescans that are gone.
        self._linescan_expanded = {
            key: expanded for key, expanded in self._linescan_expanded.items()
            if key in self._linescan_items
        }

    def _add_linescan_row(self, group):
        tree = self.rapid_points_list
        item = QTreeWidgetItem()
        item.setData(0, Qt.UserRole, None)
        # Draggable, but nothing is dropped into it.
        item.setFlags((item.flags() | Qt.ItemIsDragEnabled) & ~Qt.ItemIsDropEnabled)
        widget = ScanGroupItem(group)
        widget.toggled.connect(lambda item=item: item.setExpanded(not item.isExpanded()))
        widget.name_edited.connect(
            lambda text, key=group["key"]: self.linescan_renamed.emit(key, text)
        )
        widget.delete_clicked.connect(
            lambda item=item: self.rapid_points_delete_requested.emit(self._linescan_point_indices(item))
        )
        tree.addTopLevelItem(item)
        tree.setItemWidget(item, 0, widget)
        item.setSizeHint(0, widget.sizeHint())
        self._linescan_items[group["key"]] = item
        expanded = self._linescan_expanded.get(group["key"], False)
        item.setExpanded(expanded)
        widget.set_expanded(expanded)
        return item

    def _add_rapid_point_row(self, row, x, y, name, parent=None):
        item = QTreeWidgetItem()
        item.setData(0, Qt.UserRole, row)
        # Single points can be dragged; a linescan's points stay in place.
        flags = item.flags() & ~Qt.ItemIsDropEnabled
        item.setFlags(flags | Qt.ItemIsDragEnabled if parent is None else flags & ~Qt.ItemIsDragEnabled)
        text, prefix = self._rapid_point_label(row)
        widget = RapidPointItem(row + 1, x, y, text, prefix=prefix)
        if parent is not None:
            word = ScanGroupItem.KIND_WORDS[self._rapid_point_groups[row]["kind"]]
            widget.set_name_editable(False, f"Named after its {word}; rename the {word} to change it")
        widget.name_edited.connect(lambda text, item=item: self._rapid_point_name_edited(item, text))
        widget.delete_clicked.connect(
            lambda item=item: self.rapid_points_delete_requested.emit([item.data(0, Qt.UserRole)])
        )
        if parent is None:
            self.rapid_points_list.addTopLevelItem(item)
        else:
            parent.addChild(item)
        self.rapid_points_list.setItemWidget(item, 0, widget)
        item.setSizeHint(0, widget.sizeHint())
        self._rapid_point_items.append(item)

    def _rapid_point_rows_moved(self, order):
        """The top-level rows were dragged into `order`: the points are put in
        that order and the list, rebuilt from them, is numbered anew."""
        self._rebuild_rapid_points = True
        self.rapid_points_reordered.emit(order)

    def move_rapid_point_rows(self, rows, target):
        """Move top-level rows (single points, linescans) before row `target`."""
        self.rapid_points_list.move_rows(rows, target)

    def _linescan_widget(self, key):
        item = self._linescan_items[key]
        return self.rapid_points_list.itemWidget(item, 0)

    def _linescan_point_indices(self, item):
        return [item.child(i).data(0, Qt.UserRole) for i in range(item.childCount())]

    def _linescan_expansion_changed(self, item, expanded):
        for key, known in self._linescan_items.items():
            if known is item:
                self._linescan_expanded[key] = expanded
                self.rapid_points_list.itemWidget(item, 0).set_expanded(expanded)
                return

    def _scan_group_widgets(self):
        return [self.rapid_points_list.itemWidget(item, 0) for item in self._linescan_items.values()]

    def _scan_group_items(self, kind):
        return [
            item for item in self._linescan_items.values()
            if self.rapid_points_list.itemWidget(item, 0).kind == kind
        ]

    def linescan_widgets(self):
        """Header widgets of the listed linescans, in list order."""
        return [self.rapid_points_list.itemWidget(item, 0) for item in self._scan_group_items("line")]

    def areascan_widgets(self):
        """Header widgets of the listed areascans, in list order."""
        return [self.rapid_points_list.itemWidget(item, 0) for item in self._scan_group_items("area")]

    def linescan_item(self, number):
        """Tree row of Linescan `number` (1, 2, ... in list order)."""
        return self._scan_group_items("line")[number - 1]

    def areascan_item(self, number):
        """Tree row of Areascan `number` (1, 2, ... in list order)."""
        return self._scan_group_items("area")[number - 1]

    def set_linescan_expanded(self, number, expanded):
        self.linescan_item(number).setExpanded(expanded)

    def _rapid_point_name_edited(self, item, text):
        row = item.data(0, Qt.UserRole)
        if row is not None and 0 <= row < len(self._rapid_points):
            x, y, _ = self._rapid_points[row]
            self._rapid_points[row] = (x, y, point_display_name(f"P{row + 1}", text))
            if row < len(self._rapid_point_texts):
                self._rapid_point_texts[row] = text
            self.rapid_point_renamed.emit(row, text)

    def set_point_statuses(self, statuses):
        """Show each point's measurement state (list in point order); a
        linescan shows the state of its points together."""
        for row, status in enumerate(statuses[: self.rapid_point_count()]):
            self.rapid_point_widget(row).set_status(status)
        for item in self._linescan_items.values():
            self.rapid_points_list.itemWidget(item, 0).set_statuses([
                self.rapid_point_widget(row).status for row in self._linescan_point_indices(item)
            ])

    def point_status(self, row):
        return self.rapid_point_widget(row).status

    def set_point_marker_colors(self, colors):
        """Colour the numbers of the given points ({point: colour}); others are reset."""
        for row in range(self.rapid_point_count()):
            self.rapid_point_widget(row).set_marker_color(colors.get(row))

    def rapid_point_count(self):
        return len(self._rapid_point_items)

    def rapid_point_item(self, row):
        """Tree row of point `row` (its position in the point list)."""
        return self._rapid_point_items[row]

    def rapid_point_widget(self, row):
        return self.rapid_points_list.itemWidget(self._rapid_point_items[row], 0)

    def selected_rapid_point_indices(self):
        """Selected points; a selected linescan stands for all its points."""
        indices = set()
        for item in self.rapid_points_list.selectedItems():
            row = item.data(0, Qt.UserRole)
            if row is None:
                indices.update(self._linescan_point_indices(item))
            else:
                indices.add(row)
        return sorted(indices)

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
                integration_time=_combo_milliseconds(self.rapid_integration_time),
                name=name,
            )
            for x, y, name in self._rapid_points
        ]

    def _build_reference_spectra_group(self):
        group = CollapsibleGroupBox("Reference spectra")
        layout = QVBoxLayout(group)
        self._reference_spectra = []
        self.reference_spectra_list = QListWidget()
        self.reference_spectra_list.setObjectName("referenceSpectraList")
        self.reference_spectra_list.setFixedHeight(150)
        self.reference_spectra_list.setVerticalScrollMode(QAbstractItemView.ScrollPerPixel)
        self.reference_spectra_list.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.reference_spectra_list.setToolTip(
            "Reference spectra loaded from file.\n"
            "Select one and press Apply to normalize the displayed spectra to it."
        )
        self.reference_spectra_list.setSelectionMode(QAbstractItemView.SingleSelection)
        self.reference_spectra_list.itemSelectionChanged.connect(self._reference_selection_changed)
        for key in (QKeySequence.Delete, QKeySequence(Qt.Key_Backspace)):
            shortcut = QShortcut(key, self.reference_spectra_list)
            shortcut.setContext(Qt.WidgetShortcut)
            shortcut.activated.connect(self.delete_selected_reference_spectrum)
        layout.addWidget(self.reference_spectra_list)

        controls = QHBoxLayout()
        self.reference_spectra_count = QLabel("0 spectra")
        self.reference_load_button = QPushButton("Load")
        self.reference_load_button.setToolTip("Load reference spectra from neaSNOM spectrum files")
        self.reference_load_button.clicked.connect(self._load_reference_spectra_dialog)
        self.reference_apply_button = QPushButton("Apply")
        self.reference_apply_button.setObjectName("referenceApplyButton")
        self.reference_apply_button.setCheckable(True)
        self.reference_apply_button.setEnabled(False)
        self.reference_apply_button.setToolTip(
            "Normalize the displayed spectra to the selected reference spectrum"
        )
        self.reference_apply_button.toggled.connect(self.reference_spectrum_changed)
        controls.addWidget(self.reference_spectra_count)
        controls.addStretch(1)
        controls.addWidget(self.reference_load_button)
        controls.addWidget(self.reference_apply_button)
        layout.addLayout(controls)
        return group

    def _load_reference_spectra_dialog(self):
        paths, _ = QFileDialog.getOpenFileNames(
            self,
            "Load reference spectra",
            str(SIMULATED_SEQUENCE_FOLDER if SIMULATED_SEQUENCE_FOLDER.is_dir() else Path.home()),
            "Spectrum files (*.txt);;All files (*)",
        )
        self.load_reference_spectra(paths)

    def load_reference_spectra(self, paths):
        """Read spectrum files and append them to the reference list; the last
        one loaded is selected. Files that cannot be read are reported."""
        records, errors = [], []
        for path in paths:
            try:
                records.append(read_reference_spectrum(path))
            except Exception as error:
                log.warning("Reference spectrum %s could not be read", path, exc_info=True)
                errors.append(f"{Path(path).name}: {error}")
        loaded = self.add_reference_spectra(records)
        if errors:
            QMessageBox.warning(
                self, "Reference spectra", "Could not load:\n" + "\n".join(errors)
            )
        return loaded

    def add_reference_spectra(self, records):
        """Append reference records ({"name", "spectra", "source", "path"}) to
        the list and select the last one added. Returns how many were added."""
        for record in records:
            record.setdefault("path", None)
            record.setdefault("source", "")
            self._reference_spectra.append(record)
            self._add_reference_row(len(self._reference_spectra) - 1, record)
        self._update_reference_count()
        if records:
            self.reference_spectra_list.setCurrentRow(len(self._reference_spectra) - 1)
        return len(records)

    def _add_reference_row(self, row, record):
        item = QListWidgetItem()
        widget = ReferenceSpectrumItem(row + 1, record["name"], record["source"])
        widget.name_edited.connect(lambda text, item=item: self._reference_renamed(item, text))
        widget.delete_clicked.connect(
            lambda item=item: self.delete_reference_spectrum(self.reference_spectra_list.row(item))
        )
        item.setSizeHint(widget.sizeHint())
        self.reference_spectra_list.addItem(item)
        self.reference_spectra_list.setItemWidget(item, widget)

    def _reference_renamed(self, item, text):
        row = self.reference_spectra_list.row(item)
        if 0 <= row < len(self._reference_spectra):
            self._reference_spectra[row]["name"] = text

    def _update_reference_count(self):
        count = len(self._reference_spectra)
        self.reference_spectra_count.setText(f"{count} spectr{'um' if count == 1 else 'a'}")

    def reference_spectrum_paths(self):
        """Files the reference spectra were loaded from (not those taken from points)."""
        return [record["path"] for record in self._reference_spectra if record.get("path") is not None]

    def reference_spectrum_widget(self, row):
        return self.reference_spectra_list.itemWidget(self.reference_spectra_list.item(row))

    def selected_reference_index(self):
        rows = [self.reference_spectra_list.row(item) for item in self.reference_spectra_list.selectedItems()]
        return rows[0] if rows else None

    def selected_reference_spectrum(self):
        """The selected reference record ({"name", "spectra", "path"}), or None."""
        row = self.selected_reference_index()
        return None if row is None else self._reference_spectra[row]

    def active_reference_spectrum(self):
        """The reference to normalize the displayed spectra to: the selected
        one while Apply is on, otherwise None."""
        if not self.reference_apply_button.isChecked():
            return None
        return self.selected_reference_spectrum()

    def _reference_selection_changed(self):
        selected = self.selected_reference_index() is not None
        self.reference_apply_button.setEnabled(selected)
        if not selected and self.reference_apply_button.isChecked():
            # Unchecking emits reference_spectrum_changed itself.
            self.reference_apply_button.setChecked(False)
            return
        if self.reference_apply_button.isChecked():
            self.reference_spectrum_changed.emit()

    def delete_selected_reference_spectrum(self):
        row = self.selected_reference_index()
        if row is not None:
            self.delete_reference_spectrum(row)

    def delete_reference_spectrum(self, row):
        if not 0 <= row < len(self._reference_spectra):
            return
        del self._reference_spectra[row]
        self.reference_spectra_list.takeItem(row)
        for index, record in enumerate(self._reference_spectra):
            self.reference_spectrum_widget(index).set_row(
                index + 1, record["name"], record["source"]
            )
        self._update_reference_count()

    def _build_area_select_group(self):
        group = CollapsibleGroupBox("Drift reference")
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
        self.drift_reference_pixel_area_x = self._int_spin(0, MAX_PIXELS)
        self.drift_reference_pixel_area_y = self._int_spin(0, MAX_PIXELS)
        self.drift_reference_integration_time = self._integration_time_combo()
        self.drift_reference_rotation = self._float_spin(0.0, 360.0, decimals=1)
        self.drift_reference_mirror_position = self._mirror_spin(decimals=2)

        self.drift_reference_pixel_size_label = self._pixel_size_label(
            self.drift_reference_scan_area_x, self.drift_reference_scan_area_y,
            self.drift_reference_pixel_area_x, self.drift_reference_pixel_area_y,
        )
        self.drift_reference_scan_time_label = self._scan_time_label(
            self.drift_reference_pixel_area_x, self.drift_reference_pixel_area_y,
            self.drift_reference_integration_time,
        )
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

        self.drift_reference_scan_speed_label = self._scan_speed_label(
            self.drift_reference_scan_area_x, self.drift_reference_pixel_area_x,
            self.drift_reference_integration_time,
        )
        form.addRow("", self._info_block(
            self.drift_reference_pixel_size_label, self.drift_reference_scan_speed_label,
            self.drift_reference_scan_time_label,
        ))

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

    def _mirror_spin(self, decimals=3):
        """A mirror position (um), limited to the mirror travel."""
        return self._float_spin(MIRROR_POSITION_MIN, MIRROR_POSITION_MAX, decimals=decimals)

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

    def _scan_area_icon(self):
        pixmap = QPixmap(22, 22)
        pixmap.fill(Qt.transparent)
        painter = QPainter(pixmap)
        painter.setRenderHint(QPainter.Antialiasing)
        color = QColor(self._theme_colors["text"])
        pen = QPen(color, 1.8)
        pen.setDashPattern([2.2, 1.6])
        painter.setPen(pen)
        painter.drawRect(QRectF(4, 4, 14, 14))
        painter.setPen(Qt.NoPen)
        painter.setBrush(color)
        painter.drawEllipse(QPointF(11, 11), 2, 2)
        painter.end()
        return QIcon(pixmap)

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

    @staticmethod
    def _info_block(*lines):
        """Lines of information, one below the other, below all the fields
        of a group."""
        widget = QWidget()
        widget.setObjectName("fieldInfoBlock")
        layout = QVBoxLayout(widget)
        layout.setContentsMargins(0, 4, 0, 4)
        layout.setSpacing(2)
        for line in lines:
            layout.addWidget(line)
        return widget

    @staticmethod
    def _info_label(tooltip):
        label = QLabel()
        label.setObjectName("fieldInfo")
        label.setToolTip(tooltip)
        return label

    def _pixel_size_label(self, area_x, area_y, pixels_x, pixels_y):
        """A label with the pixel size along x and y (scan area / pixels),
        following the four controls."""
        label = self._info_label("Size of one pixel along x and y: scan area / pixel area")

        def update(*_):
            label.setText("Pixel size " + format_pixel_size(
                area_x.value(), pixels_x.value(), area_y.value(), pixels_y.value()
            ))

        for control in (area_x, area_y, pixels_x, pixels_y):
            control.valueChanged.connect(update)
        label.refresh = update
        update()
        return label

    def _scan_speed_label(self, area_x, pixels_x, integration_time):
        """A label with the scan speed along x: x size / (pixels along x x
        integration time per pixel), following the three controls."""
        label = self._info_label(
            "Speed of the tip along a scan line: x size / (x pixels \u00d7 integration time)"
        )

        def update(*_):
            label.setText("Scan speed " + scan_speed_text(
                area_x.value(), pixels_x.value(), _combo_milliseconds(integration_time)
            ))

        for control in (area_x, pixels_x):
            control.valueChanged.connect(update)
        integration_time.currentTextChanged.connect(update)
        label.refresh = update
        update()
        return label

    def _scan_time_label(self, pixels_x, pixels_y, integration_time):
        """A label with the estimated time of one back and forth scan: 2 x
        pixels x integration time per pixel, following the three controls."""
        label = self._info_label(
            "Estimated time of the back and forth scan: 2 \u00d7 pixel area \u00d7 "
            "integration time per pixel.\n"
            "Scanner overhead (line turnarounds, moving to the start) is not included."
        )

        def update(*_):
            milliseconds = _combo_milliseconds(integration_time)
            seconds = estimated_duration(1, pixels_x.value(), pixels_y.value(), milliseconds)
            # Rounded first, so that 980.0000000001 s is not shown as 0:16:21.
            label.setText(f"Scan time \u2248 {format_hms(round(seconds, 6))}")

        for control in (pixels_x, pixels_y):
            control.valueChanged.connect(update)
        integration_time.currentTextChanged.connect(update)
        label.refresh = update
        update()
        return label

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
        self.sequence_name.setText(step.name)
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
        # Its fields changed without signals.
        self.drift_reference_pixel_size_label.refresh()
        self.drift_reference_scan_speed_label.refresh()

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
            (self.sequence_name, step, "name", True),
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
            elif isinstance(control, QLineEdit):
                control.textChanged.connect(
                    lambda text, parameters=parameters, name=name, update_preview=update_preview:
                    self._parameter_changed(parameters, name, text.strip(), update_preview)
                )

    def _parameter_changed(self, parameters, name, value, update_preview):
        if self._updating:
            return
        setattr(parameters, name, value)
        self._update_sequence_info()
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
            integration_time=_combo_milliseconds(self.rapid_integration_time),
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

    def drift_reference_scan_parameters(self):
        """A copy of the drift reference area's scan parameters (all of
        them, its mirror position included). NoReferenceAreaError if no
        reference area is selected or it has no size."""
        reference = self.reference_area_parameters
        if reference is None:
            raise NoReferenceAreaError(NO_REFERENCE_AREA_MESSAGE)
        if reference.scan_area_x <= 0 or reference.scan_area_y <= 0:
            raise NoReferenceAreaError("The drift reference area must be larger than zero.")
        return replace(reference)

    def step_scan_image_parameters(self):
        """Step-scan parameters whose image settings (scanner position, scan
        area, pixels, integration time, rotation) are those of the drift
        reference area, and only those: the overview scan parameters are not
        used. NoReferenceAreaError if no reference area is selected."""
        reference = self.drift_reference_scan_parameters()
        return replace(
            self.step_scan_parameters,
            scanner_position_x=reference.scanner_position_x,
            scanner_position_y=reference.scanner_position_y,
            scan_area_x=reference.scan_area_x,
            scan_area_y=reference.scan_area_y,
            pixel_area_x=reference.pixel_area_x,
            pixel_area_y=reference.pixel_area_y,
            integration_time=reference.integration_time,
            rotation=reference.rotation,
        )


class StepScanGui(QMainWindow):
    # Tip state reported by the TipStateMonitor thread.
    tip_state_changed = Signal(object)
    # Tip position (x, y) in um, from TipPositionMonitor.
    tip_position_changed = Signal(float, float)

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
        self._tip_monitor = None
        self._tip_position_monitor = None
        self._measurement_label = "Measure Single"
        self._measurement_is_fourier = False
        self.spectrum_data = None
        self._spectrum_curves = []
        self._measurement_parameters = None
        self._image_channels = {}
        # The running white-light measurement has shown its image so far.
        self._partial_image_shown = False
        self.overlay_tool_buttons = {}
        # Rapid scan (Rapid Scan tab): (overlay, index) of each point by its
        # key, every spectrum measured at it, the point being measured.
        self.simulated_rapid_point_ms = SIMULATED_RAPID_POINT_MS
        self.rapid_scan_sequence = None
        self.rapid_point_repeats = {}
        # Measurements of the rapid scan without a spectrum, and why.
        self.rapid_missing_spectra = 0
        self.rapid_spectrum_problem = ""
        self._rapid_sources = {}
        self._rapid_measuring = None
        # Offline acquisitions take simulated time and show their progress.
        self.simulated_single_ms = SIMULATED_SINGLE_MS
        self.simulated_overview_ms = SIMULATED_OVERVIEW_MS
        self._simulation_busy = False
        self._simulated_progress = None
        self._simulated_finish = None
        self._acquisition_timer = QTimer(self)
        self._acquisition_timer.setSingleShot(True)
        self._acquisition_timer.timeout.connect(self._finish_simulated_acquisition)
        self._progress_timer = QTimer(self)
        self._progress_timer.setInterval(SIMULATED_PROGRESS_TICK_MS)
        self._progress_timer.timeout.connect(self._update_simulated_progress)
        # Drift-corrected step-scan sequence (Step Scan tab): its worker runs in
        # _measurement_thread, so other acquisitions wait for it.
        self.simulated_step_scan_ms = SIMULATED_STEP_SCAN_MS
        self.step_scan_sequence = None
        self._step_scan_first_image = True
        # The threaded sequence running in _measurement_thread: "step",
        # "rapid" or None. Start Sequence stops it.
        self._running_sequence = None
        # Opened by the first Fourier scan.
        self.live_scan_window = None
        # Set once the window closes: late results of its threads are ignored.
        self._closing = False
        self._live_scan_runs = self._live_scan_number = 0
        self._simulated_advance = None
        self._build_menu()
        self._build_ui()

    def closeEvent(self, event):
        if self.measurement_running() and not self._confirm_abort_and_quit():
            event.ignore()
            return
        if self.measurement_running():
            log.warning("Quitting: %s aborted", self._measurement_label)
        log.info("Main window closing")
        self._closing = True
        if self._measurement_worker is not None:
            # Cancel the running scan before the window goes away.
            self._measurement_worker.request_stop()
            if self._measurement_thread is not None:
                self._measurement_thread.wait(30000)
        self._disconnect_on_close()
        self._stop_tip_monitor()
        for timer in (self._acquisition_timer, self._progress_timer):
            timer.stop()
        self._simulated_finish = None
        if self.live_scan_window is not None:
            self.live_scan_window.close()
        super().closeEvent(event)

    def measurement_running(self):
        """Whether any measurement runs: a single scan, an overview, a
        sequence, or a simulated one."""
        return self._measurement_thread is not None or self._simulation_busy

    def _confirm_abort_and_quit(self):
        """Ask whether to abort the running measurement and quit. The
        measurement goes on meanwhile."""
        dialog = QMessageBox(
            QMessageBox.Warning, "Measurement running",
            f"{self._measurement_label} is still running.\n\nAbort it and quit?",
            parent=self,
        )
        abort = dialog.addButton("Abort and quit", QMessageBox.DestructiveRole)
        keep = dialog.addButton("Keep measuring", QMessageBox.RejectRole)
        # Enter, Escape and the X button keep measuring.
        dialog.setDefaultButton(keep)
        dialog.setEscapeButton(keep)
        dialog.exec()
        return dialog.clickedButton() is abort

    def _disconnect_on_close(self):
        """Disconnect from the instrument, if connected, and wait for it. As
        with Disconnect, the tip stays where it is."""
        if self._disconnect_thread is not None:
            self._disconnect_thread.wait(DISCONNECT_ON_CLOSE_SECONDS * 1000)
            return
        handler = self.handler if self.connected else None
        if self._connection_thread is not None:
            # A connection being made is closed as soon as it is there.
            self._connection_thread.wait(30000)
            handler = self._connection_worker.handler
        if handler is None:
            return
        self._stop_tip_monitor()

        def close():
            try:
                handler.close()
            except Exception:
                log.exception("Disconnecting on close failed")

        # In a thread, so that the window closes even if this hangs.
        thread = threading.Thread(target=close, name="DisconnectOnClose", daemon=True)
        thread.start()
        thread.join(DISCONNECT_ON_CLOSE_SECONDS)
        self._clear_connection_state()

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
        self.log_folder_action = QAction("Show log folder", self)
        self.log_folder_action.setToolTip("Open the folder of the log files")
        self.log_folder_action.triggered.connect(self.show_log_folder)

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
        menu.addAction(self.log_folder_action)
        menu.addSeparator()
        menu.addAction(self.quit_action)

    def show_log_folder(self):
        """Open the folder of the log files in the file browser."""
        folder = app_logging.log_dir()
        if app_logging.log_file() is None or not folder.is_dir():
            QMessageBox.information(
                self, "Log folder",
                f"There is no log file: logging to a file is not set up, or {folder} "
                "cannot be written.",
            )
            return
        if not QDesktopServices.openUrl(QUrl.fromLocalFile(str(folder))):
            QMessageBox.information(self, "Log folder", f"The log files are in {folder}.")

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
        self.parameter_panel.show_scan_area_button.toggled.connect(
            self.image_preview.set_scan_area_visible
        )
        self.parameter_panel.active_tab_changed.connect(self._update_overlay_tools_state)
        self.image_preview.scan_region_selected.connect(self._reference_area_selected)
        self.image_preview.overlay_drawn.connect(self._overlay_drawn)
        self.image_preview.points_changed.connect(self.parameter_panel.set_rapid_points)
        self.image_preview.point_statuses_changed.connect(self.parameter_panel.set_point_statuses)
        self.image_preview.point_statuses_changed.connect(
            lambda _statuses: self._update_add_reference_button(
                self.parameter_panel.selected_rapid_point_indices()
            )
        )
        self.parameter_panel.rapid_points_delete_requested.connect(self.image_preview.delete_points)
        self.parameter_panel.rapid_points_selection_changed.connect(self.image_preview.set_highlighted_points)
        self.parameter_panel.rapid_points_selection_changed.connect(self._plot_selected_point_spectra)
        self.parameter_panel.rapid_point_renamed.connect(self.image_preview.set_point_name)
        self.parameter_panel.linescan_renamed.connect(self.image_preview.set_scan_name)
        self.parameter_panel.rapid_points_reordered.connect(self.image_preview.reorder_points)
        self.parameter_panel.reference_spectrum_changed.connect(self._reference_spectrum_changed)
        self.parameter_panel.rapid_points_selection_changed.connect(self._update_add_reference_button)
        self.parameter_panel.rapid_points_add_reference_requested.connect(self._add_point_spectra_to_references)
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
        self.image_preview.colormap_applied.connect(self.colormap_popup.show_colormap)
        self.colormap_popup.show_colormap(self.image_preview.colormap_name)
        self.colormap_popup.range_changed.connect(self.image_preview.set_color_range)
        self.image_preview.color_range_changed.connect(self.colormap_popup.show_range)

        image_panel = QWidget()
        image_layout = QVBoxLayout(image_panel)
        image_layout.setContentsMargins(8, 0, 8, 0)
        image_layout.setSpacing(12)

        image_group = CollapsibleGroupBox("Image")
        image_group.setObjectName("displayGroup")
        image_group_layout = QVBoxLayout(image_group)
        image_group_layout.setContentsMargins(9, 0, 9, 0)
        image_group_layout.addWidget(self.image_preview, 1)
        image_splitter = QSplitter(Qt.Vertical)
        image_splitter.setChildrenCollapsible(False)
        image_splitter.setHandleWidth(10)
        spectrum_group = self._build_spectrum_group()
        for group, toolbar in (
            (image_group, self.overlay_toolbar), (spectrum_group, self.spectrum_toolbar)
        ):
            row = self._with_side_toolbar(group, toolbar)
            image_splitter.addWidget(row)
            self._fold_in_splitter(image_splitter, row, group, toolbar)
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
    def _fold_in_splitter(splitter, row, group, toolbar):
        """Let `group`, shown with `toolbar` in `row` of `splitter`, collapse
        to its title bar: the other panes take the space, and expanding gives
        the pane back the height it had."""
        saved = {}

        def changed(expanded):
            index = splitter.indexOf(row)
            if not expanded:
                saved["height"] = splitter.sizes()[index]
                # The toolbar is taller than the title bar.
                toolbar.hide()
                row.setMaximumHeight(group.header_height())
                return
            row.setMaximumHeight(QWIDGETSIZE_MAX)
            toolbar.show()
            sizes = splitter.sizes()
            total = sum(sizes)
            others = total - sizes[index]
            height = min(saved.get("height", total // 2), total)
            rest = total - height
            splitter.setSizes([
                height if i == index else (round(size * rest / others) if others else 0)
                for i, size in enumerate(sizes)
            ])

        group.expanded_changed.connect(changed)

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

    def _show_spectrum_limits_popup(self):
        if self.spectrum_plot is not None:
            view = self.spectrum_plot.getViewBox()
            view.updateAutoRange()  # Auto scaling is otherwise deferred to the next paint.
            x_range, y_range = view.viewRange()
            self.spectrum_limits_popup.show_view_range(x_range, y_range)
        self.spectrum_limits_popup.apply_theme(self.theme_colors)
        self.spectrum_limits_popup.show_beside(self.spectrum_limits_button)

    def _show_spectrum_colors_popup(self):
        self.spectrum_colors_popup.apply_theme(self.theme_colors)
        self.spectrum_colors_popup.show_beside(self.spectrum_colors_button)

    def _show_phase_rotation_popup(self):
        self.phase_rotation_button.setChecked(self.phase_rotation_popup.is_enabled())
        self.phase_rotation_popup.apply_theme(self.theme_colors)
        self.phase_rotation_popup.show_beside(self.phase_rotation_button)

    @Slot()
    def _phase_rotation_changed(self):
        popup = self.phase_rotation_popup
        self.phase_rotation_button.setChecked(popup.is_enabled())
        channel = self.spectrum_channel_selector.currentText()
        if channel and self._spectrum_curves:
            self._draw_spectrum_channel(channel)
        if not popup.is_enabled():
            self.status_field_4.setText("Phase rotation off")
        elif RotatePhase is None:
            self.status_field_4.setText("Phase rotation requires pySNOM")
        elif channel and spectrum_datatype(channel) != DataTypes.Phase:
            self.status_field_4.setText("Phase rotation applies to phase channels only")
        else:
            params = popup.parameters()
            where = "constant" if params["constant_shift"] else f"at {params['wn_ref']:g} cm\u207b\u00b9"
            self.status_field_4.setText(f"Phase rotated {params['degree']:g}\u00b0 {where}")

    def _phase_rotation(self, channel):
        """The RotatePhase to apply to `channel`, or None (off, not a phase channel)."""
        popup = getattr(self, "phase_rotation_popup", None)
        if popup is None or not popup.is_enabled() or RotatePhase is None:
            return None
        if spectrum_datatype(channel) != DataTypes.Phase:
            return None
        return RotatePhase(**popup.parameters())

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

        self.spectrum_limits_button = QToolButton()
        self.spectrum_limits_button.setIcon(self._overlay_tool_icon("axis_limits"))
        self.spectrum_limits_button.setIconSize(QPixmap(28, 28).size())
        self.spectrum_limits_button.setToolTip("Axis limits")
        self.spectrum_limits_button.setToolButtonStyle(Qt.ToolButtonIconOnly)
        self.spectrum_limits_button.setFixedSize(42, 42)
        self.spectrum_limits_button.clicked.connect(self._show_spectrum_limits_popup)
        layout.addWidget(self.spectrum_limits_button)

        self._spectrum_limits = {"x": None, "y": None}
        self.spectrum_limits_popup = AxisLimitsPopup(self)
        self.spectrum_limits_popup.limits_changed.connect(self._set_spectrum_axis_limits)
        self.spectrum_limits_popup.autoscale_y_requested.connect(self._autoscale_spectrum_y)
        self.spectrum_limits_popup.autoscale_requested.connect(self._autoscale_spectrum)

        self.spectrum_colors_button = QToolButton()
        self.spectrum_colors_button.setIcon(self._overlay_tool_icon("spectrum_colors"))
        self.spectrum_colors_button.setIconSize(QPixmap(28, 28).size())
        self.spectrum_colors_button.setToolTip("Colors of spectra selected in the point list")
        self.spectrum_colors_button.setToolButtonStyle(Qt.ToolButtonIconOnly)
        self.spectrum_colors_button.setFixedSize(42, 42)
        self.spectrum_colors_button.clicked.connect(self._show_spectrum_colors_popup)
        layout.addWidget(self.spectrum_colors_button)

        self.spectrum_colors_popup = FloatingPanel(self, "spectrumColorsPopup")
        colors_layout = QFormLayout(self.spectrum_colors_popup)
        colors_layout.setContentsMargins(12, 12, 12, 12)
        self.spectrum_colormap_selector = QComboBox()
        self.spectrum_colormap_selector.addItems([SPECTRUM_DISTINCT_COLORS, *colormap_names()])
        self.spectrum_colormap_selector.setMaxVisibleItems(15)
        self.spectrum_colormap_selector.setMinimumWidth(150)
        self.spectrum_colormap_selector.setToolTip(
            "Distinct colors, or a colormap spread over the selected points in list order"
        )
        self.spectrum_colormap_selector.currentTextChanged.connect(self._spectrum_colormap_changed)
        colors_layout.addRow("Colormap", self.spectrum_colormap_selector)

        self.phase_rotation_button = QToolButton()
        self.phase_rotation_button.setIcon(self._overlay_tool_icon("phase_rotation"))
        self.phase_rotation_button.setIconSize(QPixmap(28, 28).size())
        self.phase_rotation_button.setToolTip("Phase rotation (pySNOM RotatePhase)")
        self.phase_rotation_button.setToolButtonStyle(Qt.ToolButtonIconOnly)
        self.phase_rotation_button.setFixedSize(42, 42)
        # Shown pressed while the rotation is on; a click only opens the popup.
        self.phase_rotation_button.setCheckable(True)
        self.phase_rotation_button.clicked.connect(self._show_phase_rotation_popup)
        layout.addWidget(self.phase_rotation_button)

        self.phase_rotation_popup = PhaseRotationPopup(self)
        self.phase_rotation_popup.changed.connect(self._phase_rotation_changed)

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
        self._refresh_acquisition_buttons()

    def _set_acquisition_enabled(self, button, enabled):
        """Measure Single / Start Sequence: `enabled` says whether no other
        acquisition blocks the button; it is only usable on ACQUISITION_TABS."""
        button.setProperty("acquisitionFree", bool(enabled))
        self._refresh_acquisition_buttons()

    def _refresh_acquisition_buttons(self):
        if not hasattr(self, "get_image_button"):
            return
        on_tab = self.parameter_panel.active_tab_name() in ACQUISITION_TABS
        for button in (self.get_image_button, self.start_sequence_button):
            free = button.property("acquisitionFree")
            free = True if free is None else bool(free)
            # A running sequence can be stopped from any tab.
            running = button is self.start_sequence_button and self._running_sequence is not None
            button.setEnabled(free and (on_tab or running))
            button.setToolTip("" if on_tab or running else ACQUISITION_TAB_TOOLTIP)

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

        if self.live_scan_window is not None:
            self.live_scan_window.set_theme(self.theme_colors, self.accent_color)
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
            self.start_sequence_button.setIcon(
                self._material_icon("stop" if self._running_sequence is not None else "play")
            )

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
        if hasattr(self, "spectrum_limits_button"):
            self.spectrum_limits_button.setIcon(self._overlay_tool_icon("axis_limits"))
        if hasattr(self, "spectrum_colors_button"):
            self.spectrum_colors_button.setIcon(self._overlay_tool_icon("spectrum_colors"))
        if hasattr(self, "phase_rotation_button"):
            self.phase_rotation_button.setIcon(self._overlay_tool_icon("phase_rotation"))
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
        elif tool == "spectrum_colors":
            for offset, color in ((0, "#440154"), (5, "#21918c"), (10, "#fde725")):
                painter.setPen(QPen(QColor(color), 2))
                painter.drawPolyline([
                    QPointF(4, 12 + offset), QPointF(9, 6 + offset),
                    QPointF(15, 10 + offset), QPointF(20, 4 + offset), QPointF(24, 8 + offset),
                ])
        elif tool == "axis_limits":
            painter.drawLine(QPointF(6, 4), QPointF(6, 22))
            painter.drawLine(QPointF(6, 22), QPointF(24, 22))
            painter.setPen(QPen(QColor(self.accent_color), 2))
            painter.drawPolyline([QPointF(8, 18), QPointF(12, 10), QPointF(16, 15), QPointF(21, 7)])
            painter.setPen(QPen(QColor("#f97316"), 1.5, Qt.DashLine))
            painter.drawLine(QPointF(10, 5), QPointF(10, 21))
            painter.drawLine(QPointF(22, 5), QPointF(22, 21))
        elif tool == "phase_rotation":
            # Circular arrow around a phase wave.
            painter.drawArc(QRectF(4, 4, 20, 20), 60 * 16, 290 * 16)
            painter.setBrush(QColor(self.theme_colors["text"]))
            painter.setPen(Qt.NoPen)
            painter.drawPolygon(QPolygonF([QPointF(19, 2.5), QPointF(23.5, 8.5), QPointF(16, 9)]))
            painter.setBrush(Qt.NoBrush)
            painter.setPen(QPen(QColor(self.accent_color), 2))
            painter.drawPolyline(QPolygonF([
                QPointF(8, 14), QPointF(10, 10.5), QPointF(12.5, 10.5), QPointF(15.5, 17.5),
                QPointF(18, 17.5), QPointF(20, 14),
            ]))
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
        elif icon == "stop":
            painter.setBrush(QColor(color))
            painter.drawRoundedRect(QRectF(s * 0.28, s * 0.28, s * 0.44, s * 0.44), 2, 2)

        painter.end()
        return QIcon(pixmap)

    def _build_status_bar(self):
        status_bar = QStatusBar()
        self.setStatusBar(status_bar)

        self.connection_status = QLabel("Disconnected")
        self.tip_status = QLabel()
        self.tip_status.setToolTip(
            "Tip state: in contact with the sample, approaching, or retracted (sample departed)"
        )
        self.status_field_2 = QLabel("")
        self.status_field_3 = QLabel("")
        self.status_field_4 = QLabel("")
        self.position_status = QLabel("x: --, y: --")

        fields = [
            self.connection_status,
            self.tip_status,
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
        self.tip_state = None
        self.tip_state_changed.connect(self._show_tip_state)
        self.tip_position_changed.connect(self.image_preview.set_tip_position)
        self.image_preview.tip_drag_allowed = self._tip_can_be_moved
        self.image_preview.tip_move_requested.connect(self._move_tip)
        self._show_tip_state(None)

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
        group = CollapsibleGroupBox("Spectrum")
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
            # Automatic y scaling fits the data inside the visible x range, so
            # fixing x to a window rescales y to that window.
            self.spectrum_plot.getViewBox().setAutoVisible(y=True)
            layout.addWidget(self.spectrum_plot)
            self._apply_spectrum_theme()
        return group

    @Slot(str, object)
    def _set_spectrum_axis_limits(self, axis, limits):
        """Fix one spectrum axis at (low, high), or unlock it (None) without rescaling."""
        self._spectrum_limits[axis] = None if limits is None else (float(limits[0]), float(limits[1]))
        self._apply_spectrum_limits()

    def _autoscale_spectrum(self):
        """Fit both axes to the data (the popup has already unlocked them)."""
        if self.spectrum_plot is None:
            return
        view = self.spectrum_plot.getViewBox()
        view.enableAutoRange(axis=view.XYAxes, enable=True)
        view.updateAutoRange()
        self.spectrum_limits_popup.show_view_range(*view.viewRange())

    def _autoscale_spectrum_y(self):
        """Lock x at the displayed range and fit y to the data inside it."""
        if self.spectrum_plot is None:
            return
        view = self.spectrum_plot.getViewBox()
        view.updateAutoRange()
        x_low, x_high = view.viewRange()[0]
        popup = self.spectrum_limits_popup
        popup.set_fixed_limits("x", (x_low, x_high))
        popup.fixed_boxes["y"].setChecked(False)
        self._set_spectrum_axis_limits("y", None)
        view.enableAutoRange(axis=view.YAxis, enable=True)
        view.updateAutoRange()
        popup.show_view_range(*view.viewRange())

    def _apply_spectrum_limits(self, rescale_unlocked=False):
        """Hold fixed axes at their limits; unlocked axes keep their view
        unless rescale_unlocked (new data) asks to fit them to the data."""
        if self.spectrum_plot is None:
            return
        view = self.spectrum_plot.getViewBox()
        x_limits, y_limits = self._spectrum_limits["x"], self._spectrum_limits["y"]
        # A fixed axis ignores mouse zoom/pan so it stays where it was set.
        view.setMouseEnabled(x=x_limits is None, y=y_limits is None)
        for axis, limits, view_axis in (
            ("x", x_limits, view.XAxis),
            ("y", y_limits, view.YAxis),
        ):
            if limits is None:
                if rescale_unlocked:
                    view.enableAutoRange(axis=view_axis, enable=True)
            elif axis == "x":
                view.setXRange(*limits, padding=0)
            else:
                view.setYRange(*limits, padding=0)

    def _apply_spectrum_theme(self):
        if self.spectrum_plot is not None:
            self.spectrum_plot.setBackground(self.theme_colors["card"])
            for axis in ("bottom", "left"):
                self.spectrum_plot.getAxis(axis).setPen(self.theme_colors["text"])
                self.spectrum_plot.getAxis(axis).setTextPen(self.theme_colors["text"])
            if getattr(self, "_spectrum_curves", None):
                # Redraw so the curve picks up the new accent colour.
                self._draw_spectrum_channel(
                    self.spectrum_channel_selector.currentText(), rescale_unlocked=False
                )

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
        """Show a Fourier measurement result as the only spectrum. Returns
        why there is no spectrum, or ""."""
        data, problem = fourier_result_channels(result)
        self.parameter_panel.set_point_marker_colors({})
        self.image_preview.set_highlight_colors({})
        self._plot_spectra([("", data, None)])
        return problem

    @Slot(list)
    def _plot_selected_point_spectra(self, rows, rescale_unlocked=True):
        """Overlay the recorded spectra of the points selected in the point list.

        Points without a recorded spectrum are skipped; when none of the
        selected points has one, the current plot is left as it is.
        """
        spectra = self.image_preview.point_spectra()
        rows = [row for row in rows if 0 <= row < len(spectra) and spectra[row] is not None]
        if not rows:
            return
        records = self.image_preview.overlay_point_records()
        colors = self._point_curve_colors(len(rows))
        self._plot_spectra([
            (records[row][2] or f"Point {row + 1}", spectra[row], color)
            for row, color in zip(rows, colors)
        ], rescale_unlocked=rescale_unlocked)
        self.parameter_panel.set_point_marker_colors(dict(zip(rows, colors)))
        self.image_preview.set_highlight_colors(dict(zip(rows, colors)))
        count = f"{len(rows)} point{'' if len(rows) == 1 else 's'}"
        self.status_field_2.setText(f"Spectrum: {self.spectrum_channel_selector.currentText()} ({count})")

    def _point_curve_colors(self, count):
        """Curve colours for `count` point spectra, from the spectrum colour tool."""
        colormap = self.spectrum_colormap_selector.currentText()
        if colormap == SPECTRUM_DISTINCT_COLORS:
            return [SPECTRUM_CURVE_COLORS[i % len(SPECTRUM_CURVE_COLORS)] for i in range(count)]
        return colormap_colors(colormap, count)

    @Slot(str)
    def _spectrum_colormap_changed(self, _name):
        # Recolour the plotted point spectra; a single measured spectrum keeps
        # the accent colour and nothing happens.
        self._plot_selected_point_spectra(
            self.parameter_panel.selected_rapid_point_indices(), rescale_unlocked=False
        )

    def _plot_spectra(self, curves, rescale_unlocked=True):
        """Plot spectra given as (name, channel data, colour) triples, listing
        their channels; a colour of None means the current accent colour."""
        channels = []
        for _, data, _ in curves:
            channels.extend(name for name in self._spectrum_channels(data) if name not in channels)
        selected = self.spectrum_channel_selector.currentText()
        if selected not in channels:
            selected = self._default_spectrum_channel(channels)
        self._spectrum_curves = list(curves)
        self.spectrum_channel_selector.blockSignals(True)
        self.spectrum_channel_selector.clear()
        self.spectrum_channel_selector.addItems(channels)
        self.spectrum_channel_selector.setCurrentText(selected)
        self.spectrum_channel_selector.blockSignals(False)
        self.spectrum_channel_selector.setEnabled(bool(channels))
        self.spectrum_channel_selector.setToolTip(
            "Spectrum channel" if channels else "Measure a spectrum to choose its channel"
        )
        self._draw_spectrum_channel(selected, rescale_unlocked=rescale_unlocked)

    @Slot(str)
    def _display_spectrum_channel(self, channel):
        if not channel or not self._spectrum_curves:
            return
        self._draw_spectrum_channel(channel)
        self.status_field_2.setText(f"Spectrum: {channel}")

    @staticmethod
    def _spectrum_axis_label(channel):
        """Y-axis title and units for a channel: ...A is amplitude, ...P is phase."""
        if channel.endswith("A"):
            return f"{channel} amplitude", "a.u."
        if channel.endswith("P"):
            return f"{channel} phase", "rad"
        return channel, None

    def _points_with_spectra(self, rows):
        spectra = self.image_preview.point_spectra()
        return [row for row in rows if 0 <= row < len(spectra) and is_spectrum(spectra[row])]

    @Slot(list)
    def _update_add_reference_button(self, rows):
        self.parameter_panel.rapid_points_add_reference_button.setEnabled(
            bool(self._points_with_spectra(rows))
        )

    @Slot(list)
    def _add_point_spectra_to_references(self, rows):
        """Copy the spectra of the given points into the reference list."""
        rows = self._points_with_spectra(rows)
        if not rows:
            self.status_field_4.setText("Selected points have no spectrum")
            return
        spectra = self.image_preview.point_spectra()
        records = self.image_preview.overlay_point_records()
        added = self.parameter_panel.add_reference_spectra([
            {
                "name": records[row][2] or f"Point {row + 1}",
                "spectra": {name: np.array(values, copy=True) for name, values in spectra[row].items()},
                "source": f"Point {row + 1}: x = {records[row][0]:.4f} um, y = {records[row][1]:.4f} um",
                "path": None,
            }
            for row in rows
        ])
        self.status_field_4.setText(
            f"Added {added} point spectr{'um' if added == 1 else 'a'} to the references"
        )

    @Slot()
    def _reference_spectrum_changed(self):
        """Redraw the displayed spectra with or without the reference normalization."""
        channel = self.spectrum_channel_selector.currentText()
        if not channel or not self._spectrum_curves:
            return
        self._draw_spectrum_channel(channel)
        reference = self.parameter_panel.active_reference_spectrum()
        if reference is None:
            self.status_field_4.setText("Showing spectra without reference")
        elif NormalizeSpectrum is None:
            self.status_field_4.setText(f"Not normalized: {PYSNOM_PROBLEM}")
        elif self._normalization_reference(channel) is None:
            self.status_field_4.setText(f"Reference cannot normalize {channel}; showing raw spectra")
        else:
            self.status_field_4.setText(f"Normalized to {reference['name'] or 'reference'}")

    def _normalization_reference(self, channel):
        """(reference channel data, pySNOM DataType) to normalize `channel`
        with, or None when no reference is applied or it cannot be used."""
        reference = self.parameter_panel.active_reference_spectrum()
        if reference is None or NormalizeSpectrum is None:
            return None
        datatype = spectrum_datatype(channel)
        if datatype is None or channel not in reference["spectra"]:
            return None
        return reference["spectra"], datatype

    @staticmethod
    def _spectrum_xy(data, channel):
        y = np.ravel(np.asarray(data[channel], dtype=float))
        x = data.get("Wavenumber")
        x = None if x is None else np.ravel(np.asarray(x, dtype=float))
        has_axis = x is not None and x.size == y.size
        return (x if has_axis else np.arange(y.size, dtype=float)), y, has_axis

    def _normalized_spectrum(self, x, y, has_axis, reference, channel, datatype):
        """`y` normalized to the reference with pySNOM's NormalizeSpectrum.

        A reference on a different wavenumber axis is interpolated onto `x`;
        points outside the reference's range become NaN.
        """
        ref_x, ref_y, ref_has_axis = self._spectrum_xy(reference, channel)
        if ref_y.size != y.size or (has_axis and ref_has_axis and not np.allclose(ref_x, x)):
            if not (has_axis and ref_has_axis):
                return None
            order = np.argsort(ref_x)
            ref_y = np.interp(x, ref_x[order], ref_y[order], left=np.nan, right=np.nan)
        with np.errstate(divide="ignore", invalid="ignore"):
            result = np.asarray(NormalizeSpectrum(datatype=datatype).transform(y, ref_y), dtype=float)
        result[~np.isfinite(result)] = np.nan
        return result

    def _draw_spectrum_channel(self, channel, rescale_unlocked=True):
        if self.spectrum_plot is None:
            return
        self.spectrum_plot.clear()
        curves = self._spectrum_curves
        if not any(channel in data for _, data, _ in curves):
            return
        title, units = self._spectrum_axis_label(channel)
        normalization = self._normalization_reference(channel)
        if normalization is not None:
            reference, datatype = normalization
            title = f"{title} / reference"
            if datatype == DataTypes.Amplitude:
                units = None
        rotation = self._phase_rotation(channel)
        if rotation is not None:
            title = f"{title}, rotated"
        self.spectrum_plot.setLabel("left", title, units=units)
        for name, data, color in curves:
            color = color or self.accent_color
            if channel not in data:
                continue
            xs, y, has_axis = self._spectrum_xy(data, channel)
            if normalization is not None:
                normalized = self._normalized_spectrum(xs, y, has_axis, reference, channel, datatype)
                if normalized is not None:
                    y = normalized
            # The wavenumber-dependent rotation needs a wavenumber axis.
            if rotation is not None and (has_axis or rotation.constant_shift):
                y = np.asarray(rotation.transform(y, xs), dtype=float)
            self.spectrum_plot.plot(
                xs, y, pen=pg.mkPen(color, width=2), name=name or channel, connect="finite"
            )
        self._apply_spectrum_limits(rescale_unlocked=rescale_unlocked)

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
        if panel.active_tab_name() == STEP_SCAN_TAB:
            self.measure_drift_reference()
            return
        if not self.connected:
            self._show_simulated_spectrum()
            return
        if panel.active_tab_name() == "Rapid Scan":
            self._start_measurement(
                panel.current_parameters(), fourier_parameters=panel.rapid_scan_parameters()
            )
        else:
            self._start_measurement(panel.current_parameters())

    def measure_drift_reference(self):
        """Measure Single on the Step Scan tab: one white-light scan of the
        drift reference area with its own parameters (position, area,
        pixels, integration time, rotation and mirror position). Without a
        reference area an error is shown and nothing is measured. Without an
        instrument, a recorded image is shown, centred on the reference area.
        """
        label = DRIFT_REFERENCE_SINGLE_LABEL
        try:
            parameters = self.parameter_panel.drift_reference_scan_parameters()
        except NoReferenceAreaError as error:
            self.status_field_4.setText("Select a drift reference area")
            QMessageBox.critical(self, label, str(error))
            return
        if self.connected:
            self._start_measurement(parameters, reference=True, label=label)
        else:
            self._show_simulated_drift_reference(parameters)

    def _show_simulated_drift_reference(self, settings):
        """Offline drift reference scan: the recorded image of the simulated
        step scan, centred on the reference area, after simulated scan time
        (simulated_single_ms) with progress."""
        if self._measurement_thread is not None or self._simulation_busy or self.sequence_running():
            self.status_field_4.setText("Measurement in progress")
            return
        label = f"{DRIFT_REFERENCE_SINGLE_LABEL} (simulated)"
        try:
            data, parameters = read_simulated_overview(SIMULATED_OVERVIEW_FILE, settings)
        except Exception as error:
            log.warning("Recorded data could not be loaded", exc_info=True)
            self.status_field_4.setText("Simulated drift reference failed")
            QMessageBox.warning(self, label, f"Could not load simulated image: {error}")
            return
        # The recorded image keeps its size and pixels, centred where the
        # reference area would be measured (as in the offline step scan).
        parameters = replace(
            parameters,
            scanner_position_x=settings.scanner_position_x,
            scanner_position_y=settings.scanner_position_y,
        )

        def finish(elapsed_seconds):
            self._measurement_is_fourier = False
            self._measurement_parameters = parameters
            self._single_measurement_succeeded(data, elapsed_seconds)

        self._measurement_label = label
        self.status_field_2.setText(
            f"Measuring: {parameters.pixel_area_x} x {parameters.pixel_area_y} px"
        )
        self._simulate_acquisition(
            self.simulated_single_ms, finish, self._simulated_partial_image(data, parameters)
        )

    def start_overview_map(self):
        parameters = replace(self.overview_map_parameters)
        if not self.connected:
            self._show_simulated_overview(parameters)
            return
        self._start_measurement(parameters, overview=True)

    def _show_simulated_overview(self, settings):
        """Without an instrument, the Overview Map shows a recorded .gwy scan
        after simulated scan time (simulated_overview_ms) with progress."""
        if self._measurement_thread is not None or self._simulation_busy:
            self.status_field_4.setText("Measurement in progress")
            return
        try:
            data, parameters = read_simulated_overview(SIMULATED_OVERVIEW_FILE, settings)
        except Exception as error:
            log.warning("Recorded data could not be loaded", exc_info=True)
            self.status_field_4.setText("Simulated overview failed")
            QMessageBox.warning(self, "Overview Map", f"Could not load simulated overview: {error}")
            return

        def finish(elapsed_seconds):
            self._measurement_is_fourier = False
            self._measurement_parameters = parameters
            self._single_measurement_succeeded(data, elapsed_seconds)

        self._measurement_label = "Overview Map (simulated)"
        self.status_field_2.setText(
            f"Measuring: {parameters.pixel_area_x} x {parameters.pixel_area_y} px"
        )
        self._simulate_acquisition(
            self.simulated_overview_ms, finish, self._simulated_partial_image(data, parameters)
        )

    def simulation_running(self):
        """True while an offline acquisition (single, overview, sequence) runs."""
        return self._simulation_busy

    def _set_simulation_busy(self, busy, progress=None):
        """Lock the acquisition controls while an offline acquisition runs and
        show its progress: `progress` returns (fraction, remaining seconds)."""
        self._simulation_busy = busy
        self._simulated_progress = progress if busy else None
        for control in (
            self.parameter_panel.scan_start_button,
            self.parameter_panel.reference_start_button,
            self.connect_action,
        ):
            control.setEnabled(not busy)
        self._set_acquisition_enabled(self.get_image_button, not busy)
        self._set_acquisition_enabled(self.start_sequence_button, not busy)
        if not busy:
            self.connect_action.setEnabled(not self.connected)
        if self._simulated_progress is not None:
            self._progress_timer.start()
            self._update_simulated_progress()
        else:
            self._progress_timer.stop()

    @Slot()
    def _update_simulated_progress(self):
        if self._simulated_progress is not None:
            fraction, remaining = self._simulated_progress()
            self.status_field_3.setText(format_progress(fraction, remaining))
            if self._simulated_advance is not None:
                self._simulated_advance(fraction, remaining)

    def _simulate_acquisition(self, duration_ms, finish, advance=None):
        """Run an offline acquisition for `duration_ms` with progress, then
        call finish(elapsed seconds). `advance(fraction, remaining seconds)`
        is called with the progress, if given."""
        started = monotonic()
        self._simulated_advance = advance

        def progress():
            elapsed = monotonic() - started
            fraction = 1.0 if duration_ms <= 0 else min(1.0, elapsed * 1000.0 / duration_ms)
            return fraction, max(0.0, duration_ms / 1000.0 - elapsed)

        self._simulated_finish = lambda: finish(monotonic() - started)
        log.info("%s started", self._measurement_label)
        self.status_field_4.setText(f"{self._measurement_label} running")
        self._set_simulation_busy(True, progress)
        self._acquisition_timer.start(max(0, int(duration_ms)))

    @Slot()
    def _finish_simulated_acquisition(self):
        self._acquisition_timer.stop()
        finish, self._simulated_finish = self._simulated_finish, None
        if finish is None:
            return
        self._set_simulation_busy(False)
        finish()

    def load_recorded_sequence(self):
        """Load a recorded rapid scan: its overview and its point spectra.

        The overview image comes from the WL .gwy file; every raw NF S
        spectrum (not the NORM files) becomes a named, measured point overlay
        at its scanner position, with its spectrum (see
        ImagePreview.point_spectra), so selecting points in the list plots
        their spectra. The Si reference spectrum is added to the reference
        spectra list. Returns False (with a warning) if it cannot be read.
        """
        if self._measurement_thread is not None or self._simulation_busy:
            self.status_field_4.setText("Measurement in progress")
            return False
        try:
            data, parameters = read_simulated_overview(
                SIMULATED_SEQUENCE_OVERVIEW_FILE, replace(self.overview_map_parameters)
            )
            spectra = read_simulated_sequence_spectra(SIMULATED_SEQUENCE_FOLDER)
        except Exception as error:
            log.warning("Recorded data could not be loaded", exc_info=True)
            self.status_field_4.setText("Recorded rapid scan failed")
            QMessageBox.warning(self, "Recorded rapid scan", f"Could not load it: {error}")
            return False

        self._measurement_label = "Recorded rapid scan"
        self._measurement_is_fourier = False
        self._measurement_parameters = parameters
        self._single_measurement_succeeded(data, 0.0)

        # The recorded points replace the cast ones.
        preview = self.image_preview
        preview.clear_overlays()
        for record in spectra:
            x, y = record["position"]
            preview.overlays.append({
                "type": "point",
                "points": [QPointF(x, y)],
                "names": {0: record["name"]},
                "status": {0: POINT_MEASURED},
                "spectra": {0: record["spectra"]},
            })
        preview.update()
        preview._notify_points()
        preview.point_statuses_changed.emit(preview.point_statuses())
        self._load_simulated_reference()
        self.status_field_4.setText(f"Recorded rapid scan: {len(spectra)} spectra loaded")
        return True

    def _load_simulated_reference(self):
        """Add the recorded Si reference spectrum to the reference list, once."""
        panel = self.parameter_panel
        path = SIMULATED_REFERENCE_FILE
        if any(Path(known).resolve() == path for known in panel.reference_spectrum_paths()):
            return
        panel.load_reference_spectra([str(path)])

    def _show_simulated_spectrum(self):
        """Without an instrument, Measure Single shows a recorded spectrum
        after simulated measurement time (simulated_single_ms) with progress."""
        if self._measurement_thread is not None or self._simulation_busy:
            self.status_field_4.setText("Measurement in progress")
            return
        try:
            result = read_simulated_spectrum(SIMULATED_SPECTRUM_FILE)
        except Exception as error:
            log.warning("Recorded data could not be loaded", exc_info=True)
            self.status_field_4.setText("Simulated spectrum failed")
            QMessageBox.warning(self, "Measure Single", f"Could not load simulated spectrum: {error}")
            return

        rapid = self.parameter_panel.rapid_scan_parameters()
        runs = rapid["averaging"]
        interferogram = simulated_interferograms(result["spectra"], rapid)
        shown = [0.0]

        def advance(fraction, remaining):
            self._show_live_scan_progress(fraction, remaining)
            before, shown[0] = shown[0], min(runs, runs * fraction)
            if interferogram is not None:
                for data, run, finished in simulated_interferogram_updates(
                    interferogram, runs, before, shown[0]
                ):
                    self.live_scan_window.show_interferogram(data, run, runs, finished)
            if int(shown[0]) > int(before):
                self.live_scan_window.show_spectrum(result["spectra"], int(shown[0]), runs)

        def finish(elapsed_seconds):
            advance(1.0, 0.0)
            self._measurement_is_fourier = True
            self._single_measurement_succeeded(result, elapsed_seconds)

        self._measurement_label = "Measure Single (simulated)"
        self.status_field_2.setText("Measuring: 1 x 1 px")
        self._open_live_scan_for_single(rapid, self.parameter_panel.current_parameters())
        self._simulate_acquisition(self.simulated_single_ms, finish, advance)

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

    def _tip_can_be_moved(self):
        """Not while measuring, connecting or disconnecting."""
        return not (
            self.measurement_running() or self._closing
            or self._connection_thread is not None or self._disconnect_thread is not None
        )

    @Slot(float, float)
    def _move_tip(self, x, y):
        """Move the tip to where its marker was dragged. Offline, only the
        marker moves; else it follows the real tip on its way."""
        target = f"x {x:.3f}, y {y:.3f} \u00b5m"
        if not self.connected:
            self.image_preview.set_tip_position(x, y)
            self.status_field_4.setText(f"Tip at {target} (simulated)")
            return
        log.info("Moving the tip to %s", target)
        try:
            move_tip(x, y)
        except Exception as error:
            log.exception("Moving the tip failed")
            self.status_field_4.setText("Tip not moved")
            QMessageBox.critical(self, "Move tip", f"The tip was not moved to {target}.\n\n{error}")
            return
        self.status_field_4.setText(f"Moving tip to {target}")

    def _tip_in_contact(self, label):
        """Whether the tip is in contact with the sample, so that the
        measurement `label` may start. Measurements never approach the
        sample themselves: if the tip is not in contact, an error tells the
        user to approach first. The state is read now from the instrument
        (the status-bar monitor may lag), else the last monitored state."""
        try:
            state = read_tip_state(self.context)
        except Exception:
            log.warning("Reading the tip state failed; using the last one known", exc_info=True)
            state = self.tip_state
        if state == TIP_IN_CONTACT:
            return True
        log.warning("%s not started: the tip is not in contact (%s)", label, state)
        self._show_tip_state(state)
        self.status_field_4.setText("Tip out of contact")
        QMessageBox.critical(
            self, label, TIP_APPROACHING_MESSAGE if state == TIP_APPROACHING else TIP_OUT_OF_CONTACT_MESSAGE
        )
        return False

    def _start_measurement(
        self, parameters, *, overview=False, reference=False, fourier_parameters=None,
        label=None,
    ):
        label = label or (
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
        if not self._tip_in_contact(label):
            return

        log.info("%s started: %s", label, parameters)
        if fourier_parameters:
            log.info("%s spectrum settings: %s", label, fourier_parameters)
        self._measurement_label = label
        self.status_field_4.setToolTip("")
        self._partial_image_shown = False
        self._measurement_parameters = parameters
        self._measurement_is_fourier = fourier_parameters is not None
        if fourier_parameters:
            self.status_field_2.setText("Measuring: 1 x 1 px")
        else:
            self.status_field_2.setText(
                f"Measuring: {parameters.pixel_area_x} x {parameters.pixel_area_y} px"
            )
        # Replaced by the scan progress once the scan reports it.
        self.status_field_3.setText("Starting\u2026")
        self.status_field_4.setText(f"{label} running")
        self._set_acquisition_enabled(self.get_image_button, False)
        self.parameter_panel.scan_start_button.setEnabled(False)
        self.parameter_panel.reference_start_button.setEnabled(False)
        self._set_acquisition_enabled(self.start_sequence_button, False)
        self.connect_action.setEnabled(False)
        self.disconnect_action.setEnabled(False)
        QApplication.processEvents()

        self._measurement_thread = QThread(self)
        self._measurement_worker = SingleMeasurementWorker(
            self.handler,
            self.context,
            parameters,
            overview=overview,
            reference=reference,
            fourier_parameters=fourier_parameters,
        )
        self._measurement_worker.moveToThread(self._measurement_thread)
        self._measurement_thread.started.connect(self._measurement_worker.run)
        self._measurement_worker.measured.connect(self._single_measurement_succeeded)
        self._measurement_worker.progress.connect(self._show_measurement_progress)
        self._measurement_worker.partial.connect(self._single_measurement_partial)
        self._measurement_worker.image_partial.connect(self._show_partial_image)
        if fourier_parameters:
            self._open_live_scan_for_single(fourier_parameters, parameters)
            self._measurement_worker.progress.connect(self._show_live_scan_progress)
            self._measurement_worker.interferogram.connect(self.live_scan_window.show_interferogram)
        self._measurement_worker.failed.connect(self._single_measurement_failed)
        # Direct, so that the thread also ends while the window waits for it
        # on close (also below).
        self._measurement_worker.finished.connect(self._measurement_thread.quit, Qt.DirectConnection)
        self._measurement_worker.finished.connect(self._measurement_worker.deleteLater)
        self._measurement_thread.finished.connect(self._single_measurement_finished)
        self._measurement_thread.finished.connect(self._measurement_thread.deleteLater)
        self._measurement_thread.start()

    def _open_live_scan(self, rapid, scans=1, position="", extra=None):
        """Open the live window for a Fourier measurement of `scans` spectra
        with the rapid-scan settings `rapid`."""
        if self.live_scan_window is None:
            self.live_scan_window = LiveScanWindow(self.theme_colors, self.accent_color, self)
        low, high = interferometer_range(
            rapid["interferometer_center"], rapid["interferometer_distance"]
        )
        seconds = rapid_point_seconds(
            rapid["spectral_pixels"], rapid["averaging"], rapid["integration_time"]
        )
        self.live_scan_window.begin({
            "Type": self._measurement_label,
            "Position": position,
            "Mirror range": f"{low:.2f} \u2013 {high:.2f} \u00b5m",
            "Spectral resolution": (
                f"{spectral_resolution(low, high):.3f} cm\u207b\u00b9" if high > low else "\u2014"
            ),
            "Pixels": f"{rapid['spectral_pixels']}",
            "Averaging": f"{rapid['averaging']} run{'' if rapid['averaging'] == 1 else 's'}",
            "Integration time": f"{rapid['integration_time']:g} ms per pixel",
            "Time per spectrum": f"\u2248 {format_duration(seconds)}",
            **(extra or {}),
        }, mirror_range=(low, high), scans=scans)

    def _open_live_scan_for_single(self, rapid, parameters):
        x, y = parameters.scanner_position_x, parameters.scanner_position_y
        self._open_live_scan(rapid, position=f"x {x:.3f}, y {y:.3f} \u00b5m")
        self.live_scan_window.start_scan("Single spectrum", rapid["averaging"])

    @Slot(float, object)
    def _show_live_scan_progress(self, fraction, remaining_seconds):
        """Progress of a single Fourier scan in the live window."""
        self.live_scan_window.set_scan_progress(fraction)
        self.live_scan_window.set_total_progress(fraction, remaining_seconds)

    @Slot(float, object)
    def _show_measurement_progress(self, fraction, remaining_seconds):
        self.status_field_3.setText(format_progress(fraction, remaining_seconds))

    def _plot_partial_spectrum(self, name, spectra, done, total):
        """Show the spectrum averaged over the `done` finished runs of a
        running measurement of `total` runs."""
        self.parameter_panel.set_point_marker_colors({})
        self.image_preview.set_highlight_colors({})
        self._plot_spectra([(f"{name} ({done}/{total} runs)".strip(), spectra, None)])

    @Slot(object, int, int)
    def _single_measurement_partial(self, spectra, done, total):
        self._plot_partial_spectrum("", spectra, done, total)
        self.live_scan_window.show_spectrum(spectra, done, total)
        self.status_field_2.setText(f"Measuring: run {done}/{total} done")

    @Slot(object, float)
    def _single_measurement_succeeded(self, image_data, elapsed_seconds):
        log.info("%s complete in %.1f s", self._measurement_label, elapsed_seconds)
        if getattr(self, "_measurement_is_fourier", False):
            self.spectrum_data = image_data
            problem = self._plot_spectrum(image_data)
            if self.live_scan_window is not None:
                self.live_scan_window.scan_measured(fourier_result_channels(image_data)[0])
                self.live_scan_window.finish("Spectrum missing" if problem else "Complete")
            self.status_field_2.setText(
                "Measured: no spectrum" if problem else "Measured: Fourier spectrum"
            )
            self.status_field_3.setText(f"Done in {format_duration(round(elapsed_seconds))}")
            if problem:
                self._show_missing_spectrum(f"{self._measurement_label}: spectrum missing", problem)
            else:
                self.status_field_4.setText(f"{self._measurement_label} complete")
            return
        selected_channel = self.image_channel_selector.currentText()
        try:
            # Keep the user's zoom while the image was measured.
            channel = self._show_image_channels(
                image_data, self._measurement_parameters,
                reset_view=not self._partial_image_shown,
            )
        except Exception as error:
            log.exception("Showing the image failed")
            self.status_field_4.setText("Preview failed")
            QMessageBox.warning(self, "Preview failed", str(error))
            return
        self.status_field_2.setText(
            f"Measured: {channel}"
        )
        self.status_field_3.setText(f"Done in {format_duration(round(elapsed_seconds))}")
        if self._measurement_label.startswith("Overview Map"):
            self._clear_rapid_scan()
        if selected_channel and selected_channel != channel:
            self.status_field_4.setText(f"{selected_channel} unavailable; showing {channel}")
        else:
            self.status_field_4.setText(f"{self._measurement_label} complete")

    @Slot(object)
    def _show_partial_image(self, data):
        """Show the image of a white-light scan so far."""
        if not self._can_show_partial(data):
            return
        if not self._partial_image_shown and self._measurement_label.startswith("Overview Map"):
            # It shows the old map and would cover the new one.
            self.image_preview.clear_reference_image()
        try:
            self._show_image_channels(
                data, self._measurement_parameters, reset_view=not self._partial_image_shown
            )
        except Exception as error:
            # Not modal: the scan goes on. Early images may have no values
            # yet, so only in the log file.
            log.debug("Showing the image so far failed", exc_info=True)
            self.status_field_4.setText(f"Preview failed: {error}")
        else:
            # Only now: the first image shown resets the view.
            self._partial_image_shown = True

    def _can_show_partial(self, data):
        """Not without the selected channel, which would change the selection:
        the channels do not all arrive at the same moment."""
        selected = self.image_channel_selector.currentText()
        return not self._closing and (not selected or selected in data)

    def _simulated_partial_image(self, data, parameters):
        """The `advance` of _simulate_acquisition that builds up `data`."""
        self._partial_image_shown = False

        def advance(fraction, _remaining):
            if 0.0 < fraction < 1.0:
                self._measurement_parameters = parameters
                self._show_partial_image(partial_image(data, fraction))

        return advance

    def _show_missing_spectrum(self, text, problem):
        """Report a missing spectrum in the status bar, with the reason
        (which can be long) as its tooltip."""
        log.warning("%s: %s", text, problem)
        self.status_field_4.setText(text)
        self.status_field_4.setToolTip(problem)

    def _clear_rapid_scan(self):
        """Start the Rapid Scan afresh on a new overview: its points (with
        their states and spectra) and the plotted spectra belong to the old
        map. Loaded reference spectra are kept."""
        self.image_preview.clear_points()
        self.image_preview.clear_reference_image()
        self.parameter_panel.set_point_marker_colors({})
        self.spectrum_data = None
        self._plot_spectra([])
        self._update_add_reference_button([])

    def _show_image_channels(self, image_data, parameters, reset_view=True):
        """Show measured image channels: the selected channel if measured,
        else the first, placed by `parameters`. Returns the channel shown."""
        if not image_data:
            raise ValueError("Scan finished, but no data was returned.")
        selected_channel = self.image_channel_selector.currentText()
        channel = selected_channel if selected_channel in image_data else next(iter(image_data))
        self.image_preview.set_image_data(self._display_data(image_data[channel]), channel)
        if parameters is not None:
            self.image_preview.set_image_parameters(replace(parameters), reset_view=reset_view)
        self._image_channels = image_data
        if [self.image_channel_selector.itemText(i) for i in range(self.image_channel_selector.count())] != list(image_data):
            self.image_channel_selector.blockSignals(True)
            self.image_channel_selector.clear()
            self.image_channel_selector.addItems(list(image_data))
            self.image_channel_selector.blockSignals(False)
        self.image_channel_selector.blockSignals(True)
        self.image_channel_selector.setCurrentText(channel)
        self.image_channel_selector.blockSignals(False)
        self.image_channel_selector.setEnabled(True)
        return channel

    @Slot(str)
    def _display_image_channel(self, channel):
        if not channel or not self._image_channels:
            return
        try:
            self.image_preview.set_image_data(
                self._display_data(self._image_channels[channel]), channel
            )
        except Exception as error:
            log.exception("Showing channel %s failed", channel)
            self.image_channel_selector.blockSignals(True)
            self.image_channel_selector.setCurrentText(self.image_preview.image_channel)
            self.image_channel_selector.blockSignals(False)
            self.status_field_4.setText("Preview failed")
            QMessageBox.warning(self, "Preview failed", str(error))
            return
        if not self.measurement_running():
            self.status_field_2.setText(f"Measured: {channel}")

    def _display_data(self, data):
        line_level = self.line_level_button.isChecked()
        plane = self.plane_level_button.isChecked()
        if not line_level and not plane:
            return data
        if BackgroundPolyFit is None or LineLevel is None:
            raise RuntimeError(f"Image processing is unavailable: {PYSNOM_PROBLEM}.")
        result = np.asarray(data, dtype=float)
        measured = np.isfinite(result).all(axis=1)
        if not measured.all():
            # Still being measured: process the finished lines.
            if measured.sum() < 3:
                return data
            processed = np.full(result.shape, np.nan)
            processed[measured] = self._display_data(result[measured])
            return processed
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
            log.exception("Image processing failed")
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
        log.error("%s failed: %s", self._measurement_label, message)
        if self._closing:
            return
        if self._measurement_is_fourier and self.live_scan_window is not None:
            self.live_scan_window.finish("Failed")
        self.status_field_3.setText("")
        self.status_field_4.setText(f"{self._measurement_label} failed")
        QMessageBox.critical(self, f"{self._measurement_label} failed", message)

    @Slot()
    def _single_measurement_finished(self):
        self._measurement_thread.wait()
        self._measurement_thread = None
        self._measurement_worker = None
        self._set_acquisition_enabled(self.get_image_button, True)
        self.parameter_panel.scan_start_button.setEnabled(True)
        self.parameter_panel.reference_start_button.setEnabled(True)
        self._set_acquisition_enabled(self.start_sequence_button, True)
        self.connect_action.setEnabled(not self.connected)
        self.disconnect_action.setEnabled(self.connected)

    def connect_requested(self):
        if self.connected:
            self.status_field_4.setText("Already connected")
            return
        if self._connection_thread is not None:
            self.status_field_4.setText("Connection in progress")
            return

        log.info("Connecting to %s", HOST)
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
        self._connection_worker.finished.connect(self._connection_thread.quit, Qt.DirectConnection)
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
        if self._closing:
            return
        self.handler = handler
        self.context = context
        self.nea = nea
        self.approach_sample = approach_sample
        self.depart_sample = depart_sample
        self.connected = True
        log.info("Connected to %s", HOST)
        self.connection_status.setText("Connected")
        self.status_field_4.setText(f"Connected to {HOST}")
        self.disconnect_action.setEnabled(True)
        self._start_tip_monitor(context)

    def _start_tip_monitor(self, context):
        """Follow the tip state and position live while connected."""
        self._stop_tip_monitor()
        self._tip_monitor = TipStateMonitor(context, self.tip_state_changed.emit).start()
        self._tip_position_monitor = TipPositionMonitor(
            context, self.tip_position_changed.emit
        ).start()

    def _stop_tip_monitor(self):
        for monitor in (self._tip_monitor, self._tip_position_monitor):
            if monitor is not None:
                monitor.stop()
        self._tip_monitor = self._tip_position_monitor = None

    @Slot(object)
    def _show_tip_state(self, state, simulated=False):
        """Show the tip state (TIP_* or None when unknown) in the status bar."""
        self.tip_state = state
        if state not in TIP_STATE_DISPLAY:
            self.tip_status.setText("Tip: \u2014")
            return
        text, color = TIP_STATE_DISPLAY[state]
        suffix = " (simulated)" if simulated else ""
        self.tip_status.setText(f'<span style="color:{color}">\u25cf</span> {text}{suffix}')

    @Slot(str)
    def _connection_failed(self, message):
        if self._closing:
            return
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

        self._tip_left_in_contact = self.tip_state == TIP_IN_CONTACT
        log.info(
            "Disconnecting from %s%s", HOST,
            ", the tip stays in contact" if self._tip_left_in_contact else "",
        )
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
        self._disconnect_worker.finished.connect(self._disconnect_thread.quit, Qt.DirectConnection)
        self._disconnect_worker.finished.connect(self._disconnect_worker.deleteLater)
        self._disconnect_thread.finished.connect(self._disconnect_thread.deleteLater)
        self._disconnect_thread.finished.connect(self._disconnect_finished)
        self._disconnect_thread.start()

    @Slot()
    def _disconnect_succeeded(self):
        log.info("Disconnected from %s", HOST)
        self._clear_connection_state()
        self.connection_status.setText("Disconnected")
        # Disconnecting does not retract the tip.
        self.status_field_4.setText(
            "Disconnected, tip still in contact" if self._tip_left_in_contact else "Disconnected"
        )

    @Slot(str)
    def _disconnect_failed(self, message):
        if self._closing:
            return
        QMessageBox.warning(self, "Disconnect warning", message)

    @Slot()
    def _disconnect_finished(self):
        self._disconnect_thread = None
        self._disconnect_worker = None
        self.connect_action.setEnabled(not self.connected)
        self.disconnect_action.setEnabled(self.connected)

    def _clear_connection_state(self):
        self._stop_tip_monitor()
        self._show_tip_state(None)
        self.handler = None
        self.context = None
        self.nea = None
        self.approach_sample = None
        self.depart_sample = None
        self.connected = False

    def save_parameters(self):
        self.status_field_4.setText("Parameters saved")

    def start_sequence(self):
        """Start Sequence: the step scan on the Step Scan tab, the rapid scan
        on the Rapid Scan tab; while one runs, Stop Sequence."""
        if self._running_sequence is not None:
            self.stop_sequence()
            return
        if self._simulation_busy:
            self.status_field_4.setText("Measurement in progress")
            return
        if self.parameter_panel.active_tab_name() == STEP_SCAN_TAB:
            self.start_step_scan_sequence()
        else:
            self.start_rapid_scan_sequence()

    def sequence_running(self):
        """True while a step scan or rapid scan runs."""
        return self._running_sequence is not None

    def step_scan_running(self):
        return self._running_sequence == "step"

    def rapid_scan_running(self):
        return self._running_sequence == "rapid"

    def start_step_scan_sequence(self):
        """Start the drift-corrected step-scan sequence of the Step Scan tab
        (run_driftCorrectedStepscan in DriftCorrectedStepscan.ipynb).

        The mirror positions come from the step-scan fields, the image
        settings only from the drift reference area: without one, an error
        is shown and nothing starts. Without an instrument, the sequence runs
        on a recorded image, centred there, with a simulated sample drift.
        """
        label = "Step-scan sequence"
        if self._disconnect_thread is not None:
            self.status_field_4.setText("Disconnect in progress")
            return
        if self._measurement_thread is not None or self._simulation_busy:
            self.status_field_4.setText("Measurement in progress")
            return
        panel = self.parameter_panel
        try:
            positions, _ = panel.step_scan_positions()
        except ValueError as error:
            self.status_field_4.setText("Invalid step-scan sequence")
            QMessageBox.warning(self, label, str(error))
            return
        try:
            parameters = panel.step_scan_image_parameters()
        except NoReferenceAreaError as error:
            self.status_field_4.setText("Select a drift reference area")
            QMessageBox.critical(self, label, str(error))
            return
        if self.connected:
            if not self._tip_in_contact(label):
                return
            scanner = MicroscopeStepScanner(self.handler, self.context, parameters)
            purge_seconds = parameters.purge_delay * 60.0
        else:
            label += " (simulated)"
            try:
                center = parameters.scanner_position_x, parameters.scanner_position_y
                data, parameters = read_simulated_overview(SIMULATED_OVERVIEW_FILE, parameters)
                # The recorded image keeps its size and pixels, centred where
                # the sequence would measure.
                parameters = replace(
                    parameters, scanner_position_x=center[0], scanner_position_y=center[1]
                )
                scanner = SimulatedStepScanner(
                    data, parameters, scan_seconds=self.simulated_step_scan_ms / 1000.0
                )
            except Exception as error:
                log.warning("Recorded data could not be loaded", exc_info=True)
                self.status_field_4.setText("Simulated step scan failed")
                QMessageBox.warning(self, label, f"Could not load simulated image: {error}")
                return
            purge_seconds = 0.0

        worker = StepScanSequenceWorker(
            parameters, positions, scanner, purge_seconds=purge_seconds
        )
        log.info(
            "%s started: %d images, mirror %.3f to %.3f um, purge %.0f s; image %s",
            label, worker.sequence.total, positions[0], positions[-1], purge_seconds, parameters,
        )
        self._measurement_label = label
        self._measurement_is_fourier = False
        self._measurement_parameters = parameters
        self.step_scan_sequence = worker.sequence
        self._step_scan_first_image = True
        panel.clear_sequence_drift()
        self.status_field_2.setText(f"{worker.sequence.total} images")
        worker.purging.connect(self._step_scan_purging)
        worker.image_partial.connect(self._step_scan_image_partial)
        self._start_sequence_worker(
            "step", worker, self._step_scan_image_started, self._step_scan_image_measured,
            self._step_scan_completed, self._step_scan_stopped,
        )

    def start_rapid_scan_sequence(self):
        """Start the rapid scan of the Rapid Scan tab: a spectrum at every
        listed point, in list order.

        With drift correction the points are measured Repeats times (one
        pass over all points after another), and the drift reference area is
        measured first and again after every Reference-after points; the
        drift since the previous reference moves every later point (see
        rapid_scan_sequence). Without it every point is measured once.
        Without an instrument the spectra are a recorded one and the drift
        reference a recorded image with a simulated sample drift.
        """
        label = "Rapid scan"
        if self._disconnect_thread is not None:
            self.status_field_4.setText("Disconnect in progress")
            return
        if self._measurement_thread is not None or self._simulation_busy:
            self.status_field_4.setText("Measurement in progress")
            return
        panel = self.parameter_panel
        preview = self.image_preview
        sources = preview.point_sources()
        if not sources:
            self.status_field_4.setText("No measurement points")
            QMessageBox.warning(
                self, label,
                "Add measurement points first: draw points, lines or areas on the image "
                "with the overlay tools.",
            )
            return
        drift_corrected = panel.rapid_drift_enabled.isChecked()
        reference = None
        if drift_corrected:
            try:
                reference = panel.drift_reference_scan_parameters()
            except NoReferenceAreaError as error:
                self.status_field_4.setText("Select a drift reference area")
                QMessageBox.critical(self, label, str(error))
                return
        rapid = panel.rapid_scan_parameters()
        point_seconds = rapid_point_seconds(
            rapid["spectral_pixels"], rapid["averaging"], rapid["integration_time"]
        )
        reference_scanner = None
        alignment = reference
        if self.connected:
            if not self._tip_in_contact(label):
                return
            point_scanner = MicroscopeRapidScanner(
                self.handler, self.context, rapid, rotation=panel.current_parameters().rotation
            )
            if drift_corrected:
                reference_scanner = MicroscopeStepScanner(self.handler, self.context, reference)
        else:
            label += " (simulated)"
            try:
                spectrum = read_simulated_spectrum(SIMULATED_SPECTRUM_FILE)
                point_scanner = SimulatedRapidScanner(
                    spectrum, scan_seconds=self.simulated_rapid_point_ms / 1000.0,
                    runs=rapid["averaging"],
                    interferogram_of=simulated_interferograms(spectrum["spectra"], rapid),
                )
                if drift_corrected:
                    data, recorded = read_simulated_overview(SIMULATED_OVERVIEW_FILE, reference)
                    # The recorded image keeps its size and pixels, centred
                    # on the reference area.
                    alignment = replace(
                        recorded,
                        scanner_position_x=reference.scanner_position_x,
                        scanner_position_y=reference.scanner_position_y,
                    )
                    reference_scanner = SimulatedStepScanner(
                        data, alignment, scan_seconds=self.simulated_step_scan_ms / 1000.0
                    )
            except Exception as error:
                log.warning("Recorded data could not be loaded", exc_info=True)
                self.status_field_4.setText("Simulated rapid scan failed")
                QMessageBox.warning(self, label, f"Could not load simulated data: {error}")
                return
        records = preview.overlay_point_records()
        self._rapid_sources = {}
        points = []
        for (overlay, index), (x, y, name) in zip(sources, records):
            key = (id(overlay), index)
            self._rapid_sources[key] = (overlay, index)
            points.append(RapidPoint(key=key, name=name, x=x, y=y))
        try:
            sequence = DriftCorrectedRapidScan(
                points, point_scanner,
                repeats=panel.number_of_repeats.value(),
                reference_after=panel.reference_after_points.value() if drift_corrected else None,
                reference_parameters=alignment,
                measure_reference=reference_scanner,
                drift_channel=panel.drift_reference_image.currentText() or DRIFT_CHANNEL,
                point_seconds=point_seconds,
                reference_seconds=estimated_duration(
                    1, alignment.pixel_area_x, alignment.pixel_area_y, alignment.integration_time
                ) if drift_corrected else 0.0,
            )
        except ValueError as error:
            self.status_field_4.setText("Invalid rapid scan")
            QMessageBox.warning(self, label, str(error))
            return

        # The listed points are measured afresh: earlier spectra are dropped.
        self.rapid_point_repeats = {key: [] for key in self._rapid_sources}
        self.rapid_missing_spectra = 0
        self.rapid_spectrum_problem = ""
        self.status_field_4.setToolTip("")
        self._rapid_measuring = None
        for overlay, index in sources:
            overlay.get("spectra", {}).pop(index, None)
            overlay.setdefault("status", {})[index] = POINT_PENDING
        preview.update()
        preview.point_statuses_changed.emit(preview.point_statuses())
        preview.clear_reference_image()
        panel.clear_rapid_drift()
        # The points stay where they are while they are measured.
        preview.set_active_tool(None)
        preview.set_overlay_editing_enabled(False)

        worker = RapidScanSequenceWorker(sequence, point_scanner, reference_scanner)
        log.info(
            "%s started: %d points, %d spectra, %d drift references; spectrum settings %s",
            label, len(points), sequence.point_measurements,
            sequence.total - sequence.point_measurements, rapid,
        )
        if drift_corrected:
            log.info("%s drift reference: %s", label, alignment)
        self.rapid_scan_sequence = sequence
        self._measurement_label = label
        self._measurement_is_fourier = True
        references = sequence.total - sequence.point_measurements
        self.status_field_2.setText(
            f"{sequence.point_measurements} spectra"
            + (f" \u00b7 {references} drift references" if references else "")
        )
        preview.points_changed.connect(self._rapid_points_changed)
        worker.step_partial.connect(self._rapid_step_partial)
        self._live_scan_runs, self._live_scan_number = rapid["averaging"], 0
        self._open_live_scan(rapid, scans=sequence.point_measurements, extra={
            "Points": f"{len(points)}"
            + (f", measured {sequence.repeats} times" if sequence.repeats > 1 else ""),
            "Drift correction": (
                f"every {panel.reference_after_points.value()} spectra" if drift_corrected else "off"
            ),
        })
        worker.step_interferogram.connect(self._rapid_step_interferogram)
        worker.scan_progress.connect(self.live_scan_window.set_scan_progress)
        worker.progress.connect(self.live_scan_window.set_total_progress)
        self._start_sequence_worker(
            "rapid", worker, self._rapid_step_started, self._rapid_step_measured,
            self._rapid_scan_completed, self._rapid_scan_stopped,
        )

    def _start_sequence_worker(self, kind, worker, started, measured, completed, stopped):
        """Run a sequence worker in _measurement_thread; while it runs only
        Stop Sequence is available."""
        self._running_sequence = kind
        self._set_sequence_controls(True)
        self.status_field_3.setText("Starting\u2026")
        self.status_field_4.setText(f"{self._measurement_label} running")

        thread = QThread(self)
        worker.moveToThread(thread)
        thread.started.connect(worker.run)
        worker.step_started.connect(started)
        worker.step_measured.connect(measured)
        worker.progress.connect(self._show_measurement_progress)
        worker.completed.connect(completed)
        worker.stopped.connect(stopped)
        worker.failed.connect(self._sequence_failed)
        # Direct, so that the thread also ends while the window waits for it
        # on close.
        worker.finished.connect(thread.quit, Qt.DirectConnection)
        worker.finished.connect(worker.deleteLater)
        thread.finished.connect(self._sequence_finished)
        thread.finished.connect(thread.deleteLater)
        self._measurement_thread = thread
        self._measurement_worker = worker
        thread.start()

    def stop_sequence(self):
        """Cancel the running measurement and end the sequence."""
        worker = self._measurement_worker
        if self._running_sequence is None or worker is None or worker.stop_requested():
            return
        log.info("Stopping %s", self._measurement_label)
        worker.request_stop()
        self._set_acquisition_enabled(self.start_sequence_button, False)
        self.start_sequence_button.setText("Stopping\u2026")
        self.status_field_4.setText(f"Stopping {self._measurement_label}\u2026")

    stop_step_scan = stop_sequence

    def _set_sequence_controls(self, running):
        """While a sequence runs, only Stop Sequence is available."""
        for control in (
            self.parameter_panel.scan_start_button,
            self.parameter_panel.reference_start_button,
        ):
            control.setEnabled(not running)
        self._set_acquisition_enabled(self.get_image_button, not running)
        self.connect_action.setEnabled(not running and not self.connected)
        self.disconnect_action.setEnabled(not running and self.connected)
        self._set_acquisition_enabled(self.start_sequence_button, True)
        self.start_sequence_button.setText("Stop Sequence" if running else "Start Sequence")
        self.start_sequence_button.setIcon(self._material_icon("stop" if running else "play"))

    @Slot(str)
    def _sequence_failed(self, message):
        log.error("%s failed: %s", self._measurement_label, message)
        if self._closing:
            return
        if self._running_sequence == "rapid":
            self.live_scan_window.finish("Failed")
        self.status_field_3.setText("")
        self.status_field_4.setText(f"{self._measurement_label} failed")
        QMessageBox.critical(self, f"{self._measurement_label} failed", message)

    @Slot()
    def _sequence_finished(self):
        if self._measurement_thread is not None:
            self._measurement_thread.wait()
        kind = self._running_sequence
        self._measurement_thread = None
        self._measurement_worker = None
        self._running_sequence = None
        if kind == "rapid":
            self._end_rapid_scan()
        self._set_sequence_controls(False)

    _step_scan_finished = _sequence_finished

    @Slot(float)
    def _step_scan_purging(self, remaining_seconds):
        self.status_field_3.setText(f"Purging \u00b7 {format_duration(remaining_seconds)} left")

    @Slot(object)
    def _step_scan_image_started(self, image):
        which = "Drift reference" if image.index == 0 else f"Image {image.index}/{image.total - 1}"
        self.status_field_2.setText(f"{which} \u00b7 {image.mirror_position:.3f} \u00b5m")
        if image.drift is not None:
            self.status_field_4.setText(
                f"Drift {image.drift[0]:+.3f}, {image.drift[1]:+.3f} \u00b5m"
            )
            self.parameter_panel.add_sequence_drift(image.index, image.drift)

    @Slot(object, object)
    def _step_scan_image_measured(self, image, data):
        parameters = replace(
            self._measurement_parameters,
            scanner_position_x=image.center_x,
            scanner_position_y=image.center_y,
            mirror_position=image.mirror_position,
            name=image.name,
        )
        try:
            # Keep the user's zoom after the first image.
            self._show_image_channels(data, parameters, reset_view=self._step_scan_first_image)
        except Exception as error:
            # Not modal: the sequence goes on.
            log.warning("Showing image %s failed", image.name, exc_info=True)
            self.status_field_4.setText(f"Preview failed: {error}")
        self._step_scan_first_image = False

    @Slot(object, object)
    def _step_scan_image_partial(self, image, data):
        """Show an image of the step scan while it is measured."""
        if self._can_show_partial(data):
            self._step_scan_image_measured(image, data)

    @Slot(object, float)
    def _step_scan_completed(self, sequence, elapsed_seconds):
        log.info(
            "%s complete: %d images in %.1f s",
            self._measurement_label, sequence.measured, elapsed_seconds,
        )
        self.status_field_3.setText(f"Done in {format_duration(round(elapsed_seconds))}")
        self.status_field_4.setText(
            f"{self._measurement_label} complete: {sequence.measured} images"
        )

    @Slot(object)
    def _step_scan_stopped(self, sequence):
        log.info(
            "%s stopped after %d/%d images",
            self._measurement_label, sequence.measured, sequence.total,
        )
        self.status_field_3.setText("")
        self.status_field_4.setText(
            f"{self._measurement_label} stopped after {sequence.measured}/{sequence.total} images"
        )

    def _rapid_point_source(self, step):
        """(overlay, index) of the point a rapid-scan step measures, or None
        if it is no longer listed."""
        source = self._rapid_sources.get(step.point.key)
        if source is None:
            return None
        overlay, index = source
        if not any(overlay is known for known in self.image_preview.overlays):
            return None
        return source

    @Slot(object)
    def _rapid_points_changed(self, _records):
        """Points deleted during the rapid scan are left out."""
        listed = {(id(overlay), index) for overlay, index in self.image_preview.point_sources()}
        worker = self._measurement_worker
        if isinstance(worker, RapidScanSequenceWorker):
            worker.skip_points([key for key in self._rapid_sources if key not in listed])

    @Slot(object)
    def _rapid_step_started(self, step):
        preview = self.image_preview
        if self._tip_position_monitor is None:
            # Offline; else the marker follows the real tip.
            preview.set_tip_position(step.x, step.y)
        if step.kind != POINT:
            self.status_field_2.setText(
                f"Drift reference {step.reference} \u00b7 x {step.x:.3f}, y {step.y:.3f} \u00b5m"
            )
            self.live_scan_window.set_state(f"Drift reference {step.reference}")
            return
        source = self._rapid_point_source(step)
        if source is not None and preview.set_point_state(*source, POINT_MEASURING):
            self._rapid_measuring = step.point.key
        self.status_field_2.setText(self._rapid_step_text(step))
        sequence = self.rapid_scan_sequence
        self._live_scan_number += 1
        self.live_scan_window.start_scan(
            step.point.name, self._live_scan_runs, self._live_scan_number, sequence.point_measurements,
            f"x {step.x:.3f}, y {step.y:.3f} \u00b5m",
        )

    def _rapid_step_text(self, step):
        repeats = self.rapid_scan_sequence.repeats if self.rapid_scan_sequence else 1
        passes = f" \u00b7 pass {step.repeat}/{repeats}" if repeats > 1 else ""
        return f"Measuring: {step.point.name}{passes}"

    @Slot(object, object, int, int, bool)
    def _rapid_step_interferogram(self, step, data, run, total, finished):
        self.live_scan_window.show_interferogram(data, run, total, finished)

    @Slot(object, object, int, int)
    def _rapid_step_partial(self, step, spectra, done, total):
        """Show a point's spectrum after each averaging run. The point keeps
        only the finished measurement."""
        if self._rapid_measuring != step.point.key:
            return
        self._plot_partial_spectrum(step.point.name, spectra, done, total)
        self.live_scan_window.show_spectrum(spectra, done, total)
        self.status_field_2.setText(f"{self._rapid_step_text(step)} \u00b7 run {done}/{total} done")

    @Slot(object, object)
    def _rapid_step_measured(self, step, data):
        sequence = self.rapid_scan_sequence
        if step.kind != POINT:
            self._show_drift_reference(step, data)
            if step.drift is not None:
                self.parameter_panel.add_rapid_drift(step.reference, step.drift)
                self.status_field_4.setText(
                    f"Drift {step.drift[0]:+.3f}, {step.drift[1]:+.3f} \u00b5m \u00b7 "
                    f"correction {step.correction[0]:+.3f}, {step.correction[1]:+.3f} \u00b5m"
                )
            return
        self._rapid_measuring = None
        spectrum, problem = fourier_result_channels(data)
        self.live_scan_window.scan_measured(spectrum)
        if problem:
            self.rapid_missing_spectra += 1
            self.rapid_spectrum_problem = problem
            self._show_missing_spectrum(f"{step.name}: spectrum missing", problem)
        repeats = self.rapid_point_repeats.setdefault(step.point.key, [])
        source = self._rapid_point_source(step)
        if not spectrum:
            if source is not None:
                self.image_preview.set_point_state(
                    *source, POINT_MEASURED if repeats else POINT_PENDING
                )
            return
        repeats.append(spectrum)
        # The point shows the average of its spectra so far.
        average = average_spectra(repeats)
        if source is not None and self.image_preview.set_point_state(*source, POINT_MEASURED, average):
            self.parameter_panel.set_point_marker_colors({})
            self.image_preview.set_highlight_colors({})
            self._plot_spectra([(step.point.name, average, None)])
        if sequence is not None:
            self.status_field_4.setText(
                f"{self._measurement_label}: {sequence.measured_points}/"
                f"{sequence.point_measurements} spectra"
            )

    def _show_drift_reference(self, step, data):
        """Show a measured drift reference in the reference rectangle."""
        sequence = self.rapid_scan_sequence
        channel = sequence.drift_channel if sequence is not None else DRIFT_CHANNEL
        if not hasattr(data, "get") or data.get(channel) is None:
            return
        area = self.reference_area_parameters
        try:
            self.image_preview.set_reference_image(data[channel], channel, area)
        except Exception as error:
            # Not modal: the scan goes on.
            log.warning("Showing drift reference %s failed", step.name, exc_info=True)
            self.status_field_4.setText(f"Drift reference preview failed: {error}")

    @Slot(object, float)
    def _rapid_scan_completed(self, sequence, elapsed_seconds):
        log.info(
            "%s complete: %d spectra (%d missing) in %.1f s, drift correction %+.4f, %+.4f um",
            self._measurement_label, sequence.measured_points, self.rapid_missing_spectra,
            elapsed_seconds, *sequence.correction,
        )
        self._show_rapid_scan_summary(sequence)
        self.status_field_3.setText(f"Done in {format_duration(round(elapsed_seconds))}")
        missing = self.rapid_missing_spectra
        self.live_scan_window.finish(
            f"Complete, {missing} of {sequence.measured_points} spectra missing" if missing else "Complete"
        )
        if missing:
            self._show_missing_spectrum(
                f"{self._measurement_label}: {missing} of {sequence.measured_points} spectra missing",
                self.rapid_spectrum_problem,
            )
            return
        self.status_field_4.setText(
            f"{self._measurement_label} complete: {sequence.measured_points} spectra"
        )

    @Slot(object)
    def _rapid_scan_stopped(self, sequence):
        log.info(
            "%s stopped after %d/%d spectra",
            self._measurement_label, sequence.measured_points, sequence.point_measurements,
        )
        self.live_scan_window.finish("Stopped")
        self._show_rapid_scan_summary(sequence)
        self.status_field_3.setText("")
        self.status_field_4.setText(
            f"{self._measurement_label} stopped after {sequence.measured_points}/"
            f"{sequence.point_measurements} spectra"
        )

    def _show_rapid_scan_summary(self, sequence):
        """After the rapid scan: the total drift correction, or the points."""
        if sequence.drift_corrected:
            x, y = sequence.correction
            self.status_field_2.setText(f"Drift correction {x:+.3f}, {y:+.3f} \u00b5m")
        else:
            count = len({step.point.key for step in sequence.steps if step.point is not None})
            self.status_field_2.setText(f"Measured: {count} point{'' if count == 1 else 's'}")

    def _end_rapid_scan(self):
        """After the rapid scan: a point left measuring goes back to its
        last state, and the points can be edited again."""
        try:
            self.image_preview.points_changed.disconnect(self._rapid_points_changed)
        except (RuntimeError, TypeError):
            pass
        key, self._rapid_measuring = self._rapid_measuring, None
        source = self._rapid_sources.get(key)
        if source is not None:
            measured = bool(self.rapid_point_repeats.get(key))
            self.image_preview.set_point_state(*source, POINT_MEASURED if measured else POINT_PENDING)
        self._update_overlay_tools_state(self.parameter_panel.active_tab_name())

def main():
    if not app_logging.is_set_up():
        app_logging.setup_logging()
    app = QApplication.instance() or QApplication(sys.argv)
    window = StepScanGui()
    window.show()
    startup_splash.close_splash()
    if PYSNOM_PROBLEM is not None:
        message = f"No leveling, normalization, phase rotation or file loading: {PYSNOM_PROBLEM}"
        log.warning(message)
        window.status_field_4.setText(message)
    code = app.exec()
    log.info("SnowDrift closed (exit code %s)", code)
    return code


if __name__ == "__main__":
    sys.exit(main())
