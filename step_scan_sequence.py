"""Drift-corrected step-scan sequence (run_driftCorrectedStepscan in
Scripts/DriftCorrectedStepscan.ipynb).

A step scan records one white-light image per interferometer mirror
position. Between the images the sample drifts, so every image is compared
with the first one (phase correlation of the drift channel) and the next
image is recentred on the drifted sample.

Nothing here depends on Qt: the GUI runs DriftCorrectedStepScan.run() in a
worker thread with a scanner, either the microscope (MicroscopeStepScanner)
or, offline, SimulatedStepScanner.
"""

import logging
import math
from contextlib import nullcontext
from dataclasses import dataclass
from datetime import datetime
from threading import Event

import numpy as np

log = logging.getLogger(__name__)

# Channel compared between images to measure the drift.
DRIFT_CHANNEL = "M1A"
# Sub-pixel precision of the drift measurement (1/100 pixel).
DRIFT_UPSAMPLE_FACTOR = 100
# Direction of the scan rotation on the stage: +1 if a positive rotation
# turns the image axes counter-clockwise (mathematical sense), -1 if
# clockwise. Not yet verified on the instrument: if the drift correction
# runs away from the sample on rotated images, flip the sign.
ROTATION_DIRECTION = 1


def image_to_stage(vector, rotation):
    """A vector (x, y) along the image axes (columns, rows) of a scan
    rotated by `rotation` degrees, in stage coordinates."""
    angle = math.radians(ROTATION_DIRECTION * rotation)
    cos, sin = math.cos(angle), math.sin(angle)
    x, y = vector
    return (cos * x - sin * y, sin * x + cos * y)


def stage_to_image(vector, rotation):
    """A stage vector (x, y) along the image axes of a scan rotated by
    `rotation` degrees (the inverse of image_to_stage)."""
    return image_to_stage(vector, -rotation)


class StepScanStopped(Exception):
    """The sequence was stopped by the user."""


def step_scan_positions(ifg_start, ifg_end, steps, restart_from, restart_end):
    """Mirror positions (um) of a step-scan sequence and the step between them.

    The full interferogram has `steps` equally spaced positions from the IFG
    start to the IFG end position (my_linspace(high, low, numscans) in the
    notebook). The sequence measures the positions of that grid from
    `restart_from` to `restart_end`, so every step is the same and a
    restarted sequence measures the same positions as the full one.
    Restart ends between grid positions are moved inward to the nearest
    grid position (a restart range may also extend the grid beyond the IFG
    range). Restarting from the IFG start to the IFG end measures the full
    interferogram.
    """
    steps = int(steps)
    if steps < 2:
        raise ValueError("Number of steps must be at least 2.")
    if ifg_start == ifg_end:
        raise ValueError("IFG start and end positions must differ.")
    step = (ifg_end - ifg_start) / (steps - 1)
    # Grid indices of the restart ends: position = ifg_start + index * step.
    first_index = (restart_from - ifg_start) / step
    last_index = (restart_end - ifg_start) / step
    if first_index > last_index + _GRID_TOLERANCE:
        raise ValueError(
            "The restart range must run in the same direction as the IFG range "
            f"(from {ifg_start:g} toward {ifg_end:g} um)."
        )
    # Tolerance, so that an end on the grid is not lost through rounding,
    # e.g. 799.9999999 steps.
    first = math.ceil(first_index - _GRID_TOLERANCE)
    last = math.floor(last_index + _GRID_TOLERANCE)
    if first > last:
        raise ValueError(
            f"No IFG position between {restart_from:g} and {restart_end:g} um "
            f"(step {abs(step):.4g} um)."
        )
    positions = [_grid_position(ifg_start, ifg_end, steps, step, index) for index in range(first, last + 1)]
    return positions, step


# Fraction of a step within which a restart end counts as on the grid.
_GRID_TOLERANCE = 1e-6


def _grid_position(ifg_start, ifg_end, steps, step, index):
    """Position `index` of the IFG grid; its ends exactly."""
    if index == 0:
        return float(ifg_start)
    if index == steps - 1:
        return float(ifg_end)
    return ifg_start + index * step


# Mirror positions are in um; spectra in cm^-1.
UM_PER_CM = 1e4


def spectral_resolution(ifg_start, ifg_end):
    """Spectral resolution (cm^-1) of an interferogram from `ifg_start` to
    `ifg_end` (um): 1 / (2 * |ifg_start - ifg_end|)."""
    length_cm = abs(ifg_start - ifg_end) / UM_PER_CM
    if length_cm == 0:
        raise ValueError("IFG start and end positions must differ.")
    return 1.0 / (2.0 * length_cm)


def spectral_bandwidth(step):
    """Spectral bandwidth (cm^-1) of an interferogram sampled every `step`
    um: 1 / (2 * step) / 2, i.e. 1 / (4 * step)."""
    step_cm = abs(step) / UM_PER_CM
    if step_cm == 0:
        raise ValueError("The step must not be zero.")
    return 1.0 / (2.0 * step_cm) / 2.0


def estimated_duration(images, pixels_x, pixels_y, integration_time_ms, purge_minutes=0.0):
    """Estimated time (s) of a sequence of `images` images: their pixels
    times the integration time per pixel, twice as every line is scanned
    back and forth, plus the purge delay. Scanner overhead (line
    turnarounds, moves between images) is not included."""
    per_image = 2 * pixels_x * pixels_y * integration_time_ms / 1000.0
    return images * per_image + purge_minutes * 60.0


def measure_drift(reference, image, parameters, upsample_factor=DRIFT_UPSAMPLE_FACTOR):
    """Drift (x, y) in um of `image` relative to `reference`, and the
    alignment error, by phase correlation (align_phase_correlation_skimage).

    The drift is the shift that registers `image` onto `reference`: a sample
    that moved by +d appears in the image shifted by +d, which gives a drift
    of -d. It is measured along the image axes and turned into stage
    coordinates by the scan rotation (`parameters.rotation`, degrees), so
    that moving the scan centre against it follows the sample also on
    rotated images.
    """
    from skimage.registration import phase_cross_correlation

    reference = np.asarray(reference, dtype=float)
    image = np.asarray(image, dtype=float)
    if reference.ndim != 2 or reference.shape != image.shape:
        raise ValueError(
            f"Drift images must be 2D and of equal size, got {reference.shape} and {image.shape}."
        )
    shift, error, _ = phase_cross_correlation(reference, image, upsample_factor=upsample_factor)
    rows, columns = image.shape
    pixel_x = parameters.scan_area_x / columns
    pixel_y = parameters.scan_area_y / rows
    along_image = (float(shift[1]) * pixel_x, float(shift[0]) * pixel_y)
    return image_to_stage(along_image, parameters.rotation), float(error)


@dataclass
class StepScanImage:
    """One image of the sequence; index 0 is the initial drift reference."""
    index: int
    total: int
    mirror_position: float
    center_x: float
    center_y: float
    name: str
    # Drift measured before this image and its alignment error (None for
    # the drift reference).
    drift: tuple = None
    error: float = None


class DriftCorrectedStepScan:
    """The step-scan loop of run_driftCorrectedStepscan.

    `parameters` gives the image (scanner position, scan area, pixels,
    integration time, rotation, name); `positions` the mirror positions.
    `scan(image)` measures one StepScanImage and returns its channels.

    First an image at the first position is measured as drift reference.
    Then, for every position, the drift of the last image against the
    reference is measured, the image centre moves against it, and the next
    image is measured there. The drifts, image centres and start times are
    kept in `drifts`, `errors`, `center_positions` and `start_times` like
    the notebook returns them.
    """

    def __init__(self, parameters, positions, scan, *, align=measure_drift, drift_channel=DRIFT_CHANNEL):
        if not positions:
            raise ValueError("The sequence has no mirror positions.")
        self.parameters = parameters
        self.positions = list(positions)
        self.scan = scan
        self.align = align
        self.drift_channel = drift_channel
        self.drifts = []
        self.errors = []
        self.center_positions = [(parameters.scanner_position_x, parameters.scanner_position_y)]
        self.start_times = []
        self.images = []

    @property
    def total(self):
        """Number of images: the drift reference and one per position."""
        return len(self.positions) + 1

    @property
    def measured(self):
        return len(self.images)

    def image_name(self, index, mirror_position):
        prefix = f"{self.parameters.name}_" if self.parameters.name else ""
        return f"{prefix}StepScan_WL_{index}_{mirror_position:.3f}_um"

    def run(self, stop=None, on_started=None, on_measured=None):
        """Measure the sequence. `on_started(image)` is called before and
        `on_measured(image, data)` after every image. Setting the `stop`
        event ends the sequence before the next image (StepScanStopped).
        Errors of the scan or the drift measurement end it as well."""
        stop = stop if stop is not None else Event()
        reference = latest = None
        for index in range(self.total):
            if stop.is_set():
                raise StepScanStopped()
            mirror_position = self.positions[max(0, index - 1)]
            drift = error = None
            if index == 0:
                center_x, center_y = self.center_positions[0]
            else:
                drift, error = self.align(reference, latest, self.parameters)
                self.drifts.append(drift)
                self.errors.append(error)
                last_x, last_y = self.center_positions[-1]
                self.center_positions.append((last_x - drift[0], last_y - drift[1]))
                center_x, center_y = self.center_positions[-1]
            image = StepScanImage(
                index=index,
                total=self.total,
                mirror_position=mirror_position,
                center_x=round(center_x, 3),
                center_y=round(center_y, 3),
                name=self.image_name(index, mirror_position),
                drift=drift,
                error=error,
            )
            if index == 0:
                log.info(
                    "Step scan %d/%d: drift reference %s, mirror %.3f um, centre %.3f, %.3f um",
                    index, self.total - 1, image.name, mirror_position, image.center_x, image.center_y,
                )
            else:
                log.info(
                    "Step scan %d/%d: %s, mirror %.3f um, drift %+.4f, %+.4f um "
                    "(alignment error %s), centre %.3f, %.3f um",
                    index, self.total - 1, image.name, mirror_position, drift[0], drift[1],
                    error, image.center_x, image.center_y,
                )
            if on_started is not None:
                on_started(image)
            if index > 0:
                self.start_times.append(datetime.now())
            data = self.scan(image)
            if stop.is_set():
                raise StepScanStopped()
            if not data or self.drift_channel not in data:
                raise RuntimeError(
                    f"Image {image.name} has no {self.drift_channel} channel to measure the drift."
                )
            latest = np.asarray(data[self.drift_channel], dtype=float)
            if reference is None:
                reference = latest
            self.images.append(image)
            if on_measured is not None:
                on_measured(image, data)
        return self


class MicroscopeStepScanner:
    """Measures the images of a step scan with the microscope: a white-light
    scan at the image's mirror position and centre (CustomWhiteLightScan, as
    scan_whitelight_customclass in the notebook)."""

    def __init__(self, handler, context, parameters, progress=None):
        self.handler = handler
        self.context = context
        self.parameters = parameters
        # progress(fraction, remaining seconds) of the running scan.
        self.progress = progress
        # partial(image, data so far) while an image is measured, if set.
        self.partial = None
        self._measurement = None
        self._cancelled = Event()

    def __call__(self, image):
        from scan_control import CustomWhiteLightScan, LiveImageMonitor, ScanProgressMonitor

        if self._cancelled.is_set():
            raise StepScanStopped()
        parameters = self.parameters
        default_parameters = self.context.Logic.DefaultScanParameters.Spawn()
        measurement = CustomWhiteLightScan(
            self.handler,
            image.mirror_position,
            Name=image.name,
            PhysicalOffsetX=image.center_x,
            PhysicalOffsetY=image.center_y,
            PhysicalSizeX=parameters.scan_area_x,
            PhysicalSizeY=parameters.scan_area_y,
            TargetResolutionWidth=parameters.pixel_area_x,
            TargetResolutionHeight=parameters.pixel_area_y,
            Angle=math.radians(parameters.rotation),
            TargetMillisecondsPerPixel=parameters.integration_time,
            LaserSourceTargetWavelength=default_parameters.LaserSourceTargetWavelength,
        )
        partial = self.partial
        live = nullcontext() if partial is None else LiveImageMonitor(
            self.context, lambda data: partial(image, data)
        )
        with live, measurement as white_light:
            self._measurement = white_light
            try:
                white_light.scan()
                callback = self.progress or (lambda *_: None)
                with ScanProgressMonitor(white_light, self.context, callback):
                    white_light.wait_for_scan()
                if self._cancelled.is_set():
                    raise StepScanStopped()
                if not white_light.is_completed:
                    raise RuntimeError(f"Scan {image.name} did not complete.")
                data = white_light.data
            finally:
                self._measurement = None
        if not data:
            raise RuntimeError(f"Scan {image.name} finished, but no data was returned.")
        return data

    def cancel(self):
        """Stop: cancel the running scan, if any (called from another thread)."""
        self._cancelled.set()
        measurement = self._measurement
        if measurement is None:
            return
        try:
            measurement.cancel_scan()
        except Exception:
            log.warning("Cancelling the scan failed; it may still run", exc_info=True)


class SimulatedStepScanner:
    """Offline stand-in for the microscope.

    Every scan takes `scan_seconds` and returns a recorded image shifted by
    a simulated sample drift: a steady drift of `drift_per_scan` um per image
    plus random noise. The shift is relative to where the image is centred,
    so recentring the images on the drifted sample (the drift correction)
    keeps the sample in place.
    """

    def __init__(
        self, data, parameters, *, scan_seconds=1.0, drift_per_scan=(0.004, -0.003),
        noise=0.002, seed=0, progress=None,
    ):
        self.data = {
            name: np.asarray(values, dtype=float) for name, values in data.items()
            if np.ndim(values) == 2
        }
        if not self.data:
            raise ValueError("No image channels to simulate.")
        rows, columns = next(iter(self.data.values())).shape
        self.pixel_x = parameters.scan_area_x / columns
        self.pixel_y = parameters.scan_area_y / rows
        self.origin = (parameters.scanner_position_x, parameters.scanner_position_y)
        self.rotation = parameters.rotation
        self.scan_seconds = scan_seconds
        self.drift_per_scan = np.asarray(drift_per_scan, dtype=float)
        self.noise = noise
        self.rng = np.random.default_rng(seed)
        self.drift = np.zeros(2)
        self.progress = progress
        # partial(image, data so far) while an image is measured, if set.
        self.partial = None
        self._cancelled = Event()

    def __call__(self, image):
        from scan_control import partial_image

        data = self._drifted_data(image)
        duration = max(0.0, float(self.scan_seconds))
        elapsed = 0.0
        tick = 0.05
        next_partial = 0.2
        while elapsed < duration:
            if self._cancelled.wait(min(tick, duration - elapsed)):
                raise StepScanStopped()
            elapsed += tick
            if self.progress is not None:
                fraction = min(1.0, elapsed / duration)
                self.progress(fraction, max(0.0, duration - elapsed))
            if self.partial is not None and next_partial <= elapsed < duration:
                next_partial = elapsed + 0.2
                self.partial(image, partial_image(data, elapsed / duration))
        if self._cancelled.is_set():
            raise StepScanStopped()
        self.drift += self.drift_per_scan + self.rng.normal(0.0, self.noise, 2)
        return data

    def _drifted_data(self, image):
        from scipy.ndimage import shift

        # Where the sample appears in the image: its drift minus how far the
        # image centre moved to follow it.
        # On a rotated scan the image axes are turned against the stage.
        offset_x, offset_y = stage_to_image(
            (
                self.drift[0] - (image.center_x - self.origin[0]),
                self.drift[1] - (image.center_y - self.origin[1]),
            ),
            self.rotation,
        )
        pixels = (offset_y / self.pixel_y, offset_x / self.pixel_x)
        return {
            name: shift(values, pixels, order=1, mode="nearest")
            for name, values in self.data.items()
        }

    def cancel(self):
        self._cancelled.set()
