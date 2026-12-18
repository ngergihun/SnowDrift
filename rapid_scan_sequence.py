"""Drift-corrected rapid scan: nano-FTIR spectra at a list of points.

With drift correction, the points are measured `repeats` times (one pass
over all points after another). A drift reference image is measured before
the first point and again after every `reference_after` point measurements
(counted on across passes). Each new reference is compared with the previous
one; the sample drift between them is added to the correction, and every
later point, and the reference area itself, is measured that far from its
original position, following the sample. The two references were measured
at different positions (the later one already corrected), so the sample
drift between them is the shift between their images plus that move. Without drift correction every point is
measured once, without references.

For 10 points, 2 repeats and a reference after 3 points:
reference, P1-P3, reference, P4-P6, reference, P7-P9, reference, P10 P1 P2,
reference, ... P10. A reference with no point after it is not measured.

Nothing here depends on Qt: the GUI runs DriftCorrectedRapidScan.run() in a
worker thread with the microscope (MicroscopeRapidScanner and
MicroscopeStepScanner) or, offline, SimulatedRapidScanner.
"""

import math
from dataclasses import dataclass
from threading import Event

import numpy as np

from scan_control import interferometer_range
from step_scan_sequence import DRIFT_CHANNEL, StepScanStopped, measure_drift

POINT = "point"
REFERENCE = "reference"


@dataclass
class RapidPoint:
    """A point to measure: `key` identifies it for the caller, (x, y) is its
    position (um) on the sample as listed, before any drift correction."""
    key: object
    name: str
    x: float
    y: float


@dataclass
class RapidScanStep:
    """One measurement of the sequence: a point spectrum or a drift reference.

    (x, y) is where it is measured: the listed position minus the drift
    correction so far. A reference reports, once measured, the drift since
    the previous reference (None for the first) and the correction after it.
    """
    index: int
    total: int
    kind: str
    name: str
    x: float
    y: float
    correction: tuple
    point: RapidPoint = None
    # Pass over all points, from 1 (points only).
    repeat: int = 0
    # Number of the reference, from 0 (references only).
    reference: int = 0
    mirror_position: float = 0.0
    drift: tuple = None
    error: float = None

    # A reference is measured like a step-scan image (MicroscopeStepScanner,
    # SimulatedStepScanner), which centres it on center_x, center_y.
    @property
    def center_x(self):
        return self.x

    @property
    def center_y(self):
        return self.y


def rapid_scan_plan(point_count, repeats=1, reference_after=None):
    """The order of measurements: a list of (POINT, repeat, point index) and
    (REFERENCE, 0, None). Without `reference_after` (no drift correction)
    every point is measured once, in order, without references."""
    point_count = int(point_count)
    if point_count < 1:
        raise ValueError("Add measurement points first.")
    if reference_after is None:
        return [(POINT, 1, index) for index in range(point_count)]
    repeats, reference_after = int(repeats), int(reference_after)
    if repeats < 1:
        raise ValueError("Repeats per point must be at least 1.")
    if reference_after < 1:
        raise ValueError("Reference after must be at least 1 point.")
    measurements = point_count * repeats
    plan = [(REFERENCE, 0, None)]
    for number in range(measurements):
        plan.append((POINT, number // point_count + 1, number % point_count))
        done = number + 1
        if done % reference_after == 0 and done < measurements:
            plan.append((REFERENCE, 0, None))
    return plan


def average_spectra(spectra):
    """Average of several spectrum results ({channel: values}): every
    channel measured with the same shape in all of them is averaged; other
    channels are taken from the latest."""
    spectra = [spectrum for spectrum in spectra if spectrum]
    if not spectra:
        return None
    if len(spectra) == 1:
        return dict(spectra[0])
    average = dict(spectra[-1])
    for channel in spectra[-1]:
        try:
            values = [np.asarray(spectrum[channel], dtype=float) for spectrum in spectra]
        except (KeyError, TypeError, ValueError):
            continue
        if all(value.shape == values[0].shape for value in values):
            average[channel] = np.mean(values, axis=0)
    return average


class DriftCorrectedRapidScan:
    """The rapid-scan loop (see the module docstring).

    `measure_point(step)` returns a point's spectrum result,
    `measure_reference(step)` the channels of a reference image, of which
    `drift_channel` is compared. `reference_parameters` (scan area, pixels,
    rotation, mirror position, scanner position) place and scale the
    reference image. `point_seconds` and `reference_seconds` weight the
    progress.
    """

    def __init__(
        self, points, measure_point, *, repeats=1, reference_after=None,
        reference_parameters=None, measure_reference=None, align=measure_drift,
        drift_channel=DRIFT_CHANNEL, point_seconds=1.0, reference_seconds=1.0,
    ):
        self.points = list(points)
        self.drift_corrected = reference_after is not None
        if self.drift_corrected and (reference_parameters is None or measure_reference is None):
            raise ValueError("Drift correction needs a drift reference area.")
        self.plan = rapid_scan_plan(len(self.points), repeats, reference_after)
        self.repeats = int(repeats) if self.drift_corrected else 1
        self.measure_point = measure_point
        self.measure_reference = measure_reference
        self.reference_parameters = reference_parameters
        self.align = align
        self.drift_channel = drift_channel
        self._seconds = [
            max(0.0, float(reference_seconds if kind == REFERENCE else point_seconds))
            for kind, _, _ in self.plan
        ]
        self.correction = (0.0, 0.0)
        # Drift between consecutive references and its alignment error.
        self.drifts = []
        self.errors = []
        self.steps = []
        self.skipped = []
        self._done_seconds = 0.0
        self._current = None

    @property
    def total(self):
        return len(self.plan)

    @property
    def point_measurements(self):
        return sum(1 for kind, _, _ in self.plan if kind == POINT)

    @property
    def measured_points(self):
        return sum(1 for step in self.steps if step.kind == POINT)

    def fraction(self, current=0.0):
        """Overall progress 0..1, with the running measurement `current` done."""
        total = sum(self._seconds)
        if total <= 0:
            return 1.0 if self._current is None and self.steps else 0.0
        running = 0.0
        if self._current is not None:
            running = self._seconds[self._current] * min(max(float(current), 0.0), 1.0)
        return min(1.0, (self._done_seconds + running) / total)

    def _step(self, index, kind, repeat, point_index, references):
        dx, dy = self.correction
        if kind == POINT:
            point = self.points[point_index]
            name = point.name if self.repeats == 1 else f"{point.name}_R{repeat}"
            return RapidScanStep(
                index=index, total=self.total, kind=POINT, name=name,
                x=round(point.x - dx, 4), y=round(point.y - dy, 4),
                correction=self.correction, point=point, repeat=repeat,
            )
        area = self.reference_parameters
        return RapidScanStep(
            index=index, total=self.total, kind=REFERENCE, name=f"DriftReference_{references}",
            x=round(area.scanner_position_x - dx, 4), y=round(area.scanner_position_y - dy, 4),
            correction=self.correction, reference=references,
            mirror_position=area.mirror_position,
        )

    def run(self, stop=None, on_started=None, on_measured=None, skip=None):
        """Measure the plan. `on_started(step)` is called before and
        `on_measured(step, data)` after every measurement; `skip(point)`
        True leaves a point out (e.g. deleted meanwhile). Setting `stop`
        ends the sequence before the next measurement (StepScanStopped)."""
        stop = stop if stop is not None else Event()
        last_reference = None
        # The correction the last reference was measured with.
        last_correction = self.correction
        references = 0
        for index, (kind, repeat, point_index) in enumerate(self.plan):
            if stop.is_set():
                raise StepScanStopped()
            if kind == POINT and skip is not None and skip(self.points[point_index]):
                self.skipped.append((repeat, point_index))
                self._done_seconds += self._seconds[index]
                continue
            step = self._step(index, kind, repeat, point_index, references)
            self._current = index
            if on_started is not None:
                on_started(step)
            if kind == POINT:
                data = self.measure_point(step)
            else:
                data = self.measure_reference(step)
            if stop.is_set():
                raise StepScanStopped()
            if kind == REFERENCE:
                if not data or self.drift_channel not in data:
                    raise RuntimeError(
                        f"Drift reference {step.name} has no {self.drift_channel} channel "
                        "to measure the drift."
                    )
                image = np.asarray(data[self.drift_channel], dtype=float)
                if last_reference is not None:
                    shift, error = self.align(last_reference, image, self.reference_parameters)
                    # The image shift shows the drift left after the stage
                    # followed the sample by the correction since then.
                    drift = (
                        shift[0] + step.correction[0] - last_correction[0],
                        shift[1] + step.correction[1] - last_correction[1],
                    )
                    self.drifts.append(drift)
                    self.errors.append(error)
                    self.correction = (self.correction[0] + drift[0], self.correction[1] + drift[1])
                    step.drift, step.error = drift, error
                last_correction = step.correction
                step.correction = self.correction
                last_reference = image
                references += 1
            elif not data:
                raise RuntimeError(f"Point {step.name} returned no spectrum.")
            self._done_seconds += self._seconds[index]
            self._current = None
            self.steps.append(step)
            if on_measured is not None:
                on_measured(step, data)
        return self


def fourier_scan(handler, context, step_name, x, y, rapid, *, rotation=0.0, progress=None, started=None):
    """A nano-FTIR spectrum (Fourier scan) at (x, y) um with the rapid-scan
    settings `rapid` (interferometer_center, interferometer_distance,
    spectral_pixels, averaging, integration_time). Returns
    {"interferograms": ..., "spectra": ...}. `started(measurement)` is
    called once the scan runs, so that it can be cancelled."""
    from scan_control import ScanProgressMonitor

    default_parameters = context.Logic.DefaultScanParameters.Spawn()
    scan_module = getattr(handler, "scan", None)
    if scan_module is None:
        from nea_tools.logic import scan as scan_module
    measurement = scan_module.Fourier(
        Name=step_name,
        PhysicalOffsetX=x,
        PhysicalOffsetY=y,
        PhysicalSizeX=0,
        PhysicalSizeY=0,
        TargetResolutionWidth=1,
        TargetResolutionHeight=1,
        Angle=math.radians(rotation),
        TargetMillisecondsPerPixel=rapid["integration_time"],
        LaserSourceTargetWavelength=default_parameters.LaserSourceTargetWavelength,
        # (low, high) um: the SDK builds its Range from it.
        PhysicalRangeM=interferometer_range(
            rapid["interferometer_center"], rapid["interferometer_distance"]
        ),
        ResolutionDepth=rapid["spectral_pixels"],
        DepthRuns=rapid["averaging"],
    )
    with measurement as fourier:
        if started is not None:
            started(fourier)
        fourier.scan()
        with ScanProgressMonitor(fourier, context, progress or (lambda *_: None)):
            fourier.wait_for_scan()
        data = fourier.data
        spectra = getattr(fourier, "spectra", None)
    if not data:
        raise RuntimeError(f"Spectrum {step_name} finished, but no data was returned.")
    return {"interferograms": data, "spectra": spectra}


class MicroscopeRapidScanner:
    """Measures the point spectra of a rapid scan with the microscope."""

    def __init__(self, handler, context, rapid, rotation=0.0, progress=None):
        self.handler = handler
        self.context = context
        self.rapid = dict(rapid)
        self.rotation = rotation
        # progress(fraction, remaining seconds) of the running spectrum.
        self.progress = progress
        self._measurement = None
        self._cancelled = Event()

    def _started(self, measurement):
        self._measurement = measurement

    def __call__(self, step):
        if self._cancelled.is_set():
            raise StepScanStopped()
        try:
            result = fourier_scan(
                self.handler, self.context, step.name, step.x, step.y, self.rapid,
                rotation=self.rotation, progress=self.progress, started=self._started,
            )
        finally:
            self._measurement = None
        if self._cancelled.is_set():
            raise StepScanStopped()
        return result

    def cancel(self):
        """Stop: cancel the running spectrum, if any (from another thread)."""
        self._cancelled.set()
        measurement = self._measurement
        if measurement is None:
            return
        try:
            measurement.cancel_scan()
        except Exception:
            pass


class SimulatedRapidScanner:
    """Offline stand-in for the point spectra: every spectrum takes
    `scan_seconds` and returns the recorded `spectrum` result."""

    def __init__(self, spectrum, *, scan_seconds=1.0, progress=None):
        self.spectrum = spectrum
        self.scan_seconds = scan_seconds
        self.progress = progress
        self._cancelled = Event()

    def __call__(self, step):
        duration = max(0.0, float(self.scan_seconds))
        elapsed, tick = 0.0, 0.05
        while elapsed < duration:
            if self._cancelled.wait(min(tick, duration - elapsed)):
                raise StepScanStopped()
            elapsed += tick
            if self.progress is not None:
                self.progress(min(1.0, elapsed / duration), max(0.0, duration - elapsed))
        if self._cancelled.is_set():
            raise StepScanStopped()
        return {
            key: (dict(value) if isinstance(value, dict) else value)
            for key, value in self.spectrum.items()
        }

    def cancel(self):
        self._cancelled.set()

