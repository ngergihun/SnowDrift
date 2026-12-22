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

import logging
import math
import re
from contextlib import nullcontext
from dataclasses import dataclass
from threading import Event, Thread
from time import monotonic

import numpy as np

from scan_control import interferometer_range
from step_scan_sequence import DRIFT_CHANNEL, StepScanStopped, measure_drift

log = logging.getLogger(__name__)

POINT = "point"
REFERENCE = "reference"
# Optical signal channels of a Fourier scan: O0A, O0P, ... (harmonic, then
# amplitude or phase).
OPTICAL_CHANNEL = re.compile(r"O\dA|O\dP")
OPTICAL_CHANNELS = tuple(f"O{harmonic}{part}" for harmonic in range(5) for part in "AP")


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
                log.info("Rapid scan: point %s left out", self.points[point_index].name)
                self.skipped.append((repeat, point_index))
                self._done_seconds += self._seconds[index]
                continue
            step = self._step(index, kind, repeat, point_index, references)
            self._current = index
            log.info(
                "Rapid scan %d/%d: %s at %.4f, %.4f um (correction %+.4f, %+.4f um)",
                index + 1, self.total, step.name, step.x, step.y, *step.correction,
            )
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
                    log.info(
                        "Rapid scan: %s drift %+.4f, %+.4f um (alignment error %s), "
                        "correction now %+.4f, %+.4f um",
                        step.name, drift[0], drift[1], error, *self.correction,
                    )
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


def has_optical_channel(data):
    """Whether `data` ({channel: values}) holds any optical signal channel,
    not just axes such as Wavenumber."""
    return isinstance(data, dict) and any(OPTICAL_CHANNEL.fullmatch(str(name)) for name in data)


def _fourier_channels(preview, load):
    """({channel: values}, error) of neaSCAN's Fourier `preview`, with the
    Wavenumber axis (cm^-1). `load(channel)` is called before a channel is
    read. Channels without values are left out; without any channel, `error`
    tells the first reason.

    The spectrum is zero-padded, so its axis has the preview's number of
    points, not the scan's.
    """
    import Nea.Client.SharedDefinitions as nea
    from nea_tools.utils.array_converter import as_numpy_array

    spectra, reason = {}, ""
    for name in OPTICAL_CHANNELS:
        try:
            channel = nea.Channel.FromString(name)
            load(channel)
            values = np.array(as_numpy_array(preview.get_Item(channel)[0, 0]), dtype=float)
            if values.size:
                spectra[name] = values
        except Exception as error:
            if not reason:
                reason = f"{name}: {type(error).__name__}: {error}"
                log.warning("Spectrum channel %s could not be loaded", name, exc_info=True)
    if not spectra:
        return {}, reason
    parameters = preview.ScanParameters
    resolution = parameters.WavenumberScaling * 1e4 / (4 * 2 * parameters.PhysicalRangeM.CenterLength)
    return {"Wavenumber": np.arange(parameters.ResolutionDepth) * resolution, **spectra}, ""


def read_fourier_spectra(context, scan_id):
    """({channel: values}, error) of the finished Fourier scan `scan_id`,
    computed by neaSCAN's Fourier preview.

    Does what nea_tools.database.get_spectrum should: nea_tools 0.6.2 calls
    LoadScan with the scan id and reads Pixels, but neaSCAN 2.2 expects the
    scan parameters and gives the pixels per channel.
    """
    import Nea.Client.Processing as processing
    from nea_tools import database
    from nea_tools.utils._system_imports import NoCancellation

    source = context.Database.Preview
    source.LoadScan(database.get_scan_by_id(scan_id)).Wait()
    preview = processing.FourierPreview.CreateForFourier(source)
    return _fourier_channels(
        preview, lambda channel: preview.ForceLoading(channel, NoCancellation, None).Wait()
    )


class LiveSpectrumMonitor:
    """Reports the results of a running Fourier scan after each of its
    averaging runs, from a background thread.

    `callback(spectra, done, total)` gets the spectrum averaged over the
    `done` finished runs of `total`. The last run is not reported: the
    finished scan's spectrum follows. `interferogram(data, run, total,
    finished)` gets every run's own interferograms, not averaged: {"M": mirror
    positions (um), "O0A": values, ...} with all OPTICAL_CHANNELS. While run
    `run` is measured it gets the points so far (`finished` is False) every
    `live_interval` s, then all of them once. Either may be None. neaSCAN computes the spectra as for its
    own window: its Fourier preview of the scan being measured keeps the
    observed channels up to date, using finished runs only. (ForceLoading
    would follow the scan until it ends.)

    Enter it before the scan starts, so that the scan shown before is not
    mistaken for it. Errors end the live spectra only: they are informative
    and must never disturb the scan.
    """

    def __init__(self, context, callback, interferogram=None, interval=0.5, live_interval=0.2):
        self._context = context
        self._callback = callback
        self._interferogram = interferogram
        self._interval = interval
        self._live_interval = live_interval
        self._stop = Event()
        self._thread = None
        self._previous_scan = None
        self._scan = None
        self._preview = None
        self._observed = []
        # Finished runs seen at the last look, and those reported.
        self._seen = 0
        self._reported = 0
        # Runs whose finished interferogram was reported, and the number of
        # points (of all runs) reported.
        self._interferograms = 0
        self._points = 0

    def __enter__(self):
        try:
            self._previous_scan = self._scan_id()
        except Exception:
            log.warning("The live spectrum is not available", exc_info=True)
            return self
        self._thread = Thread(target=self._run, name="LiveSpectrumMonitor", daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc_info):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
        return False

    def _scan_id(self):
        """Id of the scan in neaSCAN's live preview, or None."""
        parameters = self._context.Microscope.Preview.ScanParameters
        return None if parameters is None else str(parameters.Uuid)

    @staticmethod
    def _on_pixels_changed(*_args):
        """Its subscription alone makes neaSCAN keep a channel up to date."""

    def _open(self, scan):
        import Nea.Client.Processing as processing
        import Nea.Client.SharedDefinitions as nea

        self._scan, self._seen, self._reported = scan, 0, 0
        self._interferograms = self._points = 0
        self._preview = processing.FourierPreview.CreateForFourier(self._context.Microscope.Preview)
        for name in OPTICAL_CHANNELS:
            pixels = self._preview.get_Item(nea.Channel.FromString(name))
            pixels.CollectionRangeChanged += self._on_pixels_changed
            self._observed.append(pixels)

    def _close(self):
        preview, self._preview = self._preview, None
        observed, self._observed = self._observed, []
        for pixels in observed:
            try:
                pixels.CollectionRangeChanged -= self._on_pixels_changed
            except Exception:
                log.debug("Could not stop observing the live spectrum", exc_info=True)
        if preview is not None:
            preview.Dispose()

    def _received(self):
        """(finished runs, points of the next run) received of every channel."""
        import Nea.Client.SharedDefinitions as nea

        source = self._context.Microscope.Preview
        received = min(
            int(source.get_Item(nea.Channel.FromString(name)).RawLoadedCount)
            for name in ("M", *OPTICAL_CHANNELS)
        )
        return divmod(received, int(source.ScanParameters.ResolutionDepth))

    def _total_runs(self):
        return int(self._context.Microscope.Preview.ScanParameters.DepthRuns)

    def _read_interferogram(self, run, points=None):
        """The interferograms of run `run` (from 0): its first `points`
        points, or all."""
        import Nea.Client.SharedDefinitions as nea
        from nea_tools.utils.array_converter import as_numpy_array

        source = self._context.Microscope.Preview
        # Unmeasured points of a run are left out by neaSCAN.
        data = {
            name: np.array(
                as_numpy_array(source.get_Item(nea.Channel.FromString(name))[0, run]), dtype=float
            )[:points]
            for name in ("M", *OPTICAL_CHANNELS)
        }
        data["M"] *= 1e6  # The mirror positions are in m.
        return data

    def _report_interferograms(self, done, points):
        """Report the interferograms of the runs finished since the last
        look, then the `points` points so far of the run after them."""
        if self._interferogram is None:
            return
        total = self._total_runs()
        try:
            while self._interferograms < done:
                run = self._interferograms
                self._interferograms = run + 1
                self._interferogram(self._read_interferogram(run), run + 1, total, True)
            if points and done < total and (done, points) != self._points:
                self._points = (done, points)
                self._interferogram(self._read_interferogram(done, points), done + 1, total, False)
        except Exception:
            log.warning("The live interferogram is not available", exc_info=True)
            self._interferogram = None

    def _follow_interferogram(self):
        """Report the interferogram so far, if the scan is still shown."""
        if self._scan is not None and self._scan_id() == self._scan:
            self._report_interferograms(*self._received())

    def read(self):
        """(spectra, done, total) if another run has finished, else None."""
        scan = self._scan_id()
        if scan is None or scan == self._previous_scan:
            return None
        if scan != self._scan:
            self._close()
            self._open(scan)
            return None
        done, points = self._received()
        total = self._total_runs()
        self._report_interferograms(done, points)
        # neaSCAN transforms a run just after receiving it: read the spectrum
        # at the next look.
        settled, self._seen = done == self._seen, done
        if self._callback is None or not settled or not self._reported < done < total:
            return None
        spectra, _ = _fourier_channels(self._preview, lambda channel: None)
        if not has_optical_channel(spectra):
            return None
        self._reported = done
        return spectra, done, total

    def _run(self):
        try:
            live = self._interferogram is not None
            pause = min(self._interval, self._live_interval) if live else self._interval
            next_read = 0.0
            while not self._stop.wait(pause):
                if monotonic() < next_read:
                    self._follow_interferogram()
                    continue
                next_read = monotonic() + self._interval
                result = self.read()
                if result is not None and not self._stop.is_set():
                    self._callback(*result)
            # The last run may have finished since the last look.
            self._follow_interferogram()
        except Exception:
            log.warning("The live spectrum is not available", exc_info=True)
        finally:
            try:
                self._close()
            except Exception:
                log.warning("Closing the live spectrum failed", exc_info=True)


def load_spectra(measurement, context):
    """(spectra, error) of a finished Fourier scan.

    The SDK's `spectra` skips every channel it cannot load without saying
    so, and then holds only the Wavenumber axis. In that case they are read
    with read_fourier_spectra. `spectra` is None if there is still no
    optical channel, and `error` then tells the reason.
    """
    try:
        spectra = getattr(measurement, "spectra", None)
        if has_optical_channel(spectra):
            return spectra, ""
        spectra, reason = read_fourier_spectra(context, measurement.uuid)
    except Exception as error:
        log.warning("The spectra of the scan could not be loaded", exc_info=True)
        return None, f"{type(error).__name__}: {error}"
    if has_optical_channel(spectra):
        return spectra, ""
    return None, reason or "the SDK returned no spectral channels"


def fourier_scan(
    handler, context, step_name, x, y, rapid, *, rotation=0.0, progress=None, started=None,
    partial=None, interferogram=None,
):
    """A nano-FTIR spectrum (Fourier scan) at (x, y) um with the rapid-scan
    settings `rapid` (interferometer_center, interferometer_distance,
    spectral_pixels, averaging, integration_time). Returns
    {"spectra": ..., "spectrum_error": ...}; without any spectral channel,
    spectra is None and spectrum_error tells why. `started(measurement)` is
    called once the scan runs, so that it can be cancelled.
    `partial(spectra, done, total)` gets the spectrum averaged so far after
    each averaging run but the last. `interferogram(data, run, total,
    finished)` gets each run's interferograms to show them, also while they
    are measured (see LiveSpectrumMonitor); the result holds none."""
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
        # No light source: the scan keeps the one active in neaSCAN.
        LaserSource=None,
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
        live = interferogram is not None or (partial is not None and rapid["averaging"] > 1)
        with LiveSpectrumMonitor(context, partial, interferogram) if live else nullcontext():
            fourier.scan()
            with ScanProgressMonitor(fourier, context, progress or (lambda *_: None)):
                fourier.wait_for_scan()
        spectra, spectrum_error = load_spectra(fourier, context)
    return {"spectra": spectra, "spectrum_error": spectrum_error}


class MicroscopeRapidScanner:
    """Measures the point spectra of a rapid scan with the microscope."""

    def __init__(self, handler, context, rapid, rotation=0.0, progress=None):
        self.handler = handler
        self.context = context
        self.rapid = dict(rapid)
        self.rotation = rotation
        # progress(fraction, remaining seconds) of the running spectrum.
        self.progress = progress
        # partial(step, spectra, done, total) after each averaging run.
        self.partial = None
        # interferogram(step, data, run, total, finished) during and after
        # each averaging run.
        self.interferogram = None
        self._measurement = None
        self._cancelled = Event()

    def _started(self, measurement):
        self._measurement = measurement

    def __call__(self, step):
        if self._cancelled.is_set():
            raise StepScanStopped()
        def for_step(callback):
            def report(*result):
                # neaSCAN fills up the unmeasured runs of a cancelled scan.
                if not self._cancelled.is_set():
                    callback(step, *result)

            return None if callback is None else report

        try:
            result = fourier_scan(
                self.handler, self.context, step.name, step.x, step.y, self.rapid,
                rotation=self.rotation, progress=self.progress, started=self._started,
                partial=for_step(self.partial), interferogram=for_step(self.interferogram),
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
            log.warning("Cancelling the spectrum failed; it may still run", exc_info=True)


def simulated_interferograms(spectra, rapid):
    """A function run -> interferograms {"M": ..., "O0A": ..., ...} that fit
    the spectra `spectra` and the settings `rapid`, with new noise in every
    run. Only harmonics with an amplitude spectrum are included; None without
    any. For use without a microscope."""
    harmonics = [name[:-1] for name in OPTICAL_CHANNELS if name.endswith("A") and name in (spectra or {})]
    if not harmonics or "Wavenumber" not in spectra:
        return None
    low, high = interferometer_range(
        rapid["interferometer_center"], rapid["interferometer_distance"]
    )
    position = np.linspace(low, high, max(2, int(rapid["spectral_pixels"])))
    wavenumber = np.nan_to_num(np.ravel(spectra["Wavenumber"]))
    amplitudes = np.column_stack(
        [np.nan_to_num(np.ravel(spectra[f"{harmonic}A"])) for harmonic in harmonics]
    )
    # The light path changes by twice the mirror movement; 1 um = 1e-4 cm.
    path = 2e-4 * (position - (low + high) / 2.0)
    signals = np.cos(2.0 * np.pi * np.outer(path, wavenumber)) @ amplitudes
    peaks = np.abs(signals).max(axis=0)
    signals = signals / np.where(peaks > 0, peaks, 1.0)

    def interferogram(run):
        noise = np.random.default_rng(run).normal(scale=0.03, size=(2, *signals.shape))
        # The detector signal of each harmonic, with a constant phase (rad).
        values = (2.0 + signals + noise[0]) * np.exp(0.5j) + 1j * noise[1]
        data = {"M": position.copy()}
        for column, harmonic in enumerate(harmonics):
            data[f"{harmonic}A"] = np.abs(values[:, column])
            data[f"{harmonic}P"] = np.angle(values[:, column])
        return data

    return interferogram


def simulated_interferogram_updates(interferogram_of, runs, before, after):
    """What a measurement of `runs` runs reports when it goes on from
    `before` to `after` (in runs, e.g. 1.5: halfway through run 2), as (data,
    run, finished): the runs finished meanwhile, then the points so far of the
    running one. `interferogram_of`: see simulated_interferograms."""
    done = min(runs, int(after))
    for run in range(int(before) + 1, done + 1):
        yield interferogram_of(run), run, True
    if done < runs:
        data = interferogram_of(done + 1)
        points = int((after - done) * data["M"].size)
        if points:
            yield {name: values[:points] for name, values in data.items()}, done + 1, False


class SimulatedRapidScanner:
    """Offline stand-in for the point spectra: every spectrum takes
    `scan_seconds` and returns the recorded `spectrum` result, also after
    each but the last of its averaging `runs`. `interferogram_of(run)` gives
    the interferogram to report during and after each run, if any."""

    def __init__(self, spectrum, *, scan_seconds=1.0, runs=1, interferogram_of=None, progress=None):
        self.spectrum = spectrum
        self.scan_seconds = scan_seconds
        self.runs = max(1, int(runs))
        self.interferogram_of = interferogram_of
        self.progress = progress
        # partial(step, spectra, done, total) after each averaging run.
        self.partial = None
        # interferogram(step, data, run, total, finished) during and after
        # each averaging run.
        self.interferogram = None
        self._cancelled = Event()

    def _report_runs(self, step, before, after):
        """Report what was measured between `before` and `after` (in runs)."""
        if self.interferogram is not None and self.interferogram_of is not None:
            for data, run, finished in simulated_interferogram_updates(
                self.interferogram_of, self.runs, before, after
            ):
                self.interferogram(step, data, run, self.runs, finished)
        if self.partial is not None and int(before) < int(after) < self.runs:
            self.partial(step, dict(self.spectrum["spectra"]), int(after), self.runs)

    def __call__(self, step):
        duration = max(0.0, float(self.scan_seconds))
        elapsed, tick, measured = 0.0, 0.05, 0.0
        while elapsed < duration:
            if self._cancelled.wait(min(tick, duration - elapsed)):
                raise StepScanStopped()
            elapsed += tick
            if self.progress is not None:
                self.progress(min(1.0, elapsed / duration), max(0.0, duration - elapsed))
            before, measured = measured, min(self.runs, self.runs * elapsed / duration)
            self._report_runs(step, before, measured)
        if self._cancelled.is_set():
            raise StepScanStopped()
        self._report_runs(step, measured, self.runs)
        return {
            key: (dict(value) if isinstance(value, dict) else value)
            for key, value in self.spectrum.items()
        }

    def cancel(self):
        self._cancelled.set()

