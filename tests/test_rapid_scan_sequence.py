import math
import os
import sys
import threading
import time
import unittest
from dataclasses import replace
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
from PySide6.QtCore import QPointF
from PySide6.QtWidgets import QApplication

from rapid_scan_sequence import (
    OPTICAL_CHANNELS,
    POINT,
    REFERENCE,
    DriftCorrectedRapidScan,
    LiveSpectrumMonitor,
    MicroscopeRapidScanner,
    RapidPoint,
    SimulatedRapidScanner,
    average_spectra,
    fourier_scan,
    load_spectra,
    rapid_scan_plan,
    simulated_interferogram_updates,
)
from step_scan_app import (
    SIMULATED_OVERVIEW_FILE,
    SIMULATED_SPECTRUM_FILE,
    ImagePreview,
    LiveScanWindow,
    POINT_MEASURED,
    POINT_PENDING,
    RapidScanSequenceWorker,
    StepScanGui,
    StepScanParameters,
    WhiteLightScanParameters,
    read_simulated_overview,
    read_simulated_spectrum,
)
from step_scan_sequence import DRIFT_CHANNEL, SimulatedStepScanner, StepScanStopped


def plan_text(plan):
    """R, P1, P2, ... with ' for the second pass, '' for the third, ..."""
    return [
        "R" if kind == REFERENCE else f"P{index + 1}" + "'" * (repeat - 1)
        for kind, repeat, index in plan
    ]


def wait_until(condition, timeout=10.0):
    # Not QTest.qWait: it holds the GIL and starves the worker thread.
    deadline = time.monotonic() + timeout
    while not condition():
        if time.monotonic() > deadline:
            raise AssertionError("Timed out waiting")
        QApplication.processEvents()
        time.sleep(0.01)
    QApplication.processEvents()


def reference_area(**values):
    area = WhiteLightScanParameters(
        scanner_position_x=48.5, scanner_position_y=51.25, scan_area_x=0.4, scan_area_y=0.6,
        pixel_area_x=20, pixel_area_y=30, integration_time=4.9, rotation=0.0,
        mirror_position=123.0,
    )
    return replace(area, **values)


SPECTRUM = {"spectra": {"Wavenumber": np.arange(4.0), "O2A": np.ones(4)}}


class FakePointScanner:
    """Records the steps it measures; returns `spectra` in turn."""

    def __init__(self, spectra=None):
        self.spectra = spectra
        self.steps = []
        self.progress = None
        self.cancelled = False

    def __call__(self, step):
        self.steps.append(step)
        if self.progress:
            self.progress(0.5, 1.0)
        if self.spectra is None:
            return SPECTRUM
        return self.spectra[len(self.steps) - 1]

    def cancel(self):
        self.cancelled = True


class FakeReferenceScanner(FakePointScanner):
    """Each reference image is a constant: 0, 1, 2, ... so that the
    alignment can tell which references it compares."""

    def __call__(self, step):
        self.steps.append(step)
        return {"M1A": np.full((4, 4), float(len(self.steps) - 1))}


class RapidScanPlanTests(unittest.TestCase):
    def test_example_ten_points_two_repeats_reference_after_three(self):
        plan = rapid_scan_plan(10, repeats=2, reference_after=3)
        self.assertEqual(plan_text(plan), [
            "R", "P1", "P2", "P3",
            "R", "P4", "P5", "P6",
            "R", "P7", "P8", "P9",
            "R", "P10", "P1'", "P2'",
            "R", "P3'", "P4'", "P5'",
            "R", "P6'", "P7'", "P8'",
            "R", "P9'", "P10'",
        ])
        self.assertEqual(sum(1 for kind, _, _ in plan if kind == POINT), 20)

    def test_no_reference_after_the_last_point(self):
        self.assertEqual(
            plan_text(rapid_scan_plan(6, repeats=1, reference_after=3)),
            ["R", "P1", "P2", "P3", "R", "P4", "P5", "P6"],
        )
        self.assertEqual(
            plan_text(rapid_scan_plan(2, repeats=2, reference_after=1)),
            ["R", "P1", "R", "P2", "R", "P1'", "R", "P2'"],
        )

    def test_reference_after_more_points_than_measured(self):
        self.assertEqual(
            plan_text(rapid_scan_plan(3, repeats=1, reference_after=10)), ["R", "P1", "P2", "P3"]
        )

    def test_without_drift_correction_every_point_once(self):
        self.assertEqual(
            plan_text(rapid_scan_plan(3, repeats=5, reference_after=None)), ["P1", "P2", "P3"]
        )

    def test_invalid_plans_raise(self):
        for args in ((0, 1, 3), (3, 0, 3), (3, 1, 0)):
            with self.subTest(args=args):
                with self.assertRaises(ValueError):
                    rapid_scan_plan(*args)


class DriftCorrectedRapidScanTests(unittest.TestCase):
    def _points(self, count):
        return [
            RapidPoint(key=index, name=f"P{index + 1}", x=10.0 + index, y=20.0 - index)
            for index in range(count)
        ]

    def test_points_follow_the_drift_between_consecutive_references(self):
        # Image shift between consecutive references, as the alignment gives it.
        shifts = [(0.10, -0.05), (0.02, 0.03), (-0.01, 0.04)]
        compared = []

        def align(previous, latest, parameters):
            compared.append((previous[0, 0], latest[0, 0]))
            self.assertIs(parameters, area)
            return shifts[len(compared) - 1], 0.01

        area = reference_area()
        points = self._points(4)
        point_scanner, reference_scanner = FakePointScanner(), FakeReferenceScanner()
        sequence = DriftCorrectedRapidScan(
            points, point_scanner, repeats=2, reference_after=3,
            reference_parameters=area, measure_reference=reference_scanner, align=align,
        )
        started, measured = [], []
        sequence.run(on_started=started.append, on_measured=lambda step, data: measured.append(step))

        # R P1 P2 P3 R P4 P1' P2' R P3' P4'
        self.assertEqual(plan_text(sequence.plan), ["R", "P1", "P2", "P3", "R", "P4", "P1'", "P2'", "R", "P3'", "P4'"])
        self.assertEqual(started, measured)
        self.assertEqual(len(measured), sequence.total)
        # Every reference is compared with the one before it.
        self.assertEqual(compared, [(0.0, 1.0), (1.0, 2.0)])
        refs = [step for step in measured if step.kind == REFERENCE]
        self.assertIsNone(refs[0].drift)
        # References 0 and 1 were measured in the same place: the drift is the shift.
        self.assertEqual(refs[1].drift, shifts[0])
        # Reference 2 was measured already corrected by (0.10, -0.05): the
        # sample drifted by the shift plus that move.
        np.testing.assert_allclose(refs[2].drift, np.add(shifts[1], shifts[0]))
        np.testing.assert_allclose(sequence.drifts, [shifts[0], np.add(shifts[1], shifts[0])])
        total = np.add(shifts[0], np.add(shifts[1], shifts[0]))  # (0.22, -0.07)
        np.testing.assert_allclose(refs[2].correction, total)

        # The points measured after a reference move against the total drift.
        def where(step):
            return (step.x, step.y)

        p = {step.name: step for step in point_scanner.steps}
        self.assertEqual(where(p["P1_R1"]), (10.0, 20.0))
        self.assertEqual(where(p["P3_R1"]), (12.0, 18.0))
        np.testing.assert_allclose(where(p["P4_R1"]), (13.0 - 0.10, 17.0 + 0.05))
        np.testing.assert_allclose(where(p["P1_R2"]), (10.0 - 0.10, 20.0 + 0.05))
        np.testing.assert_allclose(where(p["P4_R2"]), (13.0 - 0.22, 17.0 + 0.07))
        # So does the reference area, from the reference after the first drift on.
        self.assertEqual(where(reference_scanner.steps[0]), (48.5, 51.25))
        self.assertEqual(where(reference_scanner.steps[1]), (48.5, 51.25))
        np.testing.assert_allclose(where(reference_scanner.steps[2]), (48.5 - 0.10, 51.25 + 0.05))
        self.assertTrue(all(step.mirror_position == 123.0 for step in reference_scanner.steps))
        self.assertEqual(sequence.measured_points, 8)
        self.assertEqual(sequence.fraction(), 1.0)

    def test_without_drift_correction_points_are_measured_once_in_place(self):
        points = self._points(3)
        scanner = FakePointScanner()
        sequence = DriftCorrectedRapidScan(points, scanner, repeats=4).run()
        self.assertEqual([step.name for step in scanner.steps], ["P1", "P2", "P3"])
        self.assertEqual([(s.x, s.y) for s in scanner.steps], [(p.x, p.y) for p in points])
        self.assertEqual(sequence.drifts, [])

    def test_drift_correction_needs_a_reference_area(self):
        with self.assertRaises(ValueError):
            DriftCorrectedRapidScan(self._points(2), FakePointScanner(), reference_after=1)

    def test_skipped_points_are_left_out(self):
        scanner = FakePointScanner()
        sequence = DriftCorrectedRapidScan(
            self._points(3), scanner, repeats=2, reference_after=2,
            reference_parameters=reference_area(), measure_reference=FakeReferenceScanner(),
            align=lambda *args: ((0.0, 0.0), 0.0),
        )
        sequence.run(skip=lambda point: point.key == 1)
        self.assertEqual([step.name for step in scanner.steps], ["P1_R1", "P3_R1", "P1_R2", "P3_R2"])
        self.assertEqual(sequence.skipped, [(1, 1), (2, 1)])
        self.assertEqual(sequence.fraction(), 1.0)

    def test_stop_ends_before_the_next_measurement(self):
        stop = threading.Event()
        scanner = FakePointScanner()
        sequence = DriftCorrectedRapidScan(self._points(5), scanner)
        with self.assertRaises(StepScanStopped):
            sequence.run(stop, on_measured=lambda step, data: stop.set() if step.index == 1 else None)
        self.assertEqual(len(scanner.steps), 2)

    def test_reference_without_drift_channel_fails(self):
        sequence = DriftCorrectedRapidScan(
            self._points(2), FakePointScanner(), reference_after=1,
            reference_parameters=reference_area(), measure_reference=lambda step: {"Z": np.ones((4, 4))},
        )
        with self.assertRaisesRegex(RuntimeError, "no M1A channel"):
            sequence.run()

    def test_point_without_data_fails(self):
        sequence = DriftCorrectedRapidScan(self._points(1), lambda step: {})
        with self.assertRaisesRegex(RuntimeError, "no spectrum"):
            sequence.run()

    def test_progress_is_weighted_by_measurement_time(self):
        sequence = DriftCorrectedRapidScan(
            self._points(2), FakePointScanner(), reference_after=2,
            reference_parameters=reference_area(), measure_reference=FakeReferenceScanner(),
            point_seconds=1.0, reference_seconds=3.0,
        )
        fractions = []
        sequence.run(on_measured=lambda step, data: fractions.append(sequence.fraction()))
        # R (3 s), P1 (1 s), P2 (1 s) of 5 s.
        np.testing.assert_allclose(fractions, [0.6, 0.8, 1.0])

    def test_simulated_sample_drift_is_followed(self):
        data, parameters = read_simulated_overview(
            SIMULATED_OVERVIEW_FILE, StepScanParameters(scanner_position_x=50.0, scanner_position_y=50.0)
        )
        reference = SimulatedStepScanner(
            data, parameters, scan_seconds=0, drift_per_scan=(0.02, -0.015)
        )
        points = self._points(8)
        scanner = FakePointScanner()
        sequence = DriftCorrectedRapidScan(
            points, scanner, reference_after=1, reference_parameters=parameters,
            measure_reference=reference,
        ).run()
        # The correction follows the sample, to within the drift after the
        # last reference.
        np.testing.assert_allclose(np.negative(sequence.correction), reference.drift, atol=0.03)
        # Each drift is the sample's movement between two references.
        np.testing.assert_allclose(
            np.negative(sequence.drifts), [(0.02, -0.015)] * len(sequence.drifts), atol=0.012
        )
        self.assertGreater(np.linalg.norm(reference.drift), 0.1)
        last = scanner.steps[-1]
        np.testing.assert_allclose(
            (last.x, last.y), np.subtract((points[-1].x, points[-1].y), last.correction), atol=1e-4
        )


class AverageSpectraTests(unittest.TestCase):
    def test_channels_are_averaged(self):
        first = {"Wavenumber": np.arange(3.0), "O2A": np.array([1.0, 2.0, 3.0])}
        second = {"Wavenumber": np.arange(3.0), "O2A": np.array([3.0, 4.0, 5.0])}
        average = average_spectra([first, second])
        np.testing.assert_allclose(average["O2A"], [2.0, 3.0, 4.0])
        np.testing.assert_allclose(average["Wavenumber"], [0.0, 1.0, 2.0])

    def test_single_none_and_mismatched(self):
        self.assertIsNone(average_spectra([]))
        self.assertIsNone(average_spectra([None, {}]))
        only = {"O2A": np.ones(2)}
        self.assertEqual(average_spectra([only]).keys(), only.keys())
        mixed = average_spectra([{"O2A": np.ones(2)}, {"O2A": np.zeros(3), "Note": "x"}])
        np.testing.assert_allclose(mixed["O2A"], np.zeros(3))
        self.assertEqual(mixed["Note"], "x")


class LoadSpectraTests(unittest.TestCase):
    """The SDK's spectra hold only the Wavenumber axis if it cannot load them."""

    AXIS_ONLY = {"Wavenumber": np.arange(4.0)}

    def _load(self, spectra, pixels=None, error=None):
        """load_spectra with a fake neaSCAN whose Fourier preview has `pixels`."""
        parameters = SimpleNamespace(
            WavenumberScaling=1.0, ResolutionDepth=8, PhysicalRangeM=SimpleNamespace(CenterLength=800.0)
        )
        self.source = Mock()
        preview = Mock(ScanParameters=parameters)
        preview.ForceLoading.side_effect = error
        preview.get_Item.side_effect = lambda channel: {(0, 0): pixels}
        shared, processing = ModuleType("Nea.Client.SharedDefinitions"), ModuleType("Nea.Client.Processing")
        shared.Channel = SimpleNamespace(FromString=lambda name: name)
        processing.FourierPreview = SimpleNamespace(CreateForFourier=lambda source: preview)
        nea, client = ModuleType("Nea"), ModuleType("Nea.Client")
        nea.Client, client.SharedDefinitions, client.Processing = client, shared, processing
        sdk, utils = ModuleType("nea_tools"), ModuleType("nea_tools.utils")
        sdk.__path__, utils.__path__ = [], []
        sdk.database = SimpleNamespace(get_scan_by_id=lambda scan_id: ("parameters of", scan_id))
        imports = ModuleType("nea_tools.utils._system_imports")
        imports.NoCancellation = None
        converter = ModuleType("nea_tools.utils.array_converter")
        converter.as_numpy_array = np.asarray
        context = SimpleNamespace(Database=SimpleNamespace(Preview=self.source))
        with patch.dict(sys.modules, {
            "Nea": nea, "Nea.Client": client, "Nea.Client.SharedDefinitions": shared,
            "Nea.Client.Processing": processing, "nea_tools": sdk, "nea_tools.utils": utils,
            "nea_tools.utils._system_imports": imports, "nea_tools.utils.array_converter": converter,
        }), patch("sys.stderr"):
            return load_spectra(SimpleNamespace(spectra=spectra, uuid="scan-id"), context)

    def test_complete_spectra_are_not_loaded_again(self):
        spectra = {**self.AXIS_ONLY, "O2A": np.ones(4)}
        loaded, error = self._load(spectra)
        self.assertIs(loaded, spectra)
        self.assertEqual(error, "")
        self.source.LoadScan.assert_not_called()

    def test_missing_spectra_are_read_from_the_fourier_preview(self):
        loaded, error = self._load(self.AXIS_ONLY, pixels=np.ones(8))
        self.assertEqual(error, "")
        # neaSCAN 2.2 loads a scan by its parameters, not by its id.
        self.source.LoadScan.assert_called_once_with(("parameters of", "scan-id"))
        np.testing.assert_allclose(loaded["O2A"], np.ones(8))
        # The axis belongs to the zero-padded spectrum, not to the scan.
        np.testing.assert_allclose(loaded["Wavenumber"], np.arange(8) * 1.5625)

    def test_the_error_is_reported_if_no_channel_loads(self):
        loaded, error = self._load(self.AXIS_ONLY, error=KeyError("no pixels"))
        self.assertIsNone(loaded)
        self.assertIn("O0A: KeyError", error)
        self.assertIn("no pixels", error)


class LiveSpectrumMonitorTests(unittest.TestCase):
    """The spectrum after each averaging run, from a fake live preview."""

    def setUp(self):
        self.loaded = dict.fromkeys(("M", *OPTICAL_CHANNELS), 0)
        self.source = SimpleNamespace(
            ScanParameters=self._parameters("old"),
            get_Item=lambda channel: FakeRawPixels(self.loaded[channel], 1e-6 if channel == "M" else 1.0),
        )
        self.context = SimpleNamespace(Microscope=SimpleNamespace(Preview=self.source))
        self.value = 0.0
        self.preview = Mock(ScanParameters=SimpleNamespace(
            WavenumberScaling=1.0, ResolutionDepth=8, PhysicalRangeM=SimpleNamespace(CenterLength=800.0)
        ))
        self.handlers = []
        self.preview.get_Item.side_effect = lambda channel: FakePixels(self)
        shared, processing = ModuleType("Nea.Client.SharedDefinitions"), ModuleType("Nea.Client.Processing")
        shared.Channel = SimpleNamespace(FromString=lambda name: name)
        processing.FourierPreview = SimpleNamespace(CreateForFourier=lambda source: self.preview)
        nea, client = ModuleType("Nea"), ModuleType("Nea.Client")
        nea.Client, client.SharedDefinitions, client.Processing = client, shared, processing
        sdk, utils = ModuleType("nea_tools"), ModuleType("nea_tools.utils")
        sdk.__path__, utils.__path__ = [], []
        converter = ModuleType("nea_tools.utils.array_converter")
        converter.as_numpy_array = np.asarray
        modules = patch.dict(sys.modules, {
            "Nea": nea, "Nea.Client": client, "Nea.Client.SharedDefinitions": shared,
            "Nea.Client.Processing": processing, "nea_tools": sdk, "nea_tools.utils": utils,
            "nea_tools.utils.array_converter": converter,
        })
        modules.start()
        self.addCleanup(modules.stop)

    @staticmethod
    def _parameters(scan):
        return SimpleNamespace(Uuid=scan, ResolutionDepth=4, DepthRuns=4)

    def _receive(self, points):
        self.loaded = dict.fromkeys(self.loaded, points)

    def _monitor(self):
        """A monitor that is read by hand instead of by its thread."""
        monitor = LiveSpectrumMonitor(self.context, lambda *result: None)
        monitor._previous_scan = monitor._scan_id()
        return monitor

    def test_each_finished_run_but_the_last_is_reported_once(self):
        monitor = self._monitor()
        # The scan before is still shown, with all of its runs.
        self._receive(16)
        self.assertIsNone(monitor.read())
        self._receive(0)
        self.source.ScanParameters = self._parameters("new")
        reported = []
        for points in range(17):
            self._receive(points)
            self.value = float(points // 4)
            for _ in range(3):
                result = monitor.read()
                if result is not None:
                    spectra, done, total = result
                    reported.append((points, done, total, spectra["O2A"][0]))
        self.assertEqual(reported, [(4, 1, 4, 1.0), (8, 2, 4, 2.0), (12, 3, 4, 3.0)])
        # neaSCAN keeps the channels up to date while they are observed.
        self.assertEqual(len(self.handlers), len(OPTICAL_CHANNELS))
        monitor._close()
        self.assertEqual(self.handlers, [])
        self.preview.Dispose.assert_called_once_with()

    def test_every_run_reports_its_own_interferogram(self):
        reported = []
        monitor = LiveSpectrumMonitor(
            self.context, None,
            lambda data, run, total, finished: finished and reported.append((run, total, data)),
        )
        monitor._previous_scan = monitor._scan_id()
        self.source.ScanParameters = self._parameters("new")
        for points in range(17):
            self._receive(points)
            for _ in range(3):
                self.assertIsNone(monitor.read())
            self.assertEqual(len(reported), points // 4)
        self.assertEqual([entry[:2] for entry in reported], [(1, 4), (2, 4), (3, 4), (4, 4)])
        for run, _, data in reported:
            # Not averaged; the mirror positions are in um.
            np.testing.assert_allclose(data["O2A"], np.arange(4) + 10.0 * (run - 1))
            np.testing.assert_allclose(data["M"], np.arange(4) + 10.0 * (run - 1))
            self.assertEqual(set(data), {"M", *OPTICAL_CHANNELS})

    def test_the_running_interferogram_is_followed_point_by_point(self):
        reported = []
        monitor = LiveSpectrumMonitor(self.context, None, lambda *result: reported.append(result))
        monitor._previous_scan = monitor._scan_id()
        self.source.ScanParameters = self._parameters("new")
        monitor.read()
        for points in (0, 1, 3, 3, 6, 16):
            self._receive(points)
            # As between two looks at the spectrum.
            monitor._follow_interferogram()
        self.assertEqual(
            [(data["O2A"].size, run, total, finished) for data, run, total, finished in reported],
            # No report without new points; run 1 is completed before run 2.
            [(1, 1, 4, False), (3, 1, 4, False), (4, 1, 4, True), (2, 2, 4, False),
             (4, 2, 4, True), (4, 3, 4, True), (4, 4, 4, True)],
        )
        for data, run, _, _ in reported:
            np.testing.assert_allclose(data["O2A"], np.arange(data["O2A"].size) + 10.0 * (run - 1))
            self.assertEqual({values.size for values in data.values()}, {data["M"].size})

    def test_every_channel_of_the_running_interferogram_has_the_same_points(self):
        reported = []
        monitor = LiveSpectrumMonitor(self.context, None, lambda *result: reported.append(result))
        monitor._previous_scan = monitor._scan_id()
        self.source.ScanParameters = self._parameters("new")
        monitor.read()
        self._receive(3)
        self.loaded["O4P"] = 2
        monitor._follow_interferogram()
        self.assertEqual({values.size for values in reported[0][0].values()}, {2})

    def test_the_last_run_is_reported_if_the_scan_ends_before_the_next_look(self):
        reported = []
        with LiveSpectrumMonitor(
            self.context, None, lambda data, run, total, finished: reported.append(run), interval=0.01
        ) as monitor:
            self.source.ScanParameters = self._parameters("new")
            deadline = time.monotonic() + 5.0
            while monitor._scan is None and time.monotonic() < deadline:
                time.sleep(0.005)
            monitor._stop.set()
            self._receive(16)
        self.assertEqual(reported[-1], 4)
        self.assertEqual(reported, sorted(set(reported)))

    def test_a_broken_interferogram_keeps_the_spectra(self):
        calls = []

        def broken(*result):
            calls.append(result)
            raise RuntimeError("no plot")

        monitor = LiveSpectrumMonitor(self.context, lambda *result: None, broken)
        monitor._previous_scan = monitor._scan_id()
        self.source.ScanParameters = self._parameters("new")
        monitor.read()
        self._receive(4)
        with patch("sys.stderr"):
            monitor.read()
            self.assertEqual(monitor.read()[1:], (1, 4))
        self.assertEqual(len(calls), 1)

    def test_a_run_counts_once_every_channel_has_it(self):
        monitor = self._monitor()
        self.source.ScanParameters = self._parameters("new")
        self._receive(4)
        self.loaded["O4P"] = 3
        self.assertEqual([monitor.read() for _ in range(3)], [None] * 3)
        self.loaded["O4P"] = 4
        monitor.read()
        self.assertEqual(monitor.read()[1:], (1, 4))

    def test_an_error_ends_the_live_spectra_only(self):
        def broken(_channel):
            raise RuntimeError("no preview")

        reported = []
        with patch("sys.stderr"), LiveSpectrumMonitor(self.context, reported.append, interval=0.01) as monitor:
            self.source.get_Item = broken
            self.source.ScanParameters = self._parameters("new")
            monitor._thread.join(timeout=5.0)
            self.assertFalse(monitor._thread.is_alive())
        self.assertEqual(reported, [])
        self.preview.Dispose.assert_called_once_with()

    def test_fourier_scan_watches_the_runs_but_keeps_no_interferograms(self):
        class Measurement(Mock):
            @property
            def data(self):
                raise AssertionError("The interferograms are not to be read.")

        shown = Mock()
        for averaging, interferogram, watched in (
            (4, None, True), (1, None, False), (4, shown, True), (1, shown, True),
        ):
            measurement = Measurement(spectra=SPECTRUM["spectra"])
            measurement.__enter__ = Mock(return_value=measurement)
            measurement.__exit__ = Mock(return_value=False)
            handler = SimpleNamespace(scan=SimpleNamespace(Fourier=Mock(return_value=measurement)))
            context = SimpleNamespace(Logic=SimpleNamespace(DefaultScanParameters=SimpleNamespace(
                Spawn=lambda: SimpleNamespace(LaserSourceTargetWavelength=None)
            )))
            rapid = dict(
                interferometer_center=400.0, interferometer_distance=800.0, spectral_pixels=4,
                averaging=averaging, integration_time=10.0,
            )
            partial = Mock()
            with patch("scan_control.ScanProgressMonitor"), \
                    patch("rapid_scan_sequence.LiveSpectrumMonitor") as monitor:
                monitor.return_value.__enter__ = Mock()
                monitor.return_value.__exit__ = Mock(return_value=False)
                result = fourier_scan(handler, context, "P1", 1.0, 2.0, rapid, partial=partial, interferogram=interferogram)
            self.assertEqual(result, {"spectra": SPECTRUM["spectra"], "spectrum_error": ""})
            self.assertEqual(monitor.called, watched)
            if watched:
                monitor.assert_called_once_with(context, partial, interferogram)


class FakeRawPixels:
    """A raw channel of the live preview: run r (from 0) holds 0..3 + 10 r,
    of which only the points loaded so far are given."""

    def __init__(self, loaded, scale):
        self.RawLoadedCount = loaded
        self.scale = scale

    def __getitem__(self, index):
        _, run = index
        loaded = min(4, max(0, self.RawLoadedCount - 4 * run))
        return (np.arange(loaded) + 10.0 * run) * self.scale


class FakePixels:
    """A channel of the fake Fourier preview; keeps who observes it."""

    def __init__(self, test):
        self.test = test

    def __getitem__(self, _index):
        return np.full(8, self.test.value)

    @property
    def CollectionRangeChanged(self):
        test = self.test

        class Event:
            def __iadd__(self, handler):
                test.handlers.append(handler)
                return self

            def __isub__(self, handler):
                test.handlers.remove(handler)
                return self

        return Event()

    @CollectionRangeChanged.setter
    def CollectionRangeChanged(self, _event):
        pass


class ScannerTests(unittest.TestCase):
    def _step(self):
        return SimpleNamespace(name="P1_R2", x=12.5, y=40.25)

    def test_microscope_point_is_a_fourier_scan_at_the_corrected_position(self):
        measurement = Mock()
        measurement.__enter__ = Mock(return_value=measurement)
        measurement.__exit__ = Mock(return_value=False)
        measurement.data = {"O2A": np.ones(3)}
        measurement.spectra = {"O2A": np.ones(3)}
        fourier = Mock(return_value=measurement)
        handler = SimpleNamespace(scan=SimpleNamespace(Fourier=fourier))
        context = SimpleNamespace(Logic=SimpleNamespace(DefaultScanParameters=SimpleNamespace(
            Spawn=lambda: SimpleNamespace(LaserSourceTargetWavelength=1.5)
        )))
        rapid = dict(
            interferometer_center=400.0, interferometer_distance=600.0, spectral_pixels=512,
            averaging=3, integration_time=10.2,
        )
        scanner = MicroscopeRapidScanner(handler, context, rapid, rotation=90.0)
        with patch("scan_control.ScanProgressMonitor"):
            result = scanner(self._step())
        kwargs = fourier.call_args.kwargs
        self.assertEqual(kwargs["Name"], "P1_R2")
        self.assertEqual((kwargs["PhysicalOffsetX"], kwargs["PhysicalOffsetY"]), (12.5, 40.25))
        self.assertEqual(kwargs["PhysicalRangeM"], (100.0, 700.0))
        self.assertEqual((kwargs["ResolutionDepth"], kwargs["DepthRuns"]), (512, 3))
        self.assertEqual(kwargs["TargetMillisecondsPerPixel"], 10.2)
        self.assertAlmostEqual(kwargs["Angle"], math.pi / 2)
        # No source: the SDK keeps the one active in neaSCAN.
        self.assertIsNone(kwargs["LaserSource"])
        self.assertIs(result["spectra"], measurement.spectra)
        measurement.scan.assert_called_once_with()

    def test_runs_filled_up_after_a_cancel_are_not_reported(self):
        scanner = MicroscopeRapidScanner(None, None, {})
        scanner.partial, scanner.interferogram = Mock(), Mock()
        step = self._step()

        def fourier_scan(*_args, partial, interferogram, **_options):
            interferogram("data", 1, 4, False)
            partial("spectra", 1, 4)
            scanner.cancel()
            interferogram("filled up", 4, 4, True)
            partial("filled up", 3, 4)

        with patch("rapid_scan_sequence.fourier_scan", fourier_scan), self.assertRaises(StepScanStopped):
            scanner(step)
        scanner.interferogram.assert_called_once_with(step, "data", 1, 4, False)
        scanner.partial.assert_called_once_with(step, "spectra", 1, 4)

    def test_microscope_cancel_cancels_the_running_spectrum(self):
        scanner = MicroscopeRapidScanner(None, None, {})
        running = Mock()
        scanner._measurement = running
        scanner.cancel()
        running.cancel_scan.assert_called_once_with()
        with self.assertRaises(StepScanStopped):
            scanner(self._step())

    def test_simulated_point_returns_a_copy_and_can_be_cancelled(self):
        scanner = SimulatedRapidScanner(SPECTRUM, scan_seconds=0)
        result = scanner(self._step())
        self.assertEqual(result.keys(), SPECTRUM.keys())
        self.assertIsNot(result["spectra"], SPECTRUM["spectra"])
        slow = SimulatedRapidScanner(SPECTRUM, scan_seconds=5)
        threading.Timer(0.05, slow.cancel).start()
        with self.assertRaises(StepScanStopped):
            slow(self._step())


class ReferenceImageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.preview = ImagePreview()
        self.preview.resize(400, 400)
        self.overlay = {
            "type": "scan_region", "points": [QPointF(40.0, 45.0), QPointF(60.0, 55.0)],
        }
        self.preview.overlays.append(self.overlay)
        self.preview.reference_overlay = self.overlay
        self.area = reference_area(
            scanner_position_x=50.0, scanner_position_y=50.0, scan_area_x=20.0, scan_area_y=10.0
        )

    def test_scan_is_drawn_in_the_reference_rectangle(self):
        preview = self.preview
        data = np.arange(12.0).reshape(3, 4)
        preview.set_reference_image(data, "M1A", self.area)
        image = preview.reference_image
        self.assertEqual((image.width(), image.height()), (4, 3))
        rect = preview.reference_image_rect()
        # y grows downwards on screen: low y is the top edge.
        expected_top_left = preview._phys_to_screen(QPointF(40.0, 45.0))
        expected_bottom_right = preview._phys_to_screen(QPointF(60.0, 55.0))
        self.assertAlmostEqual(rect.left(), expected_top_left.x())
        self.assertAlmostEqual(rect.top(), expected_top_left.y())
        self.assertAlmostEqual(rect.right(), expected_bottom_right.x())
        self.assertAlmostEqual(rect.bottom(), expected_bottom_right.y())
        # Its own range and the amplitude colormap; row 0 at the top.
        lut = preview._colormap_lut(preview.channel_colormaps["amplitude"])
        self.assertEqual(image.pixelColor(0, 0).getRgb()[:3], tuple(int(v) for v in lut[0]))
        self.assertEqual(image.pixelColor(3, 2).getRgb()[:3], tuple(int(v) for v in lut[255]))
        preview.grab()

    def test_moving_the_rectangle_hides_the_scan_and_deleting_it_clears_it(self):
        preview = self.preview
        preview.set_reference_image(np.ones((5, 5)), "M1P", self.area)
        self.assertIsNotNone(preview.reference_image_rect())
        self.overlay["points"] = [QPointF(41.0, 45.0), QPointF(61.0, 55.0)]
        self.assertIsNone(preview.reference_image_rect())
        preview.grab()
        # Back in place, it shows again.
        self.overlay["points"] = [QPointF(60.0, 55.0), QPointF(40.0, 45.0)]
        self.assertIsNotNone(preview.reference_image_rect())
        preview.selected_overlay = 0
        preview.delete_selected_overlay()
        self.assertIsNone(preview.reference_image)

    def test_invalid_data_raises(self):
        with self.assertRaises(ValueError):
            self.preview.set_reference_image(np.ones(5), "M1A", self.area)
        with self.assertRaises(ValueError):
            self.preview.set_reference_image(np.full((3, 3), np.nan), "M1A", self.area)
        self.assertIsNone(self.preview.reference_image)


class RapidScanWorkerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_worker_measures_skips_and_reports_progress(self):
        points = [RapidPoint(key=i, name=f"P{i + 1}", x=float(i), y=0.0) for i in range(3)]
        scanner = FakePointScanner()
        sequence = DriftCorrectedRapidScan(points, scanner)
        worker = RapidScanSequenceWorker(sequence, scanner)
        worker.skip_points([1])
        events, progress = [], []
        for name in ("completed", "stopped", "failed", "finished"):
            getattr(worker, name).connect(lambda *args, name=name: events.append(name))
        worker.progress.connect(lambda *args: progress.append(args[0]))
        worker.run()
        self.assertEqual(events, ["completed", "finished"])
        self.assertEqual([step.name for step in scanner.steps], ["P1", "P3"])
        self.assertEqual(progress[-1], 1.0)

    def test_request_stop_cancels_both_scanners(self):
        points, reference = FakePointScanner(), FakeReferenceScanner()
        sequence = DriftCorrectedRapidScan(
            [RapidPoint(0, "P1", 0.0, 0.0)], points, reference_after=1,
            reference_parameters=reference_area(), measure_reference=reference,
        )
        worker = RapidScanSequenceWorker(sequence, points, reference)
        worker.request_stop()
        self.assertTrue(points.cancelled and reference.cancelled)


class SimulatedInterferogramTests(unittest.TestCase):
    def test_updates_complete_the_finished_runs_and_grow_the_running_one(self):
        def interferogram_of(run):
            return {"M": np.arange(10.0), "O2A": np.full(10, float(run))}

        def updates(before, after):
            return [
                (data["O2A"].size, data["O2A"][0], run, finished)
                for data, run, finished in simulated_interferogram_updates(interferogram_of, 3, before, after)
            ]

        self.assertEqual(updates(0.0, 0.0), [])
        self.assertEqual(updates(0.0, 0.5), [(5, 1.0, 1, False)])
        self.assertEqual(updates(0.5, 1.25), [(10, 1.0, 1, True), (2, 2.0, 2, False)])
        self.assertEqual(updates(1.25, 3.0), [(10, 2.0, 2, True), (10, 3.0, 3, True)])
        self.assertEqual(updates(3.0, 3.0), [])


class RapidScanGuiTests(unittest.TestCase):
    POSITIONS = [(49.0, 50.0), (50.0, 50.5), (51.0, 49.5), (50.5, 51.0)]

    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        window = self.window = StepScanGui()
        panel = window.parameter_panel
        panel.tabs.setCurrentIndex(
            [panel.tabs.tabText(i) for i in range(panel.tabs.count())].index("Rapid Scan")
        )
        window.simulated_rapid_point_ms = 0
        window.simulated_step_scan_ms = 0
        preview = window.image_preview
        for x, y in self.POSITIONS:
            preview.overlays.append({"type": "point", "points": [QPointF(x, y)]})
        preview._notify_points()
        # A drift reference area, as drawing one gives.
        settings = panel._reference_settings
        for name, value in dict(
            scanner_position_x=50.0, scanner_position_y=50.0, scan_area_x=1.0, scan_area_y=1.0,
            pixel_area_x=20, pixel_area_y=20, integration_time=4.9, rotation=0.0,
            mirror_position=123.0,
        ).items():
            setattr(settings, name, value)
        panel.reference_area_parameters = settings

    def tearDown(self):
        if self.window.sequence_running():
            self.window.stop_sequence()
            wait_until(lambda: not self.window.sequence_running())
        self.window.close()

    def _run(self):
        self.window.start_sequence_button.click()
        self.assertTrue(self.window.rapid_scan_running())
        wait_until(lambda: not self.window.sequence_running())

    def test_offline_without_drift_correction_measures_every_point_once(self):
        window = self.window
        window.parameter_panel.rapid_drift_enabled.setChecked(False)
        window.parameter_panel.number_of_repeats.setValue(3)
        self._run()
        sequence = window.rapid_scan_sequence
        self.assertEqual(sequence.total, 4)
        self.assertEqual(sequence.drifts, [])
        preview = window.image_preview
        self.assertEqual(preview.point_statuses(), [POINT_MEASURED] * 4)
        self.assertTrue(all(len(spectra) == 1 for spectra in window.rapid_point_repeats.values()))
        self.assertTrue(all(spectrum is not None for spectrum in preview.point_spectra()))
        self.assertEqual(window.status_field_4.text(), "Rapid scan (simulated) complete: 4 spectra")
        self.assertEqual(window.status_field_2.text(), "Measured: 4 points")
        self.assertEqual(window.start_sequence_button.text(), "Start Sequence")
        self.assertTrue(window.get_image_button.isEnabled())
        # Points can be edited again, and the tip was not moved.
        self.assertTrue(preview.overlay_editing_enabled)
        self.assertEqual(window.tip_status.text(), "Tip: —")

    def test_missing_spectra_are_reported(self):
        window = self.window
        window.parameter_panel.rapid_drift_enabled.setChecked(False)
        result = {"spectra": None, "spectrum_error": "O0A: KeyError: no pixels"}
        window.parameter_panel.rapid_averaging.setValue(1)
        with patch("step_scan_app.read_simulated_spectrum", return_value=result):
            self._run()
        self.assertEqual(
            window.status_field_4.text(), "Rapid scan (simulated): 4 of 4 spectra missing"
        )
        self.assertIn("no pixels", window.status_field_4.toolTip())
        # The points are not left measuring, and have nothing to refer to.
        self.assertEqual(window.image_preview.point_statuses(), [POINT_PENDING] * 4)
        self.assertEqual(window._points_with_spectra(range(4)), [])
        # The next complete scan clears the report.
        self._run()
        self.assertEqual(window.status_field_4.text(), "Rapid scan (simulated) complete: 4 spectra")
        self.assertEqual(window.status_field_4.toolTip(), "")
        self.assertEqual(window._points_with_spectra(range(4)), [0, 1, 2, 3])

    def test_a_wavenumber_axis_alone_is_no_spectrum(self):
        self.assertTrue(self.window._plot_spectrum({"spectra": {"Wavenumber": np.arange(4.0)}}))

    def test_the_spectrum_is_shown_after_each_averaging_run(self):
        window = self.window
        window.parameter_panel.rapid_drift_enabled.setChecked(False)
        window.parameter_panel.rapid_averaging.setValue(4)
        window.simulated_rapid_point_ms = 400
        shown, texts = [], []
        plot, set_text = StepScanGui._plot_partial_spectrum, window.status_field_2.setText

        # Recorded inside the real slot: a patched _rapid_step_partial is no
        # Qt slot, so it would run, and draw, in the worker thread.
        def record_plot(gui, name, spectra, done, total):
            plot(gui, name, spectra, done, total)
            shown.append((
                name, done, total, gui._spectrum_curves[0][0],
                gui.image_preview.point_spectra()[0], threading.current_thread(),
            ))

        def record_text(text):
            set_text(text)
            texts.append(text)

        with patch.object(StepScanGui, "_plot_partial_spectrum", record_plot), \
             patch.object(window.status_field_2, "setText", record_text):
            self._run()
        self.assertEqual({entry[5] for entry in shown}, {threading.main_thread()})
        first = [entry for entry in shown if entry[0] == shown[0][0]]
        self.assertEqual([entry[1:3] for entry in first], [(1, 4), (2, 4), (3, 4)])
        name = first[0][0]
        self.assertEqual(first[1][3], f"{name} (2/4 runs)")
        self.assertIn(f"Measuring: {name} \u00b7 run 2/4 done", texts)
        # The point gets the finished spectrum only.
        self.assertIsNone(first[2][4])
        self.assertEqual(window.image_preview.point_statuses(), [POINT_MEASURED] * 4)
        self.assertNotIn("runs", window._spectrum_curves[0][0])

    def test_a_late_partial_spectrum_does_not_replace_the_finished_one(self):
        window = self.window
        window.parameter_panel.rapid_drift_enabled.setChecked(False)
        self._run()
        curves = window._spectrum_curves
        step = SimpleNamespace(point=SimpleNamespace(key="P1", name="P1"), repeat=1)
        window._rapid_step_partial(step, SPECTRUM["spectra"], 1, 4)
        self.assertIs(window._spectrum_curves, curves)

    def test_the_live_window_follows_every_run(self):
        window = self.window
        window.parameter_panel.rapid_averaging.setValue(3)
        window.simulated_rapid_point_ms = 400
        self.assertIsNone(window.live_scan_window)
        runs, growing, original = [], [], LiveScanWindow.show_interferogram

        def record(live, data, run, total, finished):
            original(live, data, run, total, finished)
            x, y = live.interferogram_curve.getData()
            np.testing.assert_allclose(y, data["O2A"])
            entry = (run, total, y, live.interferogram_title.text(), live.run_label.text())
            (runs if finished else growing).append(entry)

        with patch.object(LiveScanWindow, "show_interferogram", record):
            self._run()
        live = window.live_scan_window
        self.assertTrue(live.isVisible())
        self.assertEqual([entry[:2] for entry in runs], [(1, 3), (2, 3), (3, 3)] * 4)
        # While a run is measured, its points so far are shown.
        self.assertTrue(growing)
        pixels = window.parameter_panel.rapid_scan_parameters()["spectral_pixels"]
        for run, total, y, title, done in growing:
            self.assertLess(y.size, pixels)
            self.assertIn(f"run {run} of 3 \u00b7 measuring, {y.size} points", title)
            self.assertEqual(done, f"{run - 1} of 3 done")
        low, high = live.interferogram_plot.getViewBox().viewRange()[0]
        self.assertLessEqual(low, 0.0)
        self.assertGreaterEqual(high, 800.0)
        # Each run replaces the one before.
        self.assertFalse(np.allclose(runs[0][2], runs[1][2]))
        self.assertTrue(runs[1][3].endswith("run 2 of 3"))
        self.assertEqual(runs[1][4], "2 of 3 done")
        self.assertEqual(live.state_label.text(), "Complete")
        self.assertIn("(4 of 4)", live.scan_label.text())
        self.assertIn("average of runs 1\u20133 of 3", live.spectrum_title.text())
        self.assertEqual((live.scan_bar.value(), live.total_bar.value()), (100, 100))
        rapid = window.parameter_panel.rapid_scan_parameters()
        labels = {name: label.text() for name, label in live.parameter_labels.items()}
        self.assertEqual(labels["Averaging"], "3 runs")
        self.assertEqual(labels["Pixels"], str(rapid["spectral_pixels"]))
        self.assertEqual(labels["Points"], "4")
        self.assertRegex(labels["Position"], r"^x \d+\.\d{3}, y \d+\.\d{3} ")
        # The points hold spectra only.
        recorded = read_simulated_spectrum(SIMULATED_SPECTRUM_FILE)["spectra"]
        for spectra in window.image_preview.point_spectra():
            self.assertLessEqual(set(spectra), set(recorded))
            self.assertEqual(np.size(spectra["O2A"]), np.size(recorded["O2A"]))

    def test_the_live_window_shows_the_chosen_channel(self):
        window = self.window
        window.parameter_panel.rapid_averaging.setValue(2)
        self._run()
        live = window.live_scan_window
        selector = live.channel_selector
        self.assertEqual([selector.itemText(i) for i in range(selector.count())], list(OPTICAL_CHANNELS))
        self.assertEqual(live.channel(), "O2A")
        recorded = read_simulated_spectrum(SIMULATED_SPECTRUM_FILE)["spectra"]
        # Also after the scan both plots change at once, to its newest data.
        selector.setCurrentText("O3P")
        np.testing.assert_allclose(live.spectrum_curve.getData()[1], recorded["O3P"])
        np.testing.assert_allclose(live.interferogram_curve.getData()[1], live._interferogram[0]["O3P"])
        self.assertTrue(live.interferogram_title.text().startswith("O3P interferogram"))
        self.assertIn("average of runs 1\u20132 of 2", live.spectrum_title.text())
        for plot in (live.interferogram_plot, live.spectrum_plot):
            self.assertEqual(plot.getAxis("left").labelText, "O3P phase")
            self.assertEqual(plot.getAxis("left").labelUnits, "rad")
        # The choice stays for the next scan; the main plot has its own.
        self._run()
        self.assertEqual(live.channel(), "O3P")
        np.testing.assert_allclose(live.spectrum_curve.getData()[1], recorded["O3P"])
        self.assertEqual(window.spectrum_channel_selector.currentText(), "O2A")
        # A channel that was not measured leaves the plot empty.
        live.show_spectrum({"Wavenumber": np.arange(4.0), "O2A": np.ones(4)}, 1, 2)
        self.assertIn("not measured", live.spectrum_title.text())
        # pyqtgraph gives None for a curve without data.
        self.assertIsNone(live.spectrum_curve.getData()[1])

    def test_a_closed_live_window_opens_again_with_the_next_scan(self):
        window = self.window
        window.parameter_panel.rapid_averaging.setValue(1)
        self._run()
        live = window.live_scan_window
        live.close()
        live.show_interferogram({"M": [0.0, 1.0], "O2A": [1.0, 2.0]}, 1, 1)
        self.assertFalse(live.isVisible())
        self._run()
        self.assertIs(window.live_scan_window, live)
        self.assertTrue(live.isVisible())
        window._toggle_theme()
        self.assertEqual(
            live.spectrum_plot.backgroundBrush().color().name(), window.theme_colors["card"]
        )
        window.close()
        self.assertFalse(live.isVisible())

    def test_measure_single_opens_the_live_window(self):
        window = self.window
        window.parameter_panel.rapid_averaging.setValue(2)
        window.simulated_single_ms = 0
        window.get_image()
        live = window.live_scan_window
        self.assertTrue(live.isVisible())
        self.assertEqual(live.state_label.text(), "Measuring")
        self.assertFalse(live.total_bar.isVisible())
        window._finish_simulated_acquisition()
        self.assertEqual(live.state_label.text(), "Complete")
        self.assertEqual(live.run_label.text(), "2 of 2 done")
        self.assertIn("run 2 of 2", live.interferogram_title.text())

    def test_offline_drift_corrected_scan_repeats_points_and_follows_drift(self):
        window = self.window
        panel = window.parameter_panel
        panel.rapid_drift_enabled.setChecked(True)
        panel.number_of_repeats.setValue(2)
        panel.reference_after_points.setValue(3)
        self._run()
        sequence = window.rapid_scan_sequence
        self.assertEqual(
            plan_text(sequence.plan), ["R", "P1", "P2", "P3", "R", "P4", "P1'", "P2'", "R", "P3'", "P4'"]
        )
        self.assertEqual(sequence.measured_points, 8)
        self.assertEqual(len(sequence.drifts), 2)
        self.assertNotEqual(sequence.correction, (0.0, 0.0))
        preview = window.image_preview
        self.assertEqual(preview.point_statuses(), [POINT_MEASURED] * 4)
        # Every point keeps both repeats and shows their average.
        self.assertEqual([len(s) for s in window.rapid_point_repeats.values()], [2, 2, 2, 2])
        spectra = preview.point_spectra()
        for repeats, shown in zip(window.rapid_point_repeats.values(), spectra):
            np.testing.assert_allclose(shown["O2A"], np.mean([r["O2A"] for r in repeats], axis=0))
        self.assertEqual(window.status_field_4.text(), "Rapid scan (simulated) complete: 8 spectra")
        x, y = sequence.correction
        self.assertEqual(window.status_field_2.text(), f"Drift correction {x:+.3f}, {y:+.3f} \u00b5m")
        # The image keeps the overview: the drift references are not shown on it.
        self.assertIsNone(window.image_preview.image_data)

    def test_each_drift_reference_is_shown_in_the_reference_rectangle(self):
        window = self.window
        panel = window.parameter_panel
        panel.rapid_drift_enabled.setChecked(True)
        panel.number_of_repeats.setValue(2)
        panel.reference_after_points.setValue(3)
        preview = window.image_preview
        shown = []
        original = preview.set_reference_image

        def record(data, channel, parameters):
            shown.append((np.array(data), channel, parameters))
            original(data, channel, parameters)

        with patch.object(preview, "set_reference_image", side_effect=record):
            self._run()
        # The three references of the plan, each in the reference area.
        self.assertEqual(len(shown), 3)
        area = panel.reference_area_parameters
        for data, channel, parameters in shown:
            self.assertEqual(channel, DRIFT_CHANNEL)
            self.assertEqual(data.ndim, 2)
            self.assertEqual(
                (parameters.scanner_position_x, parameters.scanner_position_y,
                 parameters.scan_area_x, parameters.scan_area_y),
                (area.scanner_position_x, area.scanner_position_y, area.scan_area_x, area.scan_area_y),
            )
        # The last one stays, drawn where the reference area is.
        self.assertIsNotNone(preview.reference_image)
        self.assertEqual(preview.reference_image_channel, DRIFT_CHANNEL)
        rect = preview.reference_image_rect()
        corner = preview._phys_to_screen(QPointF(49.5, 49.5))
        self.assertAlmostEqual(rect.left(), corner.x())
        self.assertAlmostEqual(rect.top(), corner.y())
        preview.grab()
        # A new rapid scan starts without it.
        panel.rapid_drift_enabled.setChecked(False)
        window.start_sequence_button.click()
        self.assertIsNone(preview.reference_image)
        wait_until(lambda: not window.sequence_running())

    def test_drift_plot_shows_the_overall_drift_after_each_reference(self):
        window = self.window
        panel = window.parameter_panel
        # The plot sits in the Drift correction parameters group.
        group = panel.rapid_drift.parentWidget()
        self.assertEqual(group.title(), "Drift correction parameters")
        self.assertEqual(set(panel.rapid_drift_curves), {"x", "y"})
        self.assertEqual(panel.rapid_drift_plot.getPlotItem().getAxis("bottom").labelText, "Drift reference")
        panel.rapid_drift_enabled.setChecked(True)
        panel.number_of_repeats.setValue(2)
        panel.reference_after_points.setValue(3)
        self._run()
        sequence = window.rapid_scan_sequence
        # One point per drift: references 1 and 2 (none for the first).
        expected = [(number, x, y) for number, (x, y) in enumerate(sequence.drifts, start=1)]
        self.assertEqual(panel.rapid_drifts(), expected)
        x, y = panel.rapid_drift_curves["x"].getData(), panel.rapid_drift_curves["y"].getData()
        np.testing.assert_allclose(x[0], [1, 2])
        overall = np.cumsum(sequence.drifts, axis=0)
        np.testing.assert_allclose(x[1], overall[:, 0])
        np.testing.assert_allclose(y[1], overall[:, 1])
        # The last overall drift is the drift correction of the scan.
        np.testing.assert_allclose(panel.overall_rapid_drift()[-1], sequence.correction, atol=1e-12)
        # The Step Scan plot is left alone.
        self.assertEqual(panel.sequence_drifts(), [])

        # A new rapid scan starts an empty plot.
        panel.rapid_drift_enabled.setChecked(False)
        window.start_sequence_button.click()
        self.assertEqual(panel.rapid_drifts(), [])
        wait_until(lambda: not window.sequence_running())

    def test_no_points_shows_a_warning(self):
        window = self.window
        window.image_preview.clear_overlays()
        window.image_preview._notify_points()
        with patch("step_scan_app.QMessageBox.warning") as warning:
            window.start_sequence_button.click()
        warning.assert_called_once()
        self.assertIn("Add measurement points", warning.call_args.args[2])
        self.assertFalse(window.sequence_running())

    def test_drift_correction_without_reference_area_shows_error(self):
        window = self.window
        window.parameter_panel.rapid_drift_enabled.setChecked(True)
        window.parameter_panel.clear_reference_area()
        with patch("step_scan_app.QMessageBox.critical") as critical:
            window.start_sequence_button.click()
        critical.assert_called_once()
        self.assertIn("drift reference area", critical.call_args.args[2])
        self.assertFalse(window.sequence_running())

    def test_stop_sequence_stops_and_resets_the_measuring_point(self):
        window = self.window
        window.simulated_rapid_point_ms = 5000
        window.start_sequence_button.click()
        wait_until(lambda: window.status_field_2.text().startswith("Measuring"))
        self.assertEqual(window.start_sequence_button.text(), "Stop Sequence")
        self.assertFalse(window.get_image_button.isEnabled())
        self.assertFalse(window.image_preview.overlay_editing_enabled)
        window.start_sequence_button.click()
        wait_until(lambda: not window.sequence_running(), timeout=3)
        self.assertEqual(
            window.status_field_4.text(), "Rapid scan (simulated) stopped after 0/4 spectra"
        )
        self.assertEqual(window.image_preview.point_statuses(), [POINT_PENDING] * 4)
        self.assertEqual(window.start_sequence_button.text(), "Start Sequence")

    def test_point_deleted_during_the_scan_is_skipped(self):
        window = self.window
        window.simulated_rapid_point_ms = 300
        window.start_sequence_button.click()
        wait_until(lambda: window.status_field_2.text().startswith("Measuring"))
        window.image_preview.delete_points([3])
        wait_until(lambda: not window.sequence_running())
        sequence = window.rapid_scan_sequence
        self.assertEqual(sequence.measured_points, 3)
        self.assertEqual(len(sequence.skipped), 1)
        self.assertEqual(window.image_preview.point_statuses(), [POINT_MEASURED] * 3)

    def test_connected_scan_uses_instrument_and_reference_area(self):
        window = self.window
        panel = window.parameter_panel
        panel.rapid_drift_enabled.setChecked(True)
        panel.number_of_repeats.setValue(1)
        panel.reference_after_points.setValue(2)
        data, _ = read_simulated_overview(SIMULATED_OVERVIEW_FILE, StepScanParameters())
        point_scanners, reference_scanners = [], []

        def make_points(handler, context, rapid, rotation=0.0):
            scanner = FakePointScanner()
            scanner.rapid = rapid
            point_scanners.append(scanner)
            return scanner

        def make_reference(handler, context, parameters):
            scanner = FakePointScanner([{"M1A": data["M1A"][:20, :20]}] * 10)
            scanner.parameters = parameters
            reference_scanners.append(scanner)
            return scanner

        context = Mock()
        context.Logic.IsApproachingSample = False
        context.Logic.IsInContactWithSample = True
        window.handler, window.context = Mock(), context
        tip = Mock()
        window.approach_sample = tip.approach
        window.connected = True
        try:
            with patch("step_scan_app.MicroscopeRapidScanner", side_effect=make_points), \
                 patch("step_scan_app.MicroscopeStepScanner", side_effect=make_reference):
                self._run()
        finally:
            window.connected = False
        points, = point_scanners
        reference, = reference_scanners
        self.assertEqual([(s.x, s.y) for s in points.steps], self.POSITIONS)
        self.assertEqual(points.rapid["spectral_pixels"], panel.rapid_pixels_spectral_bandwidth.value())
        self.assertEqual(
            (reference.parameters.scan_area_x, reference.parameters.pixel_area_x,
             reference.parameters.mirror_position),
            (1.0, 20, 123.0),
        )
        # R P1 P2 R P3 P4: two references, centred on the reference area.
        self.assertEqual([(s.x, s.y) for s in reference.steps], [(50.0, 50.0)] * 2)
        tip.approach.assert_not_called()
        self.assertEqual(window.status_field_4.text(), "Rapid scan complete: 4 spectra")

    def test_connected_scan_out_of_contact_does_not_start(self):
        window = self.window
        context = Mock()
        context.Logic.IsApproachingSample = False
        context.Logic.IsInContactWithSample = False
        context.Microscope.IsRegulatorOutputEnabled = False
        window.handler, window.context = Mock(), context
        window.connected = True
        try:
            with patch("step_scan_app.QMessageBox.critical") as critical, \
                 patch("step_scan_app.MicroscopeRapidScanner") as scanner:
                window.start_sequence_button.click()
        finally:
            window.connected = False
        critical.assert_called_once()
        self.assertIn("out of contact", critical.call_args.args[2])
        scanner.assert_not_called()
        self.assertFalse(window.sequence_running())


if __name__ == "__main__":
    unittest.main()
