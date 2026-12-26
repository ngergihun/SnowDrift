import os
import threading
import time
import unittest
from dataclasses import replace
from unittest.mock import MagicMock, Mock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
from PySide6.QtWidgets import QApplication
from scipy.ndimage import shift as shift_image

from step_scan_app import (
    SIMULATED_OVERVIEW_FILE,
    STEP_SCAN_TAB,
    StepScanGui,
    StepScanParameters,
    NoReferenceAreaError,
    StepScanSequenceWorker,
    format_hms,
    read_simulated_overview,
)
from step_scan_sequence import (
    DriftCorrectedStepScan,
    MicroscopeStepScanner,
    SimulatedStepScanner,
    StepScanImage,
    StepScanStopped,
    estimated_duration,
    image_to_stage,
    measure_drift,
    spectral_bandwidth,
    spectral_resolution,
    step_scan_positions,
)


# The position functions of DriftCorrectedStepscan.ipynb, to compare with.
def notebook_linspace(start, stop, num):
    step = (stop - start) / (num - 1)
    result = [start + step * i for i in range(num)]
    result[-1] = stop
    return result, step


def simulated_image():
    return read_simulated_overview(SIMULATED_OVERVIEW_FILE, StepScanParameters(name="Sample1"))


def wait_until(condition, timeout=10.0):
    # Not QTest.qWait: it holds the GIL and starves the worker thread.
    deadline = time.monotonic() + timeout
    while not condition():
        if time.monotonic() > deadline:
            raise AssertionError("Timed out waiting")
        QApplication.processEvents()
        time.sleep(0.01)
    QApplication.processEvents()


class StepScanPositionTests(unittest.TestCase):
    def test_positions_are_on_the_full_interferogram_grid(self):
        # (IFG start = high, IFG end = low, steps, restart from = newhigh, restart end = newlow)
        for high, low, steps, newhigh, newlow in (
            (800, 0, 800, 800, 0),
            (800, 0, 800, 400, 0),
            (700, 100, 401, 700, 100),
            (600, 10, 57, 333, 20),
            (0, 800, 81, 100, 300),
        ):
            with self.subTest(high=high, low=low, steps=steps, newhigh=newhigh, newlow=newlow):
                grid, notebook_step = notebook_linspace(high, low, steps)
                positions, step = step_scan_positions(high, low, steps, newhigh, newlow)
                self.assertAlmostEqual(step, notebook_step)
                # Equal steps, all on the grid, all within the restart range.
                np.testing.assert_allclose(np.diff(positions), step)
                lower, upper = sorted((newhigh, newlow))
                self.assertTrue(all(lower - 1e-9 <= p <= upper + 1e-9 for p in positions))
                expected = [p for p in grid if lower - 1e-9 <= p <= upper + 1e-9]
                np.testing.assert_allclose(positions, expected)

    def test_restart_from_the_middle_keeps_steps_equal(self):
        # Formerly the last step was 1.5 um here: 400 um is 399.5 steps.
        positions, step = step_scan_positions(800, 0, 800, 400, 0)
        self.assertEqual(len(positions), 400)
        self.assertAlmostEqual(positions[0], 800 - 400 * 800 / 799)
        self.assertEqual(positions[-1], 0)
        np.testing.assert_allclose(np.diff(positions), step)

    def test_restart_beyond_the_ifg_range_extends_the_grid(self):
        positions, step = step_scan_positions(800, 0, 801, 805, 795)
        self.assertEqual(step, -1)
        np.testing.assert_allclose(positions, range(805, 794, -1))

    def test_whole_steps_are_not_lost_to_rounding(self):
        positions, step = step_scan_positions(800, 0, 800, 800, 0)
        self.assertEqual(len(positions), 800)
        self.assertEqual(positions[0], 800)
        self.assertEqual(positions[-1], 0)

    def test_single_position_when_restart_range_is_one_grid_position(self):
        positions, _ = step_scan_positions(800, 0, 801, 300, 300)
        self.assertEqual(positions, [300])

    def test_invalid_sequences_raise(self):
        for arguments in (
            (800, 0, 1, 800, 0),
            (400, 400, 100, 400, 0),
            (800, 0, 100, 0, 800),
            # No grid position between 300.1 and 300.2 (step 1 um).
            (800, 0, 801, 300.2, 300.1),
        ):
            with self.subTest(arguments=arguments), self.assertRaises(ValueError):
                step_scan_positions(*arguments)


class SpectralInfoTests(unittest.TestCase):
    def test_resolution_is_one_over_twice_the_ifg_length(self):
        self.assertAlmostEqual(spectral_resolution(800, 0), 6.25)
        self.assertAlmostEqual(spectral_resolution(0, 400), 12.5)
        with self.assertRaises(ValueError):
            spectral_resolution(5, 5)

    def test_bandwidth_is_a_quarter_over_the_step(self):
        self.assertAlmostEqual(spectral_bandwidth(-1.0), 2500.0)
        self.assertAlmostEqual(spectral_bandwidth(0.5), 5000.0)
        with self.assertRaises(ValueError):
            spectral_bandwidth(0)

    def test_estimated_duration(self):
        self.assertAlmostEqual(estimated_duration(401, 67, 67, 9.8, purge_minutes=1), 2 * 401 * 67 * 67 * 0.0098 + 60)

    def test_format_hms(self):
        self.assertEqual(format_hms(0), "0:00:00")
        self.assertEqual(format_hms(299.2), "0:05:00")
        self.assertEqual(format_hms(17641), "4:54:01")


class DriftTests(unittest.TestCase):
    def test_measure_drift_in_micrometres(self):
        data, parameters = simulated_image()
        reference = data["M1A"]
        pixel = parameters.scan_area_x / reference.shape[1]
        # The sample appears 2 px right (+x) and 3 px up (+y, rows).
        moved = shift_image(reference, (3, 2), order=1, mode="nearest")
        (drift_x, drift_y), error = measure_drift(reference, moved, parameters)
        self.assertAlmostEqual(drift_x, -2 * pixel, delta=0.2 * pixel)
        self.assertAlmostEqual(drift_y, -3 * pixel, delta=0.2 * pixel)
        self.assertTrue(np.isfinite(error))

    def test_image_to_stage_rotation(self):
        np.testing.assert_allclose(image_to_stage((1.0, 0.0), 0), (1.0, 0.0), atol=1e-12)
        # Counter-clockwise: the image x axis points along stage +y at 90 deg.
        np.testing.assert_allclose(image_to_stage((1.0, 0.0), 90), (0.0, 1.0), atol=1e-12)
        np.testing.assert_allclose(image_to_stage((0.0, 1.0), 90), (-1.0, 0.0), atol=1e-12)
        np.testing.assert_allclose(
            image_to_stage((1.0, 0.0), 30), (np.cos(np.pi / 6), 0.5), atol=1e-12
        )

    def test_measure_drift_on_rotated_scan_is_in_stage_coordinates(self):
        data, parameters = simulated_image()
        reference = data["M1A"]
        pixel = parameters.scan_area_x / reference.shape[1]
        # Shifted 2 px along the image x axis (columns).
        moved = shift_image(reference, (0, 2), order=1, mode="nearest")
        for rotation, expected in ((0, (-2, 0)), (90, (0, -2)), (180, (2, 0)), (270, (0, 2))):
            with self.subTest(rotation=rotation):
                (drift_x, drift_y), _ = measure_drift(
                    reference, moved, replace(parameters, rotation=rotation)
                )
                self.assertAlmostEqual(drift_x, expected[0] * pixel, delta=0.2 * pixel)
                self.assertAlmostEqual(drift_y, expected[1] * pixel, delta=0.2 * pixel)

    def test_measure_drift_rejects_different_sizes(self):
        parameters = StepScanParameters()
        with self.assertRaises(ValueError):
            measure_drift(np.zeros((4, 4)), np.zeros((4, 5)), parameters)


class DriftCorrectedStepScanTests(unittest.TestCase):
    def test_sequence_follows_the_simulated_drift(self):
        data, parameters = simulated_image()
        scanner = SimulatedStepScanner(data, parameters, scan_seconds=0)
        positions, _ = step_scan_positions(800, 0, 800, 800, 780)
        started, measured = [], []
        sequence = DriftCorrectedStepScan(parameters, positions, scanner)
        sequence.run(on_started=started.append, on_measured=lambda image, data: measured.append(image))

        self.assertEqual(sequence.total, len(positions) + 1)
        self.assertEqual([image.index for image in measured], list(range(sequence.total)))
        # The drift reference and the first image are both at the first position.
        self.assertEqual(
            [image.mirror_position for image in measured], [positions[0]] + positions
        )
        self.assertEqual(measured[0].name, "Sample1_StepScan_WL_0_800.000_um")
        self.assertEqual(
            measured[-1].name, f"Sample1_StepScan_WL_{len(positions)}_{positions[-1]:.3f}_um"
        )
        self.assertIsNone(measured[0].drift)
        self.assertEqual(len(sequence.drifts), len(positions))
        self.assertEqual(len(sequence.center_positions), sequence.total)
        self.assertEqual(len(sequence.start_times), len(positions))
        self.assertEqual(started, measured)
        # The image centre follows the sample to within the last image's drift.
        start = np.array(sequence.center_positions[0])
        moved = np.array(sequence.center_positions[-1]) - start
        np.testing.assert_allclose(moved, scanner.drift, atol=0.03)
        self.assertGreater(np.linalg.norm(scanner.drift), 0.05)

    def test_sequence_follows_the_drift_on_rotated_scans(self):
        data, parameters = simulated_image()
        positions, _ = step_scan_positions(800, 0, 801, 800, 770)
        for rotation in (30.0, 90.0, 225.0):
            with self.subTest(rotation=rotation):
                rotated = replace(parameters, rotation=rotation)
                scanner = SimulatedStepScanner(data, rotated, scan_seconds=0)
                sequence = DriftCorrectedStepScan(rotated, positions, scanner).run()
                moved = np.subtract(sequence.center_positions[-1], sequence.center_positions[0])
                np.testing.assert_allclose(moved, scanner.drift, atol=0.03)
                self.assertGreater(np.linalg.norm(scanner.drift), 0.1)

    def test_unrotated_correction_loses_a_rotated_sample(self):
        # Without turning the drift by the rotation, a 90 deg scan corrects
        # the wrong axis and the sample runs away.
        data, parameters = simulated_image()
        rotated = replace(parameters, rotation=90.0)
        positions, _ = step_scan_positions(800, 0, 801, 800, 770)
        scanner = SimulatedStepScanner(data, rotated, scan_seconds=0)
        unrotated = lambda reference, image, p: measure_drift(reference, image, replace(p, rotation=0))
        sequence = DriftCorrectedStepScan(rotated, positions, scanner, align=unrotated).run()
        moved = np.subtract(sequence.center_positions[-1], sequence.center_positions[0])
        self.assertGreater(np.linalg.norm(moved - scanner.drift), 0.05)

    def test_stop_ends_before_the_next_image(self):
        data, parameters = simulated_image()
        scanner = SimulatedStepScanner(data, parameters, scan_seconds=0)
        sequence = DriftCorrectedStepScan(parameters, [800, 799, 798, 797], scanner)
        stop = threading.Event()

        def measured(image, data):
            if image.index == 1:
                stop.set()

        with self.assertRaises(StepScanStopped):
            sequence.run(stop, on_measured=measured)
        self.assertEqual(sequence.measured, 2)

    def test_missing_drift_channel_fails(self):
        parameters = StepScanParameters()
        sequence = DriftCorrectedStepScan(parameters, [800], lambda image: {"Z": np.zeros((3, 3))})
        with self.assertRaisesRegex(RuntimeError, "M1A"):
            sequence.run()

    def test_name_without_sequence_name(self):
        sequence = DriftCorrectedStepScan(StepScanParameters(), [12.5], Mock())
        self.assertEqual(sequence.image_name(3, 12.5), "StepScan_WL_3_12.500_um")


class MicroscopeStepScannerTests(unittest.TestCase):
    def _scanner(self):
        context = MagicMock()
        context.Logic.DefaultScanParameters.Spawn.return_value.LaserSourceTargetWavelength = 9.5
        parameters = StepScanParameters(
            scan_area_x=1.5, scan_area_y=2.5, pixel_area_x=30, pixel_area_y=40,
            integration_time=4.2, rotation=90,
        )
        return MicroscopeStepScanner("handler", context, parameters), context

    def _image(self):
        return StepScanImage(
            index=2, total=5, mirror_position=798.5, center_x=50.25, center_y=49.75, name="S_2",
        )

    def test_scan_at_image_position_and_mirror_position(self):
        scanner, context = self._scanner()
        measurement = MagicMock()
        measurement.__enter__.return_value = measurement
        measurement.is_completed = True
        measurement.data = {"M1A": np.ones((2, 2))}
        with patch("scan_control.CustomWhiteLightScan", return_value=measurement) as factory, \
             patch("scan_control.ScanProgressMonitor"):
            data = scanner(self._image())
        self.assertIs(data, measurement.data)
        factory.assert_called_once()
        args, kwargs = factory.call_args
        self.assertEqual(args, ("handler", 798.5))
        self.assertEqual(kwargs["Name"], "S_2")
        self.assertEqual((kwargs["PhysicalOffsetX"], kwargs["PhysicalOffsetY"]), (50.25, 49.75))
        self.assertEqual((kwargs["PhysicalSizeX"], kwargs["PhysicalSizeY"]), (1.5, 2.5))
        self.assertEqual(
            (kwargs["TargetResolutionWidth"], kwargs["TargetResolutionHeight"]), (30, 40)
        )
        self.assertAlmostEqual(kwargs["Angle"], np.pi / 2)
        self.assertEqual(kwargs["TargetMillisecondsPerPixel"], 4.2)
        self.assertEqual(kwargs["LaserSourceTargetWavelength"], 9.5)
        measurement.scan.assert_called_once()
        measurement.wait_for_scan.assert_called_once()

    def test_reports_the_image_while_it_is_measured(self):
        scanner, context = self._scanner()
        measurement = MagicMock()
        measurement.__enter__.return_value = measurement
        reports, image = [], self._image()
        scanner.partial = lambda *report: reports.append(report)
        with patch("scan_control.CustomWhiteLightScan", return_value=measurement), \
             patch("scan_control.ScanProgressMonitor"), \
             patch("scan_control.LiveImageMonitor") as monitor:
            # It watches before the scan starts.
            measurement.scan.side_effect = lambda: monitor.return_value.__enter__.assert_called_once()
            scanner(image)
        self.assertIs(monitor.call_args.args[0], context)
        monitor.call_args.args[1]("so far")
        self.assertEqual(reports, [(image, "so far")])
        measurement.scan.assert_called_once()

    def test_simulated_scan_builds_up_the_measured_image(self):
        parameters = StepScanParameters()
        data = {"M1A": np.random.default_rng(1).random((20, 20))}
        scanner, reports = SimulatedStepScanner(data, parameters, scan_seconds=0.6), []
        scanner.partial = lambda *report: reports.append(report)
        image = self._image()
        result = scanner(image)["M1A"]
        self.assertGreaterEqual(len(reports), 2)
        counts = []
        for reported, partial in reports:
            self.assertIs(reported, image)
            measured = np.isfinite(partial["M1A"])
            counts.append(measured.sum())
            np.testing.assert_array_equal(partial["M1A"][measured], result[measured])
        self.assertEqual(counts, sorted(set(counts)))
        self.assertLess(counts[-1], result.size)

    def test_incomplete_scan_fails(self):
        scanner, _ = self._scanner()
        measurement = MagicMock()
        measurement.__enter__.return_value = measurement
        measurement.is_completed = False
        with patch("scan_control.CustomWhiteLightScan", return_value=measurement), \
             patch("scan_control.ScanProgressMonitor"), \
             self.assertRaisesRegex(RuntimeError, "did not complete"):
            scanner(self._image())

    def test_cancel_cancels_the_running_scan(self):
        scanner, _ = self._scanner()
        measurement = MagicMock()
        measurement.__enter__.return_value = measurement
        measurement.wait_for_scan.side_effect = lambda: scanner.cancel()
        with patch("scan_control.CustomWhiteLightScan", return_value=measurement), \
             patch("scan_control.ScanProgressMonitor"), \
             self.assertRaises(StepScanStopped):
            scanner(self._image())
        measurement.cancel_scan.assert_called_once()
        with self.assertRaises(StepScanStopped):
            scanner(self._image())


class FakeScanner:
    def __init__(self, data, fail_at=None):
        self.data = data
        self.fail_at = fail_at
        self.progress = None
        self.images = []
        self.cancelled = False

    def __call__(self, image):
        if image.index == self.fail_at:
            raise RuntimeError("Scan broke")
        self.images.append(image)
        if self.progress:
            self.progress(0.5, 1.0)
        return self.data

    def cancel(self):
        self.cancelled = True


class StepScanWorkerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def _worker(self, scanner, **kwargs):
        worker = StepScanSequenceWorker(StepScanParameters(), [800, 799], scanner, **kwargs)
        events = []
        for name in ("completed", "stopped", "failed", "finished"):
            getattr(worker, name).connect(lambda *args, name=name: events.append((name, args)))
        progress = []
        worker.progress.connect(lambda *args: progress.append(args))
        return worker, events, progress

    def test_measures_all_images(self):
        scanner = FakeScanner({"M1A": np.random.default_rng(1).random((8, 8))})
        worker, events, progress = self._worker(scanner)
        worker.run()
        self.assertEqual([name for name, _ in events], ["completed", "finished"])
        self.assertIs(events[0][1][0], worker.sequence)
        self.assertEqual(len(scanner.images), 3)
        self.assertEqual(progress[-1][0], 1.0)

    def test_failure_is_reported(self):
        scanner = FakeScanner({"M1A": np.ones((4, 4))}, fail_at=1)
        worker, events, _ = self._worker(scanner)
        worker.run()
        self.assertEqual(events[0], ("failed", ("Scan broke",)))

    def test_stop_during_purge(self):
        scanner = FakeScanner({"M1A": np.ones((4, 4))})
        worker, events, _ = self._worker(scanner, purge_seconds=60)
        purging = []
        worker.purging.connect(purging.append)
        threading.Timer(0.05, worker.request_stop).start()
        worker.run()
        self.assertTrue(purging and purging[0] > 59)
        self.assertEqual(scanner.images, [])
        self.assertTrue(scanner.cancelled)
        self.assertEqual([name for name, _ in events], ["stopped", "finished"])


class StepScanGuiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.window = StepScanGui()
        panel = self.window.parameter_panel
        panel.tabs.setCurrentIndex(
            [panel.tabs.tabText(i) for i in range(panel.tabs.count())].index(STEP_SCAN_TAB)
        )
        panel.ifg_start_pos.setValue(800)
        panel.ifg_end_pos.setValue(0)
        panel.num_scans.setValue(801)
        panel.restart_ifg_start_pos.setValue(800)
        panel.restart_ifg_end_pos.setValue(797)
        # The step scan measures only with a drift reference area.
        self._set_reference_area()

    def tearDown(self):
        # A test may leave a measurement running: do not ask.
        with patch.object(StepScanGui, "_confirm_abort_and_quit", return_value=True):
            self.window.close()

    def _set_reference_area(self):
        """Select a reference area as drawing one does: the Drift reference
        fields' parameters become the reference area."""
        panel = self.window.parameter_panel
        settings = panel._reference_settings
        for name, value in dict(
            scanner_position_x=48.5, scanner_position_y=51.25, scan_area_x=0.4,
            scan_area_y=0.6, pixel_area_x=20, pixel_area_y=30, integration_time=4.9,
            rotation=15.0, mirror_position=123.0,
        ).items():
            setattr(settings, name, value)
        panel.reference_area_parameters = settings

    @staticmethod
    def _context_in_contact(contact=True):
        context = Mock()
        context.Logic.IsApproachingSample = False
        context.Logic.IsInContactWithSample = contact
        context.Microscope.IsRegulatorOutputEnabled = contact
        return context

    def test_step_scan_out_of_contact_shows_error_and_does_not_start(self):
        window = self.window
        window.handler, window.context = Mock(), self._context_in_contact(False)
        window.connected = True
        try:
            with patch("step_scan_app.QMessageBox.critical") as critical, \
                 patch("step_scan_app.MicroscopeStepScanner") as scanner:
                window.start_sequence_button.click()
        finally:
            window.connected = False
        critical.assert_called_once()
        self.assertIn("out of contact", critical.call_args.args[2])
        scanner.assert_not_called()
        self.assertFalse(window.step_scan_running())
        self.assertEqual(window.status_field_4.text(), "Tip out of contact")
        self.assertEqual(window.start_sequence_button.text(), "Start Sequence")

    def test_info_box_shows_sequence_from_the_fields(self):
        panel = self.window.parameter_panel
        self.assertEqual(panel.step_scan_positions()[0], [800, 799, 798, 797])
        self.assertEqual(panel.info_positions.text(), "4 + 1 reference \u00b7 800.000 \u2192 797.000 um")
        self.assertEqual(panel.info_step.text(), "1.0000 um")
        # 1 / (2 x 800 um) = 6.25 cm^-1; 1 / (2 x 1 um) / 2 = 2500 cm^-1.
        self.assertEqual(panel.info_resolution.text(), "6.25 cm\u207b\u00b9")
        self.assertEqual(panel.info_bandwidth.text(), "2500 cm\u207b\u00b9")
        self.assertEqual(panel.info_image.text(), "20 \u00d7 30 px \u00b7 4.9 ms \u00b7 15\u00b0")
        self.assertTrue(panel.info_message.isHidden())

        # Restart range running against the IFG range (800 -> 0).
        panel.restart_ifg_start_pos.setValue(797)
        panel.restart_ifg_end_pos.setValue(800)
        self.assertIn("same direction", panel.info_message.text())
        self.assertFalse(panel.info_message.isHidden())
        self.assertEqual(panel.info_resolution.text(), "\u2014")

    def test_info_box_without_reference_area(self):
        panel = self.window.parameter_panel
        panel.clear_reference_area()
        # The interferogram is known, the image and its time are not.
        self.assertEqual(panel.info_resolution.text(), "6.25 cm\u207b\u00b9")
        self.assertEqual(panel.info_image.text(), "No drift reference area")
        self.assertEqual(panel.info_duration.text(), "\u2014")
        self.assertIn("drift reference area", panel.info_message.text())
        self.assertFalse(panel.info_message.isHidden())
        self.assertIsNone(panel.sequence_info()["seconds"])

    def test_image_settings_come_only_from_reference_area(self):
        panel = self.window.parameter_panel
        # Overview scan parameters, which the step scan must not use.
        panel.scanner_position_x.setValue(50.75)
        panel.scan_area_x.setValue(2.0)
        panel.pixel_area_x.setValue(67)
        panel.rotation.setValue(42)
        parameters = panel.step_scan_image_parameters()
        self.assertEqual(
            (
                parameters.scanner_position_x, parameters.scanner_position_y,
                parameters.scan_area_x, parameters.scan_area_y,
                parameters.pixel_area_x, parameters.pixel_area_y,
                parameters.integration_time, parameters.rotation,
            ),
            (48.5, 51.25, 0.4, 0.6, 20, 30, 4.9, 15.0),
        )
        # The step-scan settings stay.
        self.assertEqual(parameters.ifg_start_pos, 800)
        self.assertEqual(parameters.restart_ifg_end_pos, 797)
        panel.clear_reference_area()
        with self.assertRaises(NoReferenceAreaError):
            panel.step_scan_image_parameters()

    def test_no_reference_area_shows_error_and_does_not_start(self):
        window = self.window
        window.parameter_panel.clear_reference_area()
        with patch("step_scan_app.QMessageBox.critical") as critical:
            window.start_sequence_button.click()
        critical.assert_called_once()
        self.assertIn("drift reference area", critical.call_args.args[2])
        self.assertFalse(window.step_scan_running())
        self.assertEqual(window.status_field_4.text(), "Select a drift reference area")
        self.assertEqual(window.start_sequence_button.text(), "Start Sequence")

    def test_no_reference_area_does_not_start_when_connected(self):
        window = self.window
        window.parameter_panel.clear_reference_area()
        window.handler, window.context = Mock(), Mock()
        window.connected = True
        try:
            with patch("step_scan_app.QMessageBox.critical") as critical, \
                 patch("step_scan_app.MicroscopeStepScanner") as scanner:
                window.start_sequence_button.click()
        finally:
            window.connected = False
        critical.assert_called_once()
        scanner.assert_not_called()
        self.assertFalse(window.step_scan_running())

    def test_estimated_time_follows_reference_area_and_purge(self):
        panel = self.window.parameter_panel
        panel.purge_delay.setValue(0)
        # 5 images of 20 x 30 px at 4.9 ms, back and forth.
        expected = 2 * 5 * 20 * 30 * 4.9 / 1000
        self.assertAlmostEqual(panel.sequence_info()["seconds"], expected)
        panel.purge_delay.setValue(2)
        self.assertAlmostEqual(panel.sequence_info()["seconds"], expected + 120)
        self.assertEqual(panel.info_duration.text(), format_hms(expected + 120))
        # The overview scan does not change it.
        panel.pixel_area_x.setValue(100)
        self.assertAlmostEqual(panel.sequence_info()["seconds"], expected + 120)
        # The reference area's pixels do.
        panel.drift_reference_pixel_area_x.setValue(40)
        self.assertAlmostEqual(
            panel.sequence_info()["seconds"], 2 * 5 * 40 * 30 * 4.9 / 1000 + 120
        )

    def test_offline_step_scan_runs_simulated_sequence(self):
        window = self.window
        window.simulated_step_scan_ms = 20
        window.start_sequence_button.click()
        self.assertTrue(window.step_scan_running())
        self.assertEqual(window.start_sequence_button.text(), "Stop Sequence")
        self.assertFalse(window.get_image_button.isEnabled())
        wait_until(lambda: not window.step_scan_running())

        sequence = window.step_scan_sequence
        self.assertEqual(sequence.measured, 5)
        self.assertEqual(sequence.positions, [800, 799, 798, 797])
        self.assertEqual(
            window.status_field_4.text(), "Step-scan sequence (simulated) complete: 5 images"
        )
        self.assertEqual(window.start_sequence_button.text(), "Start Sequence")
        self.assertTrue(window.get_image_button.isEnabled())
        # The sequence does not move the tip.
        self.assertEqual(window.tip_status.text(), "Tip: \u2014")
        # The first image is centred on the reference area, the last one is
        # shown where it was measured.
        first, last = sequence.images[0], sequence.images[-1]
        self.assertEqual((first.center_x, first.center_y), (48.5, 51.25))
        shown = window.image_preview.image_parameters
        self.assertEqual((shown.scanner_position_x, shown.scanner_position_y), (last.center_x, last.center_y))
        self.assertEqual(shown.mirror_position, 797)
        self.assertIsNotNone(window.image_preview.image_data)
        self.assertFalse(window.sequence_running())

    def test_drift_plot_follows_the_sequence(self):
        window = self.window
        panel = window.parameter_panel
        self.assertEqual(set(panel.drift_curves), {"x", "y"})
        window.simulated_step_scan_ms = 0
        window.start_sequence_button.click()
        wait_until(lambda: not window.step_scan_running())
        sequence = window.step_scan_sequence
        # One point per drift: before images 1..4 (none before the reference).
        expected = [
            (image.index, image.drift[0], image.drift[1]) for image in sequence.images[1:]
        ]
        self.assertEqual(panel.sequence_drifts(), expected)
        x, y = panel.drift_curves["x"].getData(), panel.drift_curves["y"].getData()
        np.testing.assert_allclose(x[0], [1, 2, 3, 4])
        # The plot shows the overall drift: the sum of the drifts so far.
        overall = np.cumsum(sequence.drifts, axis=0)
        np.testing.assert_allclose(x[1], overall[:, 0])
        np.testing.assert_allclose(y[1], overall[:, 1])
        np.testing.assert_allclose(panel.overall_sequence_drift(), overall)
        # It is how far the image centre has moved to follow the sample.
        np.testing.assert_allclose(
            -overall[-1],
            np.subtract(sequence.center_positions[-1], sequence.center_positions[0]),
            atol=1e-9,
        )

        # x is refitted after every new drift, also after zooming.
        view = panel.sequence_drift_plot.getViewBox()
        view.setXRange(0, 1.5, padding=0)
        self.assertFalse(view.autoRangeEnabled()[0])
        panel.add_sequence_drift(5, (0.001, -0.002))
        self.assertTrue(view.autoRangeEnabled()[0])
        view.updateAutoRange()
        low, high = view.viewRange()[0]
        self.assertLessEqual(low, 1)
        self.assertGreaterEqual(high, 5)

        # A new sequence starts an empty plot.
        window.simulated_step_scan_ms = 5000
        window.start_sequence_button.click()
        self.assertEqual(panel.sequence_drifts(), [])
        window.start_sequence_button.click()
        wait_until(lambda: not window.step_scan_running(), timeout=3)

    def test_stop_sequence_stops_the_step_scan(self):
        window = self.window
        window.simulated_step_scan_ms = 5000
        window.start_sequence_button.click()
        wait_until(lambda: window.status_field_2.text().startswith("Drift reference"))
        window.start_sequence_button.click()
        wait_until(lambda: not window.step_scan_running(), timeout=3)
        self.assertEqual(
            window.status_field_4.text(), "Step-scan sequence (simulated) stopped after 0/5 images"
        )
        self.assertEqual(window.start_sequence_button.text(), "Start Sequence")

    def test_running_step_scan_can_be_stopped_from_the_overview_tab(self):
        window = self.window
        panel = window.parameter_panel
        window.simulated_step_scan_ms = 5000
        window.start_sequence_button.click()
        wait_until(lambda: window.status_field_2.text().startswith("Drift reference"))
        panel.tabs.setCurrentIndex(0)
        self.assertEqual(panel.active_tab_name(), "Overview Map")
        self.assertFalse(window.get_image_button.isEnabled())
        self.assertTrue(window.start_sequence_button.isEnabled())
        window.start_sequence_button.click()
        self.assertFalse(window.start_sequence_button.isEnabled())
        wait_until(lambda: not window.step_scan_running(), timeout=3)
        # Finished on the Overview tab: Start Sequence is unavailable there.
        self.assertEqual(window.start_sequence_button.text(), "Start Sequence")
        self.assertFalse(window.start_sequence_button.isEnabled())
        panel.tabs.setCurrentIndex(2)
        self.assertTrue(window.start_sequence_button.isEnabled())
        self.assertTrue(window.get_image_button.isEnabled())

    def test_measure_single_offline_shows_drift_reference_image(self):
        window = self.window
        window.simulated_single_ms = 20
        window.get_image_button.click()
        self.assertTrue(window.simulation_running())
        self.assertFalse(window.get_image_button.isEnabled())
        wait_until(lambda: not window.simulation_running())

        self.assertEqual(
            window.status_field_4.text(), "Measure Single (drift reference) (simulated) complete"
        )
        self.assertTrue(window.get_image_button.isEnabled())
        self.assertIsNotNone(window.image_preview.image_data)
        shown = window.image_preview.image_parameters
        # Centred on the reference area, with its own mirror position.
        self.assertEqual((shown.scanner_position_x, shown.scanner_position_y), (48.5, 51.25))
        self.assertEqual(shown.mirror_position, 123.0)
        # Not a spectrum, and no step-scan sequence.
        self.assertFalse(window._measurement_is_fourier)
        self.assertFalse(window.step_scan_running())

    def test_measure_single_without_reference_area_shows_error(self):
        window = self.window
        window.parameter_panel.clear_reference_area()
        window.simulated_single_ms = 20
        with patch("step_scan_app.QMessageBox.critical") as critical:
            window.get_image_button.click()
        critical.assert_called_once()
        self.assertIn("drift reference area", critical.call_args.args[2])
        self.assertFalse(window.simulation_running())
        self.assertEqual(window.status_field_4.text(), "Select a drift reference area")

    def test_measure_single_connected_scans_the_drift_reference_area(self):
        window = self.window
        panel = window.parameter_panel
        # Overview scan parameters, which must not be used.
        panel.scanner_position_x.setValue(50.75)
        panel.rotation.setValue(42)
        window.handler, window.context = Mock(), self._context_in_contact()
        window.connected = True
        try:
            with patch("step_scan_app.SingleMeasurementWorker") as worker_class, \
                 patch("step_scan_app.QThread"):
                window.get_image_button.click()
        finally:
            window.connected = False
        worker_class.assert_called_once()
        parameters = worker_class.call_args.args[2]
        self.assertEqual(
            (
                parameters.scanner_position_x, parameters.scanner_position_y,
                parameters.scan_area_x, parameters.scan_area_y,
                parameters.pixel_area_x, parameters.pixel_area_y,
                parameters.integration_time, parameters.rotation,
                parameters.mirror_position,
            ),
            (48.5, 51.25, 0.4, 0.6, 20, 30, 4.9, 15.0, 123.0),
        )
        # A copy: editing the reference fields later does not change it.
        self.assertIsNot(parameters, panel.reference_area_parameters)
        self.assertTrue(worker_class.call_args.kwargs["reference"])
        self.assertIsNone(worker_class.call_args.kwargs["fourier_parameters"])
        self.assertEqual(
            window.status_field_4.text(), "Measure Single (drift reference) running"
        )

    def test_invalid_positions_do_not_start(self):
        self.window.parameter_panel.num_scans.setValue(1)
        with patch("step_scan_app.QMessageBox.warning") as warning:
            self.window.start_sequence_button.click()
        warning.assert_called_once()
        self.assertFalse(self.window.step_scan_running())

    def test_connected_step_scan_uses_reference_area_and_leaves_tip(self):
        window = self.window
        panel = window.parameter_panel
        panel.purge_delay.setValue(0)
        panel.sequence_name.setText("Sample1")
        # Overview scan parameters, which the step scan must not use.
        panel.scanner_position_x.setValue(50.75)
        panel.scanner_position_y.setValue(49.0)
        panel.rotation.setValue(42)
        data, _ = simulated_image()
        scanners = []

        def make_scanner(handler, context, parameters):
            scanner = FakeScanner({"M1A": data["M1A"], "Z": data["Z"]})
            scanner.parameters = parameters
            scanners.append(scanner)
            return scanner

        window.handler, window.context = Mock(), self._context_in_contact()
        tip = Mock()
        window.approach_sample, window.depart_sample = tip.approach, tip.depart
        window.connected = True
        try:
            with patch("step_scan_app.MicroscopeStepScanner", side_effect=make_scanner):
                window.start_sequence_button.click()
                wait_until(lambda: not window.step_scan_running())
        finally:
            window.connected = False

        scanner, = scanners
        parameters = scanner.parameters
        self.assertEqual(parameters.name, "Sample1")
        self.assertEqual(
            (parameters.scan_area_x, parameters.pixel_area_y, parameters.integration_time, parameters.rotation),
            (0.4, 30, 4.9, 15.0),
        )
        self.assertEqual([image.mirror_position for image in scanner.images], [800, 800, 799, 798, 797])
        self.assertEqual(scanner.images[0].name, "Sample1_StepScan_WL_0_800.000_um")
        self.assertEqual((scanner.images[0].center_x, scanner.images[0].center_y), (48.5, 51.25))
        self.assertEqual(tip.mock_calls, [])
        self.assertEqual(window.status_field_4.text(), "Step-scan sequence complete: 5 images")


if __name__ == "__main__":
    unittest.main()
