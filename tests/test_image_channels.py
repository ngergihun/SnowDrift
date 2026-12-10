import os
import math
import threading
import time
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
from PySide6.QtCore import QPoint, QPointF, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QLabel

from step_scan_app import SingleMeasurementWorker, StepScanGui, StepScanParameters


class ImageChannelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.window = StepScanGui()

    def tearDown(self):
        self.window.close()

    def _draw_reference(self):
        self.window.show()
        self.app.processEvents()
        panel = self.window.parameter_panel
        preview = self.window.image_preview
        panel.drift_reference_area.click()
        center = preview._canvas_rect().center().toPoint()
        offset = type(center)(30, 30)
        QTest.mousePress(preview, Qt.LeftButton, pos=center - offset)
        QTest.mouseMove(preview, center + offset)
        QTest.mouseRelease(preview, Qt.LeftButton, pos=center + offset)
        self.assertIsNotNone(panel.reference_area_parameters)

    def test_channel_selector_opens_from_sidebar_button(self):
        self.window.show()
        self.app.processEvents()
        popup = self.window.channel_popup
        self.assertFalse(popup.isVisible())
        self.window.channel_button.click()
        self.app.processEvents()
        self.assertTrue(popup.isVisible())
        self.assertIs(self.window.image_channel_selector.parentWidget(), popup)
        self.assertLess(popup.geometry().right(), self.window.channel_button.mapToGlobal(QPoint(0, 0)).x())

    def test_spectrum_channel_selector_opens_from_spectrum_toolbar(self):
        self.window.show()
        self.app.processEvents()
        button = self.window.spectrum_channel_button
        self.assertIs(button.parentWidget(), self.window.spectrum_toolbar)
        popup = self.window.spectrum_channel_popup
        self.assertFalse(popup.isVisible())
        self.assertFalse(self.window.spectrum_channel_selector.isEnabled())
        button.click()
        self.app.processEvents()
        self.assertTrue(popup.isVisible())
        self.assertIs(self.window.spectrum_channel_selector.parentWidget(), popup)
        self.assertLess(popup.geometry().right(), button.mapToGlobal(QPoint(0, 0)).x())

    def _fourier_result(self, channels=("O1A", "O1P", "O2A", "O2P", "O3A")):
        wavenumber = np.linspace(500.0, 2500.0, 8)
        spectra = {"Row": np.zeros(8), "Wavenumber": wavenumber}
        for index, name in enumerate(channels):
            spectra[name] = np.full(8, float(index + 1))
        return {"interferograms": {"M": np.arange(8.0)}, "spectra": spectra}

    def _plotted(self):
        items = self.window.spectrum_plot.getPlotItem().listDataItems()
        self.assertEqual(len(items), 1)
        x, y = items[0].getData()
        return items[0].name(), x, y

    def test_spectrum_channel_selector_switches_plotted_channel(self):
        window = self.window
        window._plot_spectrum(self._fourier_result())
        selector = window.spectrum_channel_selector
        self.assertTrue(selector.isEnabled())
        self.assertEqual(
            [selector.itemText(i) for i in range(selector.count())],
            ["O1A", "O1P", "O2A", "O2P", "O3A"],
        )
        name, x, y = self._plotted()
        self.assertEqual(name, "O2A")
        self.assertEqual(x[0], 500.0)
        self.assertTrue(np.all(y == 3.0))
        self.assertEqual(window.spectrum_plot.getAxis("left").labelText, "Amplitude")
        for axis in ("bottom", "left"):
            plot_axis = window.spectrum_plot.getAxis(axis)
            self.assertFalse(plot_axis.autoSIPrefix)
            self.assertEqual(plot_axis.autoSIPrefixScale, 1.0)
        self.assertIn("(cm⁻¹)", window.spectrum_plot.getAxis("bottom").labelString())
        self.assertIn("(a.u.)", window.spectrum_plot.getAxis("left").labelString())

        selector.setCurrentText("O1P")
        name, _, y = self._plotted()
        self.assertEqual(name, "O1P")
        self.assertTrue(np.all(y == 2.0))
        self.assertEqual(window.spectrum_plot.getAxis("left").labelText, "Phase")
        self.assertEqual(window.status_field_2.text(), "Spectrum: O1P")

        # A new measurement keeps the chosen channel when it is available...
        window._plot_spectrum(self._fourier_result())
        self.assertEqual(self._plotted()[0], "O1P")
        # ...and falls back to the first amplitude channel otherwise.
        window._plot_spectrum(self._fourier_result(channels=("O0P", "O4A", "O5A")))
        self.assertEqual(selector.currentText(), "O4A")
        self.assertEqual(self._plotted()[0], "O4A")

    def test_tip_position_marker_tracks_physical_coordinates(self):
        self.window.show()
        self.app.processEvents()
        preview = self.window.image_preview
        preview.set_tip_marker_scale(1.0)
        self.assertEqual(preview.tip_position, QPointF(50, 50))
        canvas = preview._canvas_rect()
        center = preview._phys_to_screen(preview.tip_position)
        self.assertAlmostEqual(center.x(), canvas.center().x())
        self.assertAlmostEqual(center.y(), canvas.center().y())

        def image():
            self.app.processEvents()
            return preview.grab().toImage()

        def pixel(image_data, point):
            ratio = image_data.devicePixelRatio()
            return image_data.pixelColor(round(point.x() * ratio), round(point.y() * ratio))

        initial = image()
        marker_color = pixel(initial, center)
        self.assertGreater(marker_color.red(), marker_color.green())
        preview.set_tip_position(51, 51)
        outside = image()
        self.assertNotEqual(pixel(initial, center), pixel(outside, center))
        for offset in ((20, 0), (20, 20), (8, 8)):
            with self.subTest(marker_offset=offset):
                point = center + QPointF(*offset)
                self.assertNotEqual(pixel(initial, point), pixel(outside, point))
        self.assertEqual(pixel(initial, center + QPointF(13, 13)), pixel(outside, center + QPointF(13, 13)))

        preview.set_tip_position(50.4, 50.3)
        updated = image()
        new_position = preview._phys_to_screen(preview.tip_position)
        self.assertNotEqual(pixel(updated, new_position), pixel(outside, new_position))
        self.assertEqual(pixel(updated, center), pixel(outside, center))
        self.assertEqual(preview.tip_position, QPointF(50.4, 50.3))
        self.assertEqual(preview.overlays, [])
        self.assertEqual(self.window.overview_map_parameters.scanner_position_x, 50)

        self.window.parameter_panel.scanner_position_x.setValue(51)
        self.assertEqual(preview.tip_position, QPointF(50.4, 50.3))
        with self.assertRaises(ValueError):
            preview.set_tip_position(float("nan"), 50)
        self.assertEqual(preview.tip_position, QPointF(50.4, 50.3))

    def test_theme_and_accent_switch_preserves_scan_state(self):
        self._draw_reference()
        panel = self.window.parameter_panel
        panel.scanner_position_x.setValue(42)
        lock = panel._lock_buttons[0]
        lock.click()
        parameters = panel.current_parameters()
        dark_icon = lock.icon().pixmap(22, 22).toImage()

        self.window.style_actions["Teal"].trigger()
        self.window.theme_action.trigger()
        self.app.processEvents()
        self.assertEqual(self.window.theme_name, "Light")
        self.assertEqual(self.window.theme_action.text(), "Dark theme")
        self.assertEqual(self.window.accent_name, "Teal")
        self.assertTrue(self.window.style_actions["Teal"].isChecked())
        self.assertEqual(panel.current_parameters(), parameters)
        self.assertTrue(lock.isChecked())
        self.assertNotEqual(lock.icon().pixmap(22, 22).toImage(), dark_icon)
        self.assertEqual(self.window.image_preview.theme_background.name(), "#f4f5f7")

        self.window.theme_action.trigger()
        self.assertEqual(self.window.theme_name, "Dark")
        self.assertEqual(self.window.accent_name, "Teal")
        self.assertEqual(panel.current_parameters(), parameters)
        self.assertEqual(self.window.image_preview.theme_background.name(), "#1e1e1e")

    def test_tip_marker_scale_changes_rendered_size(self):
        self.window.show()
        self.app.processEvents()
        preview = self.window.image_preview
        center = preview._phys_to_screen(preview.tip_position)

        def image():
            self.app.processEvents()
            return preview.grab().toImage()

        def pixel(image_data, offset):
            point = center + QPointF(offset, offset)
            ratio = image_data.devicePixelRatio()
            return image_data.pixelColor(round(point.x() * ratio), round(point.y() * ratio))

        preview.set_tip_position(51, 51)
        background = image()
        preview.set_tip_position(50, 50)
        preview.set_tip_marker_scale(0.5)
        small = image()
        self.assertNotEqual(pixel(small, 10), pixel(background, 10))
        self.assertEqual(pixel(small, 40), pixel(background, 40))

        preview.set_tip_marker_scale(2.0)
        large = image()
        self.assertNotEqual(pixel(large, 40), pixel(background, 40))
        self.assertEqual(preview.tip_position, QPointF(50, 50))
        for invalid in (0, -1, float("nan"), float("inf")):
            with self.subTest(scale=invalid):
                with self.assertRaises(ValueError):
                    preview.set_tip_marker_scale(invalid)
                self.assertEqual(preview.tip_marker_scale, 2.0)

    def test_worker_emits_all_channels_without_selecting_drift_channel(self):
        data = {"Z": np.zeros((2, 2)), "M1A": np.ones((2, 2))}
        measurement = Mock()
        measurement.__enter__ = Mock(return_value=measurement)
        measurement.__exit__ = Mock(return_value=False)
        measurement.data = data
        handler = SimpleNamespace(
            connected=True, scan=SimpleNamespace(Whitelight=Mock(return_value=measurement))
        )
        defaults = SimpleNamespace(LaserSourceTargetWavelength=1)
        context = SimpleNamespace(
            Logic=SimpleNamespace(
                DefaultScanParameters=SimpleNamespace(Spawn=lambda: defaults)
            )
        )
        worker = SingleMeasurementWorker(handler, context, None, StepScanParameters())
        results = []
        errors = []
        worker.measured.connect(lambda *args: results.append(args))
        worker.failed.connect(errors.append)

        worker.run()

        self.assertEqual(errors, [])
        self.assertEqual(len(results), 1)
        self.assertIs(results[0][0], data)
        self.assertEqual(len(results[0]), 2)

    def test_worker_uses_custom_scan_fallback_with_wavelength(self):
        data = {"Z": np.zeros((2, 2))}
        measurement = Mock()
        measurement.__enter__ = Mock(return_value=measurement)
        measurement.__exit__ = Mock(return_value=False)
        measurement.data = data
        handler = SimpleNamespace(connected=True, scan=SimpleNamespace())
        defaults = SimpleNamespace(LaserSourceTargetWavelength=1.5)
        context = SimpleNamespace(
            Logic=SimpleNamespace(DefaultScanParameters=SimpleNamespace(Spawn=lambda: defaults))
        )
        parameters = StepScanParameters(ifg_start_pos=12)
        worker = SingleMeasurementWorker(handler, context, None, parameters)
        results, errors = [], []
        worker.measured.connect(lambda *args: results.append(args))
        worker.failed.connect(errors.append)
        with patch("step_scan_app.CustomWhiteLightScan", return_value=measurement) as factory:
            worker.run()
        self.assertEqual(errors, [])
        self.assertIs(results[0][0], data)
        self.assertEqual(factory.call_args.args, (handler, 12))
        self.assertEqual(factory.call_args.kwargs["LaserSourceTargetWavelength"], 1.5)
        measurement.scan.assert_called_once_with()
        measurement.wait_for_scan.assert_called_once_with()

    def test_measure_single_without_connection_plots_simulated_spectrum(self):
        window = self.window
        with patch("step_scan_app.QMessageBox.warning") as warning:
            window.get_image_button.click()
        warning.assert_not_called()
        self.assertIsNone(window._measurement_thread)
        selector = window.spectrum_channel_selector
        self.assertTrue(selector.isEnabled())
        self.assertEqual(
            [selector.itemText(i) for i in range(selector.count())],
            [f"O{h}{kind}" for h in range(6) for kind in "AP"],
        )
        self.assertEqual(selector.currentText(), "O2A")
        name, x, y = self._plotted()
        self.assertEqual(name, "O2A")
        self.assertEqual((x.size, y.size), (1200, 1200))
        self.assertAlmostEqual(x[1], 2.5492221264030612)
        self.assertAlmostEqual(y[0], 0.28758845)
        self.assertEqual(window.status_field_4.text(), "Measure Single (simulated) complete")

        selector.setCurrentText("O3P")
        self.assertEqual(self._plotted()[0], "O3P")

    def test_simulated_spectrum_load_failure_is_reported(self):
        with patch("step_scan_app.SIMULATED_SPECTRUM_FILE", "missing.txt"), \
                patch("step_scan_app.QMessageBox.warning") as warning:
            self.window.get_image_button.click()
        warning.assert_called_once()
        self.assertEqual(self.window.status_field_4.text(), "Simulated spectrum failed")
        self.assertFalse(self.window.spectrum_channel_selector.isEnabled())

    def test_overview_start_without_connection_shows_simulated_gwy_scan(self):
        panel = self.window.parameter_panel
        panel.scan_area_x.setValue(3.0)
        with patch("step_scan_app.QMessageBox.warning") as warning:
            panel.scan_start_button.click()
        warning.assert_not_called()
        self.assertIsNone(self.window._measurement_thread)
        data = self.window._image_channels
        self.assertIn("Z", data)
        self.assertEqual(data["Z"].shape, (50, 50))
        measured = self.window.image_preview.image_parameters
        self.assertAlmostEqual(measured.scanner_position_x, 50.0)
        self.assertAlmostEqual(measured.scanner_position_y, 50.0)
        self.assertAlmostEqual(measured.scan_area_x, 1.0)
        self.assertEqual((measured.pixel_area_x, measured.pixel_area_y), (50, 50))
        self.assertEqual(
            measured.integration_time, self.window.overview_map_parameters.integration_time
        )
        self.assertEqual(self.window.status_field_4.text(), "Overview Map (simulated) complete")

        preview = self.window.image_preview
        self.assertEqual(preview.default_view_size, 1.0)
        self.assertTrue(np.allclose(preview._physical_bounds(), (49.5, 50.5, 49.5, 50.5)))
        preview.zoom_view(2.0)
        preview.reset_view()
        self.assertTrue(np.allclose(preview._physical_bounds(), (49.5, 50.5, 49.5, 50.5)))

        panel.scan_area_x.setValue(7.0)
        panel.scanner_position_x.setValue(10.0)
        self.assertAlmostEqual(self.window.image_preview.image_parameters.scan_area_x, 1.0)
        self.assertAlmostEqual(self.window.image_preview.image_parameters.scanner_position_x, 50.0)
        self.assertIsNot(self.window.image_preview.image_parameters, self.window.overview_map_parameters)

    def test_reference_start_requires_connection(self):
        self._draw_reference()
        with patch("step_scan_app.QMessageBox.warning") as warning:
            self.window.parameter_panel.reference_start_button.click()
        warning.assert_called_once()
        self.assertEqual(warning.call_args.args[1], "Reference")
        self.assertIsNone(self.window._measurement_thread)

    def test_reference_start_requires_a_rectangle(self):
        self.assertIsNone(self.window.reference_area_parameters)
        self.window.connected = True
        with patch("step_scan_app.QMessageBox.warning") as warning, \
             patch("step_scan_app.CustomWhiteLightScan") as factory:
            self.window.parameter_panel.reference_start_button.click()
        warning.assert_called_once()
        self.assertIn("rectangle", warning.call_args.args[2].lower())
        factory.assert_not_called()
        self.assertIsNone(self.window._measurement_thread)

    def test_reference_start_rejects_zero_area(self):
        self._draw_reference()
        self.window.connected = True
        self.window.parameter_panel.drift_reference_scan_area_x.setValue(0)
        with patch("step_scan_app.QMessageBox.warning") as warning, \
             patch("step_scan_app.CustomWhiteLightScan") as factory:
            self.window.parameter_panel.reference_start_button.click()
        self.assertIn("greater than zero", warning.call_args.args[2].lower())
        factory.assert_not_called()
        self.assertIsNone(self.window._measurement_thread)

    def test_incomplete_overview_scan_reports_failure(self):
        measurement = Mock()
        measurement.__enter__ = Mock(return_value=measurement)
        measurement.__exit__ = Mock(return_value=False)
        measurement.is_completed = False
        measurement.data = {"Z": np.zeros((2, 2))}
        handler = SimpleNamespace(connected=True, scan=None)
        defaults = SimpleNamespace(LaserSourceTargetWavelength=1.5)
        context = SimpleNamespace(
            Logic=SimpleNamespace(DefaultScanParameters=SimpleNamespace(Spawn=lambda: defaults))
        )
        worker = SingleMeasurementWorker(
            handler, context, None, self.window.overview_map_parameters, overview=True
        )
        results, errors = [], []
        worker.measured.connect(lambda *args: results.append(args))
        worker.failed.connect(errors.append)
        with patch("step_scan_app.CustomWhiteLightScan", return_value=measurement):
            worker.run()
        self.assertEqual(results, [])
        self.assertEqual(errors, ["Overview Map scan did not complete."])

    def test_overview_start_scans_snapshot_and_displays_channels(self):
        panel = self.window.parameter_panel
        for name, value in (
            ("scanner_position_x", 21.3), ("scanner_position_y", 32.4),
            ("scan_area_x", 5.2), ("scan_area_y", 6.3),
            ("pixel_area_x", 100), ("pixel_area_y", 200),
            ("rotation", 90), ("mirror_position", 321),
            ("ifg_start_pos", 123),
        ):
            getattr(panel, name).setValue(value)
        panel.integration_time_combo.setCurrentIndex(30)
        integration_time = self.window.overview_map_parameters.integration_time
        data = {"Z": np.zeros((2, 3)), "M1A": np.ones((2, 3))}
        started, release = threading.Event(), threading.Event()
        measurement = Mock()
        measurement.__enter__ = Mock(return_value=measurement)
        measurement.__exit__ = Mock(return_value=False)
        measurement.is_completed = True
        measurement.data = data

        def scan():
            started.set()
            if not release.wait(3):
                raise TimeoutError("Test did not release the scan")

        measurement.scan.side_effect = scan
        sdk_whitelight = Mock()
        handler = SimpleNamespace(
            connected=True, scan=SimpleNamespace(Whitelight=sdk_whitelight)
        )
        defaults = SimpleNamespace(LaserSourceTargetWavelength=1.5)
        context = SimpleNamespace(
            Logic=SimpleNamespace(DefaultScanParameters=SimpleNamespace(Spawn=lambda: defaults))
        )
        self.window.handler = handler
        self.window.context = context
        self.window.approach_sample = Mock()
        self.window.connected = True

        with patch("step_scan_app.CustomWhiteLightScan", return_value=measurement) as factory, \
             patch("step_scan_app.QMessageBox.critical") as critical, \
             patch("step_scan_app.QMessageBox.warning") as warning:
            try:
                panel.scan_start_button.click()
                deadline = time.monotonic() + 2
                while not started.is_set() and time.monotonic() < deadline:
                    QTest.qWait(10)
                self.assertTrue(started.is_set())
                self.assertFalse(panel.scan_start_button.isEnabled())
                self.assertFalse(panel.reference_start_button.isEnabled())
                self.assertFalse(self.window.get_image_button.isEnabled())
                panel.scanner_position_x.setValue(25)
                panel.mirror_position.setValue(555)
            finally:
                release.set()
                deadline = time.monotonic() + 2
                while self.window._measurement_thread is not None and time.monotonic() < deadline:
                    QTest.qWait(10)
            self.assertIsNone(self.window._measurement_thread)

        critical.assert_not_called()
        warning.assert_not_called()
        sdk_whitelight.assert_not_called()
        self.assertEqual(factory.call_args.args, (handler, 321))
        params = factory.call_args.kwargs
        self.assertEqual(params["PhysicalOffsetX"], 21.3)
        self.assertEqual(params["PhysicalOffsetY"], 32.4)
        self.assertEqual((params["PhysicalSizeX"], params["PhysicalSizeY"]), (5.2, 6.3))
        self.assertEqual((params["TargetResolutionWidth"], params["TargetResolutionHeight"]), (100, 200))
        self.assertAlmostEqual(params["Angle"], math.pi / 2)
        self.assertEqual(params["TargetMillisecondsPerPixel"], integration_time)
        self.assertEqual(params["LaserSourceTargetWavelength"], 1.5)
        self.window.approach_sample.assert_called_once()
        measurement.wait_for_scan.assert_called_once_with()
        self.assertIs(self.window._image_channels, data)
        self.assertEqual(self.window.image_preview.image.width(), 3)
        self.assertEqual(self.window.image_preview.image_parameters.scanner_position_x, 21.3)
        self.assertEqual(self.window.status_field_4.text(), "Overview Map complete")
        self.assertTrue(panel.scan_start_button.isEnabled())
        self.assertTrue(panel.reference_start_button.isEnabled())

    def test_reference_start_scans_independent_snapshot_and_displays_it(self):
        self._draw_reference()
        panel = self.window.parameter_panel
        for name, value in (
            ("position_x", 22.25), ("position_y", 33.5),
            ("scan_area_x", 4.2), ("scan_area_y", 2.3),
            ("pixel_area_x", 101), ("pixel_area_y", 202),
            ("rotation", 90), ("mirror_position", 321),
        ):
            getattr(panel, "drift_reference_" + name).setValue(value)
        panel.drift_reference_integration_time.setCurrentIndex(30)
        integration_time = self.window.reference_area_parameters.integration_time
        panel.mirror_position.setValue(555)
        data = {"Z": np.zeros((2, 3))}
        started, release = threading.Event(), threading.Event()
        measurement = Mock()
        measurement.__enter__ = Mock(return_value=measurement)
        measurement.__exit__ = Mock(return_value=False)
        measurement.is_completed = True
        measurement.data = data

        def scan():
            started.set()
            if not release.wait(3):
                raise TimeoutError("Test did not release the scan")

        measurement.scan.side_effect = scan
        sdk_whitelight = Mock()
        handler = SimpleNamespace(connected=True, scan=SimpleNamespace(Whitelight=sdk_whitelight))
        defaults = SimpleNamespace(LaserSourceTargetWavelength=1.5)
        self.window.handler = handler
        self.window.context = SimpleNamespace(
            Logic=SimpleNamespace(DefaultScanParameters=SimpleNamespace(Spawn=lambda: defaults))
        )
        self.window.approach_sample = Mock()
        self.window.connected = True

        with patch("step_scan_app.CustomWhiteLightScan", return_value=measurement) as factory, \
             patch("step_scan_app.QMessageBox.critical") as critical, \
             patch("step_scan_app.QMessageBox.warning") as warning:
            try:
                panel.reference_start_button.click()
                deadline = time.monotonic() + 2
                while not started.is_set() and time.monotonic() < deadline:
                    QTest.qWait(10)
                self.assertTrue(started.is_set())
                self.assertFalse(panel.reference_start_button.isEnabled())
                self.assertFalse(panel.scan_start_button.isEnabled())
                self.assertFalse(self.window.get_image_button.isEnabled())
                panel.drift_reference_position_x.setValue(44)
                panel.drift_reference_mirror_position.setValue(600)
            finally:
                release.set()
                deadline = time.monotonic() + 2
                while self.window._measurement_thread is not None and time.monotonic() < deadline:
                    QTest.qWait(10)
            self.assertIsNone(self.window._measurement_thread)

        critical.assert_not_called()
        warning.assert_not_called()
        sdk_whitelight.assert_not_called()
        self.assertEqual(factory.call_args.args, (handler, 321))
        params = factory.call_args.kwargs
        self.assertEqual(params["Name"], "Reference_WL_321.000_um")
        self.assertEqual((params["PhysicalOffsetX"], params["PhysicalOffsetY"]), (22.25, 33.5))
        self.assertEqual((params["PhysicalSizeX"], params["PhysicalSizeY"]), (4.2, 2.3))
        self.assertEqual((params["TargetResolutionWidth"], params["TargetResolutionHeight"]), (101, 202))
        self.assertAlmostEqual(params["Angle"], math.pi / 2)
        self.assertEqual(params["TargetMillisecondsPerPixel"], integration_time)
        self.assertEqual(params["LaserSourceTargetWavelength"], 1.5)
        self.window.approach_sample.assert_called_once()
        measurement.scan.assert_called_once()
        measurement.wait_for_scan.assert_called_once()
        self.assertIs(self.window._image_channels, data)
        self.assertEqual(self.window.image_preview.image_parameters.scanner_position_x, 22.25)
        self.assertEqual(self.window.image_preview.image_parameters.scan_area_x, 4.2)
        self.assertEqual(self.window.status_field_4.text(), "Reference complete")
        self.assertTrue(panel.reference_start_button.isEnabled())
        self.assertTrue(panel.scan_start_button.isEnabled())

    def test_incomplete_reference_scan_reports_failure(self):
        self._draw_reference()
        measurement = Mock()
        measurement.__enter__ = Mock(return_value=measurement)
        measurement.__exit__ = Mock(return_value=False)
        measurement.is_completed = False
        measurement.data = {"Z": np.zeros((2, 2))}
        handler = SimpleNamespace(connected=True, scan=None)
        defaults = SimpleNamespace(LaserSourceTargetWavelength=1.5)
        context = SimpleNamespace(
            Logic=SimpleNamespace(DefaultScanParameters=SimpleNamespace(Spawn=lambda: defaults))
        )
        self.window.handler = handler
        self.window.context = context
        self.window.connected = True
        with patch("step_scan_app.CustomWhiteLightScan", return_value=measurement), \
             patch("step_scan_app.QMessageBox.critical") as critical:
            self.window.parameter_panel.reference_start_button.click()
            deadline = time.monotonic() + 2
            while self.window._measurement_thread is not None and time.monotonic() < deadline:
                QTest.qWait(10)
            self.assertIsNone(self.window._measurement_thread)
        critical.assert_called_once_with(
            self.window, "Reference failed", "Reference scan did not complete."
        )
        self.assertEqual(self.window.status_field_4.text(), "Reference failed")
        self.assertTrue(self.window.parameter_panel.reference_start_button.isEnabled())
        self.assertTrue(self.window.parameter_panel.scan_start_button.isEnabled())
        self.assertEqual(self.window._image_channels, {})

    def test_selector_switches_images_and_replaces_old_channels(self):
        data = {"M1A": np.zeros((2, 3)), "Z": np.ones((4, 5))}
        self.window.image_channel_selector.setCurrentText("M1A")
        self.window._single_measurement_succeeded(data, 60)
        selector = self.window.image_channel_selector
        self.assertEqual([selector.itemText(i) for i in range(selector.count())], ["M1A", "Z"])
        self.assertEqual(self.window.image_preview.image.width(), 3)

        selector.setCurrentText("Z")
        self.assertEqual(self.window.image_preview.image_channel, "Z")
        self.assertEqual(self.window.image_preview.image.width(), 5)
        self.assertEqual(self.window.status_field_2.text(), "Measured: Z")

        self.window._single_measurement_succeeded({"F": np.zeros((3, 6))}, 10)
        self.assertEqual(selector.count(), 1)
        self.assertEqual(selector.currentText(), "F")
        self.assertEqual(self.window.image_preview.image.width(), 6)
        self.assertIn("Z", self.window.status_field_4.text())
        self.assertIn("unavailable", self.window.status_field_4.text())

    def test_new_scan_keeps_selected_channel_not_drift_channel(self):
        data = {"M1A": np.zeros((2, 3)), "Z": np.ones((4, 5))}
        self.window._single_measurement_succeeded(data, 1)
        self.window.image_channel_selector.setCurrentText("Z")

        updated = {"M1A": np.zeros((2, 7)), "Z": np.ones((4, 8))}
        self.window._single_measurement_succeeded(updated, 1)

        self.assertEqual(self.window.image_channel_selector.currentText(), "Z")
        self.assertEqual(self.window.image_preview.image_channel, "Z")
        self.assertEqual(self.window.image_preview.image.width(), 8)

    def test_initial_selection_is_used_for_first_scan(self):
        selector = self.window.image_channel_selector
        self.assertTrue(selector.isEnabled())
        self.assertEqual(
            [selector.itemText(i) for i in range(selector.count())],
            ["Z", "M1A", "M1P", "O2A"],
        )
        with patch("step_scan_app.QMessageBox.warning") as warning:
            selector.setCurrentText("O2A")
        warning.assert_not_called()
        self.assertIsNone(self.window.image_preview.image)
        data = {"Z": np.zeros((2, 3)), "O2A": np.ones((4, 5))}
        self.window._single_measurement_succeeded(data, 1)
        self.assertEqual(selector.currentText(), "O2A")
        self.assertEqual(self.window.image_preview.image.width(), 5)

    def test_first_scan_falls_back_when_selected_channel_is_unavailable(self):
        self.window.image_channel_selector.setCurrentText("M1P")
        self.window._single_measurement_succeeded({"Z": np.zeros((2, 3))}, 1)
        self.assertEqual(self.window.image_channel_selector.currentText(), "Z")
        self.assertIn("M1P unavailable", self.window.status_field_4.text())

    def test_invalid_channel_preserves_previous_image_and_selection(self):
        self.window.image_channel_selector.setCurrentText("M1A")
        self.window._single_measurement_succeeded(
            {"M1A": np.zeros((2, 2)), "Z": np.zeros((2, 2, 2))}, 1
        )
        image = self.window.image_preview.image
        with patch("step_scan_app.QMessageBox.warning") as warning:
            self.window.image_channel_selector.setCurrentText("Z")
        warning.assert_called_once()
        self.assertEqual(self.window.image_channel_selector.currentText(), "M1A")
        self.assertIs(self.window.image_preview.image, image)


if __name__ == "__main__":
    unittest.main()
