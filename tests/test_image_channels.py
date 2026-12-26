import io
import logging
import os
import shutil
import tempfile
from pathlib import Path
import math
import threading
import time
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
from PySide6.QtCore import QPoint, QPointF, Qt, QTimer
from PySide6.QtGui import QColor
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QLabel

from step_scan_app import (
    SingleMeasurementWorker,
    StepScanGui,
    StepScanParameters,
    SIMULATED_REFERENCE_FILE,
    SIMULATED_SEQUENCE_FOLDER,
    colormap_colors,
    format_duration,
    format_progress,
    point_status_pixmap,
    read_simulated_sequence_spectra,
)


class ImageChannelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.window = StepScanGui()
        # Measure Single and Start Sequence are only usable on the Rapid Scan
        # and Step Scan tabs.
        self._select_tab("Rapid Scan")

    def _select_tab(self, name):
        tabs = self.window.parameter_panel.tabs
        tabs.setCurrentIndex(next(i for i in range(tabs.count()) if tabs.tabText(i) == name))

    def tearDown(self):
        # A test may leave a measurement running: do not ask.
        with patch.object(StepScanGui, "_confirm_abort_and_quit", return_value=True):
            self.window.close()

    def _run_sequence(self):
        """Load the recorded rapid scan: overview, measured points, spectra."""
        self.assertTrue(self.window.load_recorded_sequence())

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
        return {"spectra": spectra}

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
        left_axis = window.spectrum_plot.getAxis("left")
        self.assertEqual(left_axis.labelText, "O2A amplitude")
        self.assertIsNone(window.spectrum_plot.getPlotItem().legend)
        for axis in ("bottom", "left"):
            plot_axis = window.spectrum_plot.getAxis(axis)
            self.assertFalse(plot_axis.autoSIPrefix)
            self.assertEqual(plot_axis.autoSIPrefixScale, 1.0)
        self.assertIn("(cm⁻¹)", window.spectrum_plot.getAxis("bottom").labelString())
        self.assertIn("O2A amplitude (a.u.)", left_axis.labelString())

        selector.setCurrentText("O1P")
        name, _, y = self._plotted()
        self.assertEqual(name, "O1P")
        self.assertTrue(np.all(y == 2.0))
        self.assertEqual(left_axis.labelText, "O1P phase")
        self.assertIn("O1P phase (rad)", left_axis.labelString())
        self.assertEqual(window._spectrum_axis_label("Z"), ("Z", None))
        self.assertEqual(window.status_field_2.text(), "Spectrum: O1P")

        # A new measurement keeps the chosen channel when it is available...
        window._plot_spectrum(self._fourier_result())
        self.assertEqual(self._plotted()[0], "O1P")
        # ...and falls back to the first amplitude channel otherwise.
        window._plot_spectrum(self._fourier_result(channels=("O0P", "O4A", "O5A")))
        self.assertEqual(selector.currentText(), "O4A")
        self.assertEqual(self._plotted()[0], "O4A")

    def test_image_colormap_defaults_follow_channel_kind(self):
        from cmap import Colormap

        preview = self.window.image_preview
        popup = self.window.colormap_popup
        data = np.arange(16.0).reshape(4, 4)

        def lut(name):
            samples = np.asarray(Colormap(name)(np.linspace(0.0, 1.0, 256)), dtype=float)
            return (samples[:, :3] * 255).astype(np.uint8)

        for channel, expected in (
            ("O2A", "blackbody"), ("M1P", "seismic"), ("R-O3A", "blackbody"),
            ("R-M1P", "seismic"), ("Z", "gray"),
        ):
            with self.subTest(channel=channel):
                preview.set_image_data(data, channel)
                self.assertEqual(preview.colormap_name, expected)
                self.assertTrue(np.array_equal(preview._lut, lut(expected)))
                self.assertEqual(popup.colormap_box.currentText(), expected)

        # A colormap picked by the user is kept for that kind of channel only.
        preview.set_image_data(data, "O2A")
        popup.colormap_box.setCurrentText("viridis")
        self.assertEqual(preview.colormap_name, "viridis")
        preview.set_image_data(data, "O2P")
        self.assertEqual(preview.colormap_name, "seismic")
        self.assertEqual(popup.colormap_box.currentText(), "seismic")
        preview.set_image_data(data, "M1A")
        self.assertEqual(preview.colormap_name, "viridis")
        self.assertEqual(popup.colormap_box.currentText(), "viridis")

    def test_image_channel_selector_applies_channel_colormap(self):
        self._run_sequence()
        selector = self.window.image_channel_selector
        preview = self.window.image_preview
        self.assertEqual(preview.image_channel, "Z")
        self.assertEqual(preview.colormap_name, "gray")
        selector.setCurrentText("O2A")
        self.assertEqual(preview.colormap_name, "blackbody")
        selector.setCurrentText("O2P")
        self.assertEqual(preview.colormap_name, "seismic")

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

        # Move the tip by a fixed screen distance: far enough that the marker,
        # whose ring reaches ~30 px from its centre, no longer covers the old
        # centre whatever the canvas size; near enough to stay on the canvas.
        target = preview._screen_to_phys(center + QPointF(45, -35))
        self.assertTrue(canvas.contains(preview._phys_to_screen(target)))
        preview.set_tip_position(target.x(), target.y())
        updated = image()
        new_position = preview._phys_to_screen(preview.tip_position)
        self.assertNotEqual(pixel(updated, new_position), pixel(outside, new_position))
        self.assertEqual(pixel(updated, center), pixel(outside, center))
        self.assertEqual(preview.tip_position, target)
        self.assertGreater(target.x(), 50)
        # Up on screen is lower y: the y axis points down.
        self.assertLess(target.y(), 50)
        self.assertEqual(preview.overlays, [])
        self.assertEqual(self.window.overview_map_parameters.scanner_position_x, 50)

        self.window.parameter_panel.scanner_position_x.setValue(51)
        self.assertEqual(preview.tip_position, target)
        with self.assertRaises(ValueError):
            preview.set_tip_position(float("nan"), 50)
        self.assertEqual(preview.tip_position, target)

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
        worker = SingleMeasurementWorker(handler, context, StepScanParameters())
        results = []
        errors = []
        worker.measured.connect(lambda *args: results.append(args))
        worker.failed.connect(errors.append)

        worker.run()

        self.assertEqual(errors, [])
        self.assertEqual(len(results), 1)
        self.assertIs(results[0][0], data)
        self.assertEqual(len(results[0]), 2)
        # No source: the SDK keeps the one active in neaSCAN.
        self.assertIsNone(handler.scan.Whitelight.call_args.kwargs["LaserSource"])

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
        worker = SingleMeasurementWorker(handler, context, parameters)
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
            # Simulated measurement time with progress, then the spectrum.
            self.assertTrue(window.simulation_running())
            self.assertEqual(window.status_field_3.text(), "0 % \u00b7 0:03 left")
            self.assertFalse(window.get_image_button.isEnabled())
            self.assertEqual(window.status_field_4.text(), "Measure Single (simulated) running")
            self.assertFalse(window.spectrum_channel_selector.isEnabled())
            window._finish_simulated_acquisition()
        warning.assert_not_called()
        self.assertFalse(window.simulation_running())
        self.assertTrue(window.get_image_button.isEnabled())
        self.assertTrue(window.status_field_3.text().startswith("Done in 0:0"))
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

    def test_spectrum_axis_limits_tool_fixes_and_releases_axes(self):
        window = self.window
        window.show()
        self.app.processEvents()
        button = window.spectrum_limits_button
        self.assertIs(button.parentWidget(), window.spectrum_toolbar)
        self.assertGreater(button.y(), window.spectrum_channel_button.y())
        window._plot_spectrum(self._fourier_result())
        view = window.spectrum_plot.getViewBox()
        popup = window.spectrum_limits_popup

        # Opening the tool shows the current, automatic view range.
        button.click()
        self.app.processEvents()
        self.assertTrue(popup.isVisible())
        auto_x = view.viewRange()[0]
        # Within the auto-range padding, which pyqtgraph recomputes on layout.
        self.assertAlmostEqual(popup.min_spins["x"].value(), auto_x[0], delta=0.01 * (auto_x[1] - auto_x[0]))
        self.assertLess(popup.min_spins["x"].value(), 500.0)
        self.assertGreater(popup.max_spins["x"].value(), 2500.0)
        self.assertFalse(popup.fixed_boxes["x"].isChecked())

        # Editing a limit fixes that axis only.
        popup.min_spins["x"].setValue(1000.0)
        popup.max_spins["x"].setValue(2000.0)
        self.assertTrue(popup.fixed_boxes["x"].isChecked())
        self.assertEqual(window._spectrum_limits, {"x": (1000.0, 2000.0), "y": None})
        self.assertEqual(view.viewRange()[0], [1000.0, 2000.0])
        self.assertEqual(view.state["mouseEnabled"], [False, True])
        self.assertTrue(view.state["autoVisibleOnly"][1])

        popup.min_spins["y"].setValue(-1.0)
        popup.max_spins["y"].setValue(10.0)
        self.assertEqual(view.viewRange()[1], [-1.0, 10.0])
        self.assertEqual(view.state["mouseEnabled"], [False, False])

        # Limits survive a channel switch and a new measurement.
        window.spectrum_channel_selector.setCurrentText("O1P")
        window._plot_spectrum(self._fourier_result())
        self.assertEqual(view.viewRange(), [[1000.0, 2000.0], [-1.0, 10.0]])

        # Max at or below min is not applied.
        popup.max_spins["y"].setValue(-5.0)
        self.assertEqual(window._spectrum_limits["y"], (-1.0, 10.0))

        # Unticking only unlocks: the view stays where it was.
        popup.fixed_boxes["x"].setChecked(False)
        self.app.processEvents()
        view.updateAutoRange()
        self.assertIsNone(window._spectrum_limits["x"])
        self.assertEqual(view.state["mouseEnabled"], [True, False])
        self.assertEqual(view.viewRange(), [[1000.0, 2000.0], [-1.0, 10.0]])
        popup.fixed_boxes["y"].setChecked(False)
        self.app.processEvents()
        view.updateAutoRange()
        self.assertEqual(window._spectrum_limits, {"x": None, "y": None})
        self.assertEqual(view.state["mouseEnabled"], [True, True])
        self.assertEqual(view.viewRange(), [[1000.0, 2000.0], [-1.0, 10.0]])
        self.assertFalse(any(view.state["autoRange"]))

        # A theme change redraws the curve but keeps the view.
        window.theme_action.trigger()
        view.updateAutoRange()
        self.assertEqual(view.viewRange(), [[1000.0, 2000.0], [-1.0, 10.0]])

        # Auto rescales on request...
        popup.auto_button.click()
        self.assertEqual(window._spectrum_limits, {"x": None, "y": None})
        self.assertTrue(all(view.state["autoRange"]))
        auto_x = view.viewRange()[0]
        self.assertLess(auto_x[0], 500.0)
        self.assertGreater(auto_x[1], 2500.0)
        self.assertAlmostEqual(popup.min_spins["x"].value(), auto_x[0], places=2)

        # ...and new data rescales unlocked axes, even after a manual zoom.
        view.setXRange(1000.0, 1200.0, padding=0)
        window.spectrum_channel_selector.setCurrentText("O2A")
        view.updateAutoRange()
        self.assertLess(view.viewRange()[0][0], 500.0)

    def test_autoscale_y_locks_x_and_fits_y_to_displayed_data(self):
        window = self.window
        window.show()
        self.app.processEvents()
        wavenumber = np.linspace(0.0, 3000.0, 301)
        spectra = {
            "Wavenumber": wavenumber,
            "O2A": wavenumber / 100.0,          # 0 .. 30
            "O3A": 100.0 - wavenumber / 100.0,  # 100 .. 70
        }
        window._plot_spectrum({"spectra": spectra})
        view = window.spectrum_plot.getViewBox()
        popup = window.spectrum_limits_popup
        window._show_spectrum_limits_popup()
        self.app.processEvents()

        # Zoom x as the mouse would, then autoscale y only.
        view.setXRange(1000.0, 1500.0, padding=0)
        self.app.processEvents()
        popup.autoscale_y_button.click()
        self.app.processEvents()
        self.assertEqual(window._spectrum_limits, {"x": (1000.0, 1500.0), "y": None})
        self.assertTrue(popup.fixed_boxes["x"].isChecked())
        self.assertFalse(popup.fixed_boxes["y"].isChecked())
        self.assertEqual(view.state["mouseEnabled"], [False, True])
        x_range, y_range = view.viewRange()
        self.assertEqual(x_range, [1000.0, 1500.0])
        # O2A is 10..15 inside the window (0..30 overall); allow for padding.
        self.assertGreater(y_range[0], 9.0)
        self.assertLess(y_range[1], 16.0)
        self.assertAlmostEqual(popup.min_spins["y"].value(), y_range[0], places=4)

        # y keeps fitting the displayed data when the channel changes.
        window.spectrum_channel_selector.setCurrentText("O3A")
        view.updateAutoRange()
        x_range, y_range = view.viewRange()
        self.assertEqual(x_range, [1000.0, 1500.0])
        self.assertGreater(y_range[0], 84.0)
        self.assertLess(y_range[1], 91.0)

        # A fixed y is released by Autoscale Y as well.
        popup.min_spins["y"].setValue(0.0)
        popup.max_spins["y"].setValue(200.0)
        self.assertEqual(view.viewRange()[1], [0.0, 200.0])
        popup.autoscale_y_button.click()
        self.assertIsNone(window._spectrum_limits["y"])
        view.updateAutoRange()
        self.assertGreater(view.viewRange()[1][0], 84.0)

    def test_recorded_sequence_loads_overview_points_and_spectra(self):
        window = self.window
        preview = window.image_preview
        panel = window.parameter_panel
        preview.overlays.append({"type": "point", "points": [QPointF(50, 50)]})
        preview._notify_points()
        with patch("step_scan_app.QMessageBox.warning") as warning, \
                patch("step_scan_app.QMessageBox.information") as information:
            self._run_sequence()
        warning.assert_not_called()
        information.assert_not_called()

        # WL overview image, 10 x 10 um around (50, 50).
        self.assertIn("O2A", window._image_channels)
        self.assertEqual(window._image_channels["O2A"].shape, (200, 200))
        measured = preview.image_parameters
        self.assertAlmostEqual(measured.scan_area_x, 10.0)
        self.assertAlmostEqual(measured.scanner_position_x, 50.0)

        # One named point per raw NF S spectrum, in acquisition order; the
        # previously cast point is replaced.
        records = preview.overlay_point_records()
        self.assertEqual(len(records), 11)
        self.assertEqual(records[0], (53.83, 45.78, "P1_TiO2-Ta2O5-850-air-s1-dark"))
        self.assertEqual(records[1][2], "P2_TiO2-Ta2O5-850-air-s2-bright")
        self.assertEqual(records[-1], (49.45, 47.82, "P11_TiO2-Ta2O5-850-air-s11-dark"))
        self.assertEqual(panel.rapid_point_count(), 11)
        self.assertEqual(panel.rapid_point_widget(0).name(), "TiO2-Ta2O5-850-air-s1-dark")
        self.assertIn("x = 53.8300", panel.rapid_point_widget(0).coordinates_text())
        self.assertEqual(
            [(p.position_x, p.position_y, p.name) for p in panel.rapid_point_parameters()],
            records,
        )

        # Every point keeps its spectrum.
        spectra = preview.point_spectra()
        self.assertEqual(len(spectra), 11)
        self.assertTrue(all(s is not None and s["O2A"].size == 1200 for s in spectra))
        self.assertAlmostEqual(spectra[0]["O2A"][0], 0.038184643)  # s1-dark raw Spectra file
        self.assertEqual(window.status_field_4.text(), "Recorded rapid scan: 11 spectra loaded")
        self.assertEqual(preview.point_statuses(), ["measured"] * 11)

        # The Si reference is added to the reference list (not to the map), once.
        self.assertEqual(panel.reference_spectra_list.count(), 1)
        self.assertEqual(panel.reference_spectrum_widget(0).name(), "TiO2-Ta2O5-SiRef")
        self.assertEqual(panel.reference_spectrum_paths(), [SIMULATED_REFERENCE_FILE])
        self.assertEqual(panel.selected_reference_index(), 0)
        self.assertEqual(len(preview.overlay_point_records()), 11)
        self._run_sequence()
        self.assertEqual(panel.reference_spectra_list.count(), 1)

    def test_selected_points_plot_their_spectra(self):
        window = self.window
        preview = window.image_preview
        panel = window.parameter_panel
        self._run_sequence()
        spectra = preview.point_spectra()
        items = lambda: window.spectrum_plot.getPlotItem().listDataItems()

        def select(rows):
            panel.rapid_points_list.clearSelection()
            for row in rows:
                panel.rapid_point_item(row).setSelected(True)

        # One point: its spectrum in the first point colour, number coloured to match.
        select([2])
        self.assertEqual(len(items()), 1)
        self.assertEqual(items()[0].name(), "P3_TiO2-Ta2O5-850-air-s3-bright")
        self.assertTrue(np.array_equal(items()[0].getData()[1], spectra[2]["O2A"]))
        self.assertEqual(items()[0].opts["pen"].color().name(), "#f97316")
        self.assertIn("#f97316", panel.rapid_point_widget(2).index_label.styleSheet())
        self.assertEqual(window.status_field_2.text(), "Spectrum: O2A (1 point)")

        # Several points are overlaid, each in its own colour.
        select([0, 4, 7])
        self.assertEqual(
            [item.name() for item in items()],
            ["P1_TiO2-Ta2O5-850-air-s1-dark", "P5_TiO2-Ta2O5-850-air-s5-darkish", "P8_TiO2-Ta2O5-850-air-s8-dark"],
        )
        colors = [item.opts["pen"].color().name() for item in items()]
        self.assertEqual(len(set(colors)), 3)
        self.assertEqual(preview.highlighted_points, [0, 4, 7])
        self.assertEqual(preview.highlight_colors, dict(zip((0, 4, 7), colors)))
        self.assertEqual(panel.rapid_point_widget(2).index_label.styleSheet(), "")
        self.assertIn(colors[1], panel.rapid_point_widget(4).index_label.styleSheet())
        self.assertEqual(window.status_field_2.text(), "Spectrum: O2A (3 points)")

        # The channel tool switches every curve.
        window.spectrum_channel_selector.setCurrentText("O3P")
        self.assertEqual(len(items()), 3)
        self.assertTrue(np.array_equal(items()[1].getData()[1], spectra[4]["O3P"]))
        self.assertEqual(window.spectrum_plot.getAxis("left").labelText, "O3P phase")

        # Points without a spectrum, or an empty selection, keep the plot.
        preview.overlays.append({"type": "point", "points": [QPointF(50, 50)]})
        preview._notify_points()
        select([11])
        self.assertEqual(len(items()), 3)
        self.assertEqual(preview.highlight_colors, {})  # default ring colour
        panel.rapid_points_list.clearSelection()
        self.assertEqual(len(items()), 3)

        # Spectra stay with their points when another point is deleted; the
        # point moves up to P1.
        preview.delete_points([0])
        select([0])
        self.assertEqual(items()[0].name(), "P1_TiO2-Ta2O5-850-air-s2-bright")
        self.assertTrue(np.array_equal(items()[0].getData()[1], spectra[1]["O3P"]))

        # A new single measurement replaces the overlay and resets the colours.
        self.assertEqual(preview.highlight_colors, {0: "#f97316"})
        window._plot_spectrum(self._fourier_result())
        self.assertEqual(preview.highlight_colors, {})
        self.assertEqual(len(items()), 1)
        self.assertEqual(items()[0].opts["pen"].color().name(), window.accent_color.lower())
        self.assertEqual(panel.rapid_point_widget(0).index_label.styleSheet(), "")

    def test_spectrum_colormap_tool_colours_selected_point_spectra(self):
        window = self.window
        window.show()
        self.app.processEvents()
        panel = window.parameter_panel
        button = window.spectrum_colors_button
        self.assertIs(button.parentWidget(), window.spectrum_toolbar)
        self.assertGreater(button.y(), window.spectrum_limits_button.y())
        selector = window.spectrum_colormap_selector
        self.assertEqual(selector.currentText(), "Distinct colors")
        self.assertIn("viridis", [selector.itemText(i) for i in range(selector.count())])
        button.click()
        self.app.processEvents()
        self.assertTrue(window.spectrum_colors_popup.isVisible())
        self.assertIs(selector.parentWidget(), window.spectrum_colors_popup)

        self._run_sequence()
        for row in (0, 4, 7):
            panel.rapid_point_item(row).setSelected(True)
        items = lambda: window.spectrum_plot.getPlotItem().listDataItems()
        colors = lambda: [item.opts["pen"].color().name() for item in items()]
        self.assertEqual(colors(), ["#f97316", "#22c55e", "#e11d48"])

        # A colormap spreads the curves from its start to its end, in list
        # order, without moving the view; the list numbers follow.
        view = window.spectrum_plot.getViewBox()
        view.setRange(xRange=(800.0, 1200.0), yRange=(0.0, 2.0), padding=0)
        view_range = view.viewRange()
        selector.setCurrentText("viridis")
        expected = colormap_colors("viridis", 3)
        self.assertEqual(colors(), expected)
        self.assertEqual(expected[0], colormap_colors("viridis", 2)[0])  # colormap start
        self.assertEqual(len(items()), 3)
        self.assertEqual(view.viewRange(), view_range)
        for row, color in zip((0, 4, 7), expected):
            self.assertIn(color, panel.rapid_point_widget(row).index_label.styleSheet())
        preview = window.image_preview
        self.assertEqual(preview.highlight_colors, dict(zip((0, 4, 7), expected)))
        self.app.processEvents()
        image = preview.grab().toImage()
        ratio = image.devicePixelRatio()
        x, y, _ = preview.overlay_point_records()[7]
        ring = preview._phys_to_screen(QPointF(x, y)) + QPointF(0, -8)  # top of the ring
        drawn = image.pixelColor(round(ring.x() * ratio), round(ring.y() * ratio))
        target = QColor(expected[2])
        for got, want in zip(drawn.getRgb()[:3], target.getRgb()[:3]):
            self.assertLessEqual(abs(got - want), 40)

        # The colormap is kept for later selections; one point takes its middle.
        panel.rapid_points_list.clearSelection()
        panel.rapid_point_item(2).setSelected(True)
        self.assertEqual(colors(), colormap_colors("viridis", 1))
        selector.setCurrentText("Distinct colors")
        self.assertEqual(colors(), ["#f97316"])

        # A single measured spectrum keeps the accent colour.
        selector.setCurrentText("magma")
        window._plot_spectrum(self._fourier_result())
        self.assertEqual(colors(), [window.accent_color.lower()])

    def test_sequence_spectra_reader_filters_folders_and_files(self):
        source = Path(__file__).resolve().parent.parent / "test_spectrumdata"
        spectrum = next(source.glob("*s1-dark/*NF S NORM*Spectra.txt"))
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            wanted = folder / "2025 NF S point"
            wanted.mkdir()
            shutil.copy(spectrum, wanted / "2025 NF S point Spectra.txt")
            shutil.copy(spectrum, wanted / "2025 NF S NORM point Spectra.txt")  # NORM is skipped
            shutil.copy(spectrum, wanted / "2025 NF S point Interferograms.txt")
            other = folder / "2025 WL image"
            other.mkdir()
            shutil.copy(spectrum, other / "2025 NF S other Spectra.txt")
            records = read_simulated_sequence_spectra(folder)
            self.assertEqual([r["path"].name for r in records], ["2025 NF S point Spectra.txt"])
            self.assertEqual(records[0]["position"], (53.83, 45.78))
            with self.assertRaises(ValueError):
                read_simulated_sequence_spectra(other)

    def test_recorded_sequence_load_failure_is_reported(self):
        with patch("step_scan_app.SIMULATED_SEQUENCE_FOLDER", Path("missing-folder")), \
                patch("step_scan_app.QMessageBox.warning") as warning:
            self.assertFalse(self.window.load_recorded_sequence())
        warning.assert_called_once()
        self.assertEqual(self.window.status_field_4.text(), "Recorded rapid scan failed")
        self.assertEqual(self.window.image_preview.overlays, [])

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
            self.assertEqual(self.window.status_field_3.text(), "0 % \u00b7 0:05 left")
            self.assertFalse(panel.scan_start_button.isEnabled())
            self.window._finish_simulated_acquisition()
        warning.assert_not_called()
        self.assertIsNone(self.window._measurement_thread)
        self.assertTrue(panel.scan_start_button.isEnabled())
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

    def test_measure_buttons_only_on_rapid_scan_and_step_scan_tabs(self):
        window = self.window
        buttons = (window.get_image_button, window.start_sequence_button)
        for tab, enabled in (
            ("Overview Map", False), ("Rapid Scan", True), ("Step Scan", True), ("Overview Map", False),
        ):
            with self.subTest(tab=tab):
                self._select_tab(tab)
                self.assertEqual([button.isEnabled() for button in buttons], [enabled, enabled])
                self.assertEqual(
                    buttons[0].toolTip(), "" if enabled else "Available on the Rapid Scan and Step Scan tabs"
                )
        # A fresh window opens on the Overview tab with both disabled.
        fresh = StepScanGui()
        self.assertEqual(fresh.parameter_panel.active_tab_name(), "Overview Map")
        self.assertFalse(fresh.get_image_button.isEnabled())
        self.assertFalse(fresh.start_sequence_button.isEnabled())
        fresh.close()

        # While an acquisition runs, changing to a measuring tab does not enable them.
        self._select_tab("Overview Map")
        window.parameter_panel.scan_start_button.click()
        self.assertTrue(window.simulation_running())
        self._select_tab("Rapid Scan")
        self.assertEqual([button.isEnabled() for button in buttons], [False, False])
        window._finish_simulated_acquisition()
        self.assertEqual([button.isEnabled() for button in buttons], [True, True])

    def test_new_overview_clears_rapid_scan_points_and_spectra(self):
        window = self.window
        panel = window.parameter_panel
        preview = window.image_preview
        self._draw_reference()
        reference_overlay = preview.reference_overlay
        self._run_sequence()
        rows = panel.rapid_point_count()
        self.assertGreater(rows, 0)
        panel.rapid_points_list.selectAll()
        self.assertTrue(panel.rapid_points_add_reference_button.isEnabled())
        self.assertTrue(window.spectrum_plot.getPlotItem().listDataItems())
        references = panel.reference_spectrum_paths()
        self.assertTrue(references)

        with patch("step_scan_app.QMessageBox.warning") as warning:
            panel.scan_start_button.click()
            window._finish_simulated_acquisition()
        warning.assert_not_called()
        self.app.processEvents()

        # Points, their states, spectra and highlights are gone; the plot is empty.
        self.assertEqual(preview.overlay_points(), [])
        self.assertEqual(preview.highlighted_points, [])
        self.assertEqual(panel.rapid_point_count(), 0)
        self.assertEqual(window.spectrum_plot.getPlotItem().listDataItems(), [])
        self.assertEqual(window.spectrum_channel_selector.count(), 0)
        self.assertFalse(window.spectrum_channel_selector.isEnabled())
        self.assertFalse(panel.rapid_points_add_reference_button.isEnabled())
        # The drift reference area and loaded reference spectra stay.
        self.assertIs(preview.reference_overlay, reference_overlay)
        self.assertTrue(any(overlay is reference_overlay for overlay in preview.overlays))
        self.assertEqual(panel.reference_spectrum_paths(), references)
        self.assertEqual(window.status_field_4.text(), "Overview Map (simulated) complete")

        # New points are named from P1 again.
        preview.overlays.append({"type": "point", "points": [QPointF(50.0, 50.0)]})
        preview._notify_points()
        self.assertEqual(preview.overlay_point_records()[0][2], "P1")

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
            handler, context, self.window.overview_map_parameters, overview=True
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
            Logic=SimpleNamespace(
                DefaultScanParameters=SimpleNamespace(Spawn=lambda: defaults),
                IsApproachingSample=False, IsInContactWithSample=True,
            ),
            Microscope=SimpleNamespace(IsRegulatorOutputEnabled=True),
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
        self.window.approach_sample.assert_not_called()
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
            Logic=SimpleNamespace(
                DefaultScanParameters=SimpleNamespace(Spawn=lambda: defaults),
                IsApproachingSample=False, IsInContactWithSample=True,
            ),
            Microscope=SimpleNamespace(IsRegulatorOutputEnabled=True),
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
        self.window.approach_sample.assert_not_called()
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
            Logic=SimpleNamespace(
                DefaultScanParameters=SimpleNamespace(Spawn=lambda: defaults),
                IsApproachingSample=False, IsInContactWithSample=True,
            ),
            Microscope=SimpleNamespace(IsRegulatorOutputEnabled=True),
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

    def test_y_axis_points_down_on_screen_only(self):
        preview = self.window.image_preview
        data = np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]])
        preview.set_image_data(data, "Z")
        # Row 0 (lowest value, low y) is drawn at the top, the last row at the bottom.
        top = preview.image.pixelColor(0, 0).lightness()
        bottom = preview.image.pixelColor(0, preview.image.height() - 1).lightness()
        self.assertLess(top, bottom)
        np.testing.assert_array_equal(preview.image_data, data)
        # Physical y grows downwards on screen; the mapping round-trips.
        canvas = preview._canvas_rect()
        top_phys = preview._screen_to_phys(QPointF(canvas.center().x(), canvas.top()))
        bottom_phys = preview._screen_to_phys(QPointF(canvas.center().x(), canvas.bottom()))
        self.assertLess(top_phys.y(), bottom_phys.y())
        point = QPointF(12.5, 34.0)
        back = preview._screen_to_phys(preview._phys_to_screen(point))
        self.assertAlmostEqual(back.x(), point.x())
        self.assertAlmostEqual(back.y(), point.y())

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


    def _reference_record(self, name="Si", amplitude=2.0, phase=0.5, wavenumber=None):
        wavenumber = np.linspace(500.0, 2500.0, 8) if wavenumber is None else wavenumber
        size = len(wavenumber)
        return {
            "name": name,
            "spectra": {
                "Wavenumber": wavenumber,
                "O1A": np.full(size, amplitude),
                "O1P": np.full(size, phase),
            },
            "path": Path(f"/data/{name} Spectra.txt"),
            "source": f"{name} Spectra.txt",
        }

    def _load_references(self, *records):
        panel = self.window.parameter_panel
        with patch("step_scan_app.read_reference_spectrum", side_effect=list(records)):
            return panel.load_reference_spectra([str(r["path"]) for r in records])

    def test_reference_spectra_group_is_in_rapid_scan_tab(self):
        panel = self.window.parameter_panel
        rapid_tab = panel.tabs.widget([panel.tabs.tabText(i) for i in range(panel.tabs.count())].index("Rapid Scan"))
        titles = [group.title() for group in rapid_tab.findChildren(type(panel.reference_spectra_list.parentWidget()))]
        self.assertIn("Reference spectra", titles)
        self.assertTrue(rapid_tab.isAncestorOf(panel.reference_load_button))
        self.assertTrue(panel.reference_apply_button.isCheckable())
        self.assertFalse(panel.reference_apply_button.isEnabled())
        self.assertEqual(panel.reference_spectra_count.text(), "0 spectra")

    def test_loading_reference_spectrum_file_lists_it_without_map_points(self):
        panel = self.window.parameter_panel
        path = next(SIMULATED_SEQUENCE_FOLDER.glob("*s1-dark/*NF S NORM*Spectra.txt"))
        self.assertEqual(panel.load_reference_spectra([str(path)]), 1)
        self.assertEqual(panel.reference_spectra_list.count(), 1)
        self.assertEqual(panel.reference_spectra_count.text(), "1 spectrum")
        record = panel.selected_reference_spectrum()
        self.assertIn("O2A", record["spectra"])
        self.assertEqual(panel.reference_spectrum_widget(0).coordinates_text(), path.name)
        self.assertTrue(panel.reference_apply_button.isEnabled())
        self.assertEqual(self.window.image_preview.overlay_points(), [])
        self.assertEqual(panel.rapid_point_count(), 0)

    def test_unreadable_reference_file_is_reported(self):
        panel = self.window.parameter_panel
        with patch("step_scan_app.read_reference_spectrum", side_effect=ValueError("bad file")), \
                patch("step_scan_app.QMessageBox.warning") as warning:
            self.assertEqual(panel.load_reference_spectra(["/data/broken.txt"]), 0)
        warning.assert_called_once()
        self.assertEqual(panel.reference_spectra_list.count(), 0)

    def test_apply_normalizes_amplitude_and_phase_with_pysnom(self):
        window = self.window
        panel = window.parameter_panel
        result = self._fourier_result(channels=("O1A", "O1P"))
        result["spectra"]["O1A"] = np.full(8, 6.0)
        result["spectra"]["O1P"] = np.full(8, 3.0)
        window._plot_spectrum(result)
        self._load_references(self._reference_record(amplitude=2.0, phase=0.5))
        window.spectrum_channel_selector.setCurrentText("O1A")
        np.testing.assert_allclose(self._plotted()[2], 6.0)

        panel.reference_apply_button.click()
        self.assertTrue(panel.reference_apply_button.isChecked())
        np.testing.assert_allclose(self._plotted()[2], 3.0)
        self.assertIn("/ reference", window.spectrum_plot.getAxis("left").labelText)

        window.spectrum_channel_selector.setCurrentText("O1P")
        np.testing.assert_allclose(self._plotted()[2], 2.5)
        self.assertEqual(window.spectrum_plot.getAxis("left").labelUnits, "rad")

        panel.reference_apply_button.click()
        np.testing.assert_allclose(self._plotted()[2], 3.0)

    def test_phase_normalization_wraps_like_pysnom(self):
        window = self.window
        result = self._fourier_result(channels=("O1P",))
        result["spectra"]["O1P"] = np.full(8, 3.0)
        window._plot_spectrum(result)
        self._load_references(self._reference_record(phase=-3.0))
        window.parameter_panel.reference_apply_button.click()
        np.testing.assert_allclose(self._plotted()[2], 6.0 - 2 * np.pi)

    def test_reference_on_other_axis_is_interpolated(self):
        window = self.window
        result = self._fourier_result(channels=("O1A",))
        result["spectra"]["O1A"] = np.full(8, 4.0)
        window._plot_spectrum(result)
        reference = self._reference_record(amplitude=1.0, wavenumber=np.linspace(400.0, 2600.0, 20))
        reference["spectra"]["O1A"] = reference["spectra"]["Wavenumber"] / 1000.0
        self._load_references(reference)
        window.parameter_panel.reference_apply_button.click()
        _, x, y = self._plotted()
        np.testing.assert_allclose(y, 4.0 / (x / 1000.0))

    def test_switching_selected_reference_renormalizes(self):
        window = self.window
        panel = window.parameter_panel
        result = self._fourier_result(channels=("O1A",))
        result["spectra"]["O1A"] = np.full(8, 8.0)
        window._plot_spectrum(result)
        self._load_references(self._reference_record("a", amplitude=2.0), self._reference_record("b", amplitude=4.0))
        self.assertEqual(panel.selected_reference_index(), 1)
        panel.reference_apply_button.click()
        np.testing.assert_allclose(self._plotted()[2], 2.0)
        panel.reference_spectra_list.setCurrentRow(0)
        np.testing.assert_allclose(self._plotted()[2], 4.0)

    def test_channel_missing_from_reference_is_shown_raw(self):
        window = self.window
        result = self._fourier_result(channels=("O1A", "O3A"))
        window._plot_spectrum(result)
        self._load_references(self._reference_record(amplitude=5.0))
        window.parameter_panel.reference_apply_button.click()
        window.spectrum_channel_selector.setCurrentText("O3A")
        np.testing.assert_allclose(self._plotted()[2], 2.0)
        self.assertNotIn("/ reference", window.spectrum_plot.getAxis("left").labelText)

    def test_deleting_references_renumbers_and_releases_apply(self):
        panel = self.window.parameter_panel
        self._load_references(self._reference_record("a"), self._reference_record("b"))
        panel.reference_spectrum_widget(0).delete_button.click()
        self.assertEqual(panel.reference_spectra_list.count(), 1)
        self.assertEqual(panel.reference_spectrum_widget(0).index_label.text(), "1")
        self.assertEqual(panel.reference_spectrum_widget(0).name(), "b")
        panel.reference_spectra_list.setCurrentRow(0)
        panel.reference_apply_button.click()
        panel.delete_selected_reference_spectrum()
        self.assertEqual(panel.reference_spectra_count.text(), "0 spectra")
        self.assertFalse(panel.reference_apply_button.isChecked())
        self.assertFalse(panel.reference_apply_button.isEnabled())
        self.assertIsNone(panel.active_reference_spectrum())

    def test_add_selected_point_spectra_to_references(self):
        window = self.window
        panel = window.parameter_panel
        button = panel.rapid_points_add_reference_button
        self.assertFalse(button.isEnabled())
        self._run_sequence()
        self.assertEqual(panel.reference_spectra_list.count(), 1)  # Si reference
        self.assertFalse(button.isEnabled())

        panel.rapid_point_item(0).setSelected(True)
        panel.rapid_point_item(2).setSelected(True)
        self.assertTrue(button.isEnabled())
        button.click()

        self.assertEqual(panel.reference_spectra_list.count(), 3)
        self.assertEqual(panel.reference_spectra_count.text(), "3 spectra")
        self.assertEqual(panel.reference_spectrum_widget(1).name(), "P1_TiO2-Ta2O5-850-air-s1-dark")
        self.assertEqual(panel.reference_spectrum_widget(2).name(), "P3_TiO2-Ta2O5-850-air-s3-bright")
        self.assertIn("Point 1", panel.reference_spectrum_widget(1).coordinates_text())
        self.assertEqual(panel.selected_reference_index(), 2)
        # Only file references count as loaded files.
        self.assertEqual(panel.reference_spectrum_paths(), [SIMULATED_REFERENCE_FILE])
        self.assertEqual(window.status_field_4.text(), "Added 2 point spectra to the references")

        # The reference is a copy: it normalizes the point's own spectrum to 1.
        point = window.image_preview.point_spectra()[2]
        reference = panel.selected_reference_spectrum()["spectra"]
        self.assertIsNot(reference["O2A"], point["O2A"])
        np.testing.assert_array_equal(reference["O2A"], point["O2A"])
        panel.rapid_points_list.clearSelection()
        panel.rapid_point_item(2).setSelected(True)
        window.spectrum_channel_selector.setCurrentText("O2A")
        panel.reference_apply_button.click()
        y = self._plotted()[2]
        np.testing.assert_allclose(y[np.isfinite(y)], 1.0)

    def test_add_to_references_is_disabled_for_points_without_spectra(self):
        window = self.window
        panel = window.parameter_panel
        preview = window.image_preview
        preview.overlays.append({"type": "point", "points": [QPointF(50.0, 50.0)]})
        preview._notify_points()
        panel.rapid_point_item(0).setSelected(True)
        self.assertFalse(panel.rapid_points_add_reference_button.isEnabled())
        window._add_point_spectra_to_references([0])
        self.assertEqual(panel.reference_spectra_list.count(), 0)

    def test_point_rows_show_measurement_status_icons(self):
        preview = self.window.image_preview
        panel = self.window.parameter_panel
        preview.overlays.append({"type": "point", "points": [QPointF(50.0, 50.0)]})
        preview.overlays.append({
            "type": "point", "points": [QPointF(51.0, 50.0)], "spectra": {0: {"O2A": np.ones(4)}},
        })
        preview._notify_points()
        self.assertEqual(preview.point_statuses(), ["pending", "measured"])
        self.assertEqual([panel.point_status(row) for row in range(2)], ["pending", "measured"])
        widget = panel.rapid_point_widget(0)
        self.assertEqual(widget.status_label.toolTip(), "Not measured")
        self.assertFalse(widget.status_label.pixmap().isNull())

        self.assertTrue(preview.set_point_state(preview.overlays[0], 0, "measuring"))
        self.assertEqual(panel.point_status(0), "measuring")
        self.assertEqual(widget.status_label.toolTip(), "Measuring")
        # The icons are coloured: blue hourglass, green check.
        def dominant(status):
            image = point_status_pixmap(status).toImage()
            colors = [image.pixelColor(x, y) for x in range(image.width()) for y in range(image.height())]
            opaque = [c for c in colors if c.alpha() > 200]
            return max(("red", "green", "blue"), key=lambda ch: sum(getattr(c, ch)() for c in opaque))
        self.assertEqual(dominant("measuring"), "blue")
        self.assertEqual(dominant("measured"), "green")

    def test_measured_points_are_locked_and_checked_on_the_image(self):
        window = self.window
        window.show()
        self.app.processEvents()
        preview = window.image_preview
        preview.set_overlay_editing_enabled(True)
        point = {"type": "point", "points": [QPointF(50.0, 50.0)]}
        line = {"type": "line", "points": [QPointF(48.5, 48.8), QPointF(51.5, 48.8)], "spacing": 1.0}
        preview.overlays.extend([point, line])
        preview._notify_points()

        def drag(phys, by):
            start = preview._phys_to_screen(phys).toPoint()
            QTest.mousePress(preview, Qt.LeftButton, pos=start)
            QTest.mouseMove(preview, start + by)
            QTest.mouseRelease(preview, Qt.LeftButton, pos=start + by)

        def checks_at(phys):
            image = preview.grab().toImage()
            ratio = image.devicePixelRatio()
            center = preview._phys_to_screen(phys) + QPointF(8.0, -8.0)
            return sum(
                1
                for dx in range(-4, 5)
                for dy in range(-4, 5)
                if (lambda c: c.green() > 150 and c.green() > c.red() + 60)(
                    image.pixelColor(int((center.x() + dx) * ratio), int((center.y() + dy) * ratio))
                )
            )

        offset = type(preview._phys_to_screen(QPointF(0, 0)).toPoint())(25, 0)
        self.assertFalse(preview.overlay_locked(point))
        drag(QPointF(50.0, 50.0), offset)
        moved = QPointF(point["points"][0])
        self.assertGreater(moved.x(), 50.0)
        self.assertEqual(checks_at(moved), 0)

        # Measured: the point cannot be dragged, has no handles and shows a check.
        preview.set_point_state(point, 0, "measured", {"O2A": np.ones(4)})
        self.assertTrue(preview.overlay_locked(point))
        drag(moved, offset)
        self.assertEqual(point["points"][0], moved)
        self.assertGreater(checks_at(moved), 0)

        # One point of a line being measured locks the whole line.
        preview.set_point_state(line, 1, "measuring")
        self.assertTrue(preview.overlay_locked(line))
        original = list(line["points"])
        drag(original[1], offset)
        drag(QPointF(50.0, 48.8), offset)
        self.assertEqual(line["points"], original)
        with patch.object(preview, "_show_spacing_dialog") as dialog:
            QTest.mouseDClick(preview, Qt.LeftButton, pos=preview._phys_to_screen(QPointF(50.0, 48.8)).toPoint())
        dialog.assert_not_called()
        self.assertEqual(checks_at(QPointF(49.5, 48.8)), 0)
        preview.set_point_state(line, 1, "measured", {"O2A": np.ones(4)})
        self.assertGreater(checks_at(QPointF(49.5, 48.8)), 0)
        self.assertEqual(checks_at(QPointF(48.5, 48.8)), 0)

        # Locked points can still be deleted.
        preview.delete_points([0])
        self.assertFalse(any(overlay is point for overlay in preview.overlays))

    def test_spacing_dialog_shows_its_values(self):
        from PySide6.QtWidgets import QDialog, QDoubleSpinBox

        window = self.window
        window.show()
        self.app.processEvents()
        preview = window.image_preview
        seen = {}

        def fake_exec(dialog):
            dialog.show()
            self.app.processEvents()
            spins = [
                spin for spin in dialog.findChildren(QDoubleSpinBox)
                if spin.accessibleName() in ("spacing", "dx", "dy")
            ]
            seen["values"] = [spin.text() for spin in spins]
            # The text area is wide enough to show the number.
            seen["widths"] = [spin.lineEdit().width() for spin in dialog.findChildren(QDoubleSpinBox)]
            seen["count"] = dialog.findChild(QLabel, "spacingCount").text()
            spins[0].setValue(500.0)
            seen["after"] = dialog.findChild(QLabel, "spacingCount").text()
            return QDialog.Accepted

        for overlay, values, count, after in (
            ({"type": "line", "points": [QPointF(49.0, 50.0), QPointF(51.0, 50.0)], "spacing": 1.0},
             ["1000.0 nm"], "3 points", "5 points"),
            ({"type": "rectangle", "points": [QPointF(49.0, 49.0), QPointF(51.0, 50.0)],
              "spacing_x": 1.0, "spacing_y": 0.5},
             ["1000.0 nm", "500.0 nm"], "9 points", "15 points"),
        ):
            with self.subTest(kind=overlay["type"]), patch.object(QDialog, "exec", fake_exec):
                preview.overlays.append(overlay)
                preview._show_spacing_dialog(overlay, QPointF(100.0, 100.0))
                self.assertEqual(seen["values"], values)
                self.assertTrue(all(width > 60 for width in seen["widths"]), seen["widths"])
                self.assertEqual(seen["count"], count)
                self.assertEqual(seen["after"], after)
                self.assertAlmostEqual(overlay.get("spacing", overlay.get("spacing_x")), 0.5)

    def test_line_dialog_sets_length_and_angle(self):
        from PySide6.QtWidgets import QDialog, QDoubleSpinBox

        preview = self.window.image_preview

        def line():
            overlay = {
                "type": "line", "points": [QPointF(49.0, 49.0), QPointF(51.0, 50.5)], "spacing": 0.5,
                "excluded": {1},
            }
            preview.overlays.append(overlay)
            return overlay

        def run(overlay, edits, result):
            def fake_exec(dialog):
                spins = {spin.accessibleName(): spin for spin in dialog.findChildren(QDoubleSpinBox)}
                fake_exec.shown = {name: spin.text() for name, spin in spins.items()}
                before = (list(overlay["points"]), overlay.get("spacing"), overlay.get("excluded"))
                for name, value in edits.items():
                    spins[name].setValue(value)
                # Nothing is cast on the image until the edit is accepted.
                self.assertEqual(
                    (list(overlay["points"]), overlay.get("spacing"), overlay.get("excluded")), before
                )
                fake_exec.count = dialog.findChild(QLabel, "spacingCount").text()
                return result
            with patch.object(QDialog, "exec", fake_exec):
                preview._show_spacing_dialog(overlay, QPointF(0.0, 0.0))
            return fake_exec.shown, fake_exec.count

        # The fields show the drawn line: 2.5 um long at atan(1.5 / 2).
        overlay = line()
        shown, count = run(overlay, {}, QDialog.Accepted)
        self.assertEqual(shown, {"length": "2.500 um", "angle": "36.9\u00b0", "spacing": "500.0 nm"})
        self.assertEqual(count, "5 points")  # 6 on the grid, one deleted
        # OK without edits keeps the exact end point and the deleted point.
        self.assertEqual(overlay["points"][1], QPointF(51.0, 50.5))
        self.assertEqual(overlay["excluded"], {1})

        # Length and angle move the end point around the fixed start.
        # The dialog counts the points of the edited line before OK.
        _, count = run(overlay, {"length": 3.0, "angle": 90.0}, QDialog.Accepted)
        self.assertEqual(count, "7 points")
        start, end = overlay["points"]
        self.assertEqual(start, QPointF(49.0, 49.0))
        self.assertAlmostEqual(end.x(), 49.0)
        self.assertAlmostEqual(end.y(), 52.0)
        self.assertNotIn("excluded", overlay)
        self.assertEqual(len(preview._generated_points(overlay)), 7)

        run(overlay, {"angle": -135.0}, QDialog.Accepted)
        end = overlay["points"][1]
        self.assertAlmostEqual(end.x(), 49.0 - 3.0 / math.sqrt(2))
        self.assertAlmostEqual(end.y(), 49.0 - 3.0 / math.sqrt(2))

        # Cancel puts the line back as it was.
        overlay = line()
        run(overlay, {"length": 1.0, "angle": 0.0, "spacing": 100.0}, QDialog.Rejected)
        self.assertEqual(overlay["points"], [QPointF(49.0, 49.0), QPointF(51.0, 50.5)])
        self.assertEqual(overlay["spacing"], 0.5)
        self.assertEqual(overlay["excluded"], {1})

    def test_point_measured_mid_drag_returns_to_its_place(self):
        window = self.window
        window.show()
        self.app.processEvents()
        preview = window.image_preview
        preview.set_overlay_editing_enabled(True)
        point = {"type": "point", "points": [QPointF(50.0, 50.0)]}
        preview.overlays.append(point)
        start = preview._phys_to_screen(QPointF(50.0, 50.0)).toPoint()
        QTest.mousePress(preview, Qt.LeftButton, pos=start)
        QTest.mouseMove(preview, start + type(start)(25, 0))
        self.assertNotEqual(point["points"][0], QPointF(50.0, 50.0))
        preview.set_point_state(point, 0, "measuring")
        self.assertEqual(point["points"][0], QPointF(50.0, 50.0))
        QTest.mouseMove(preview, start + type(start)(40, 0))
        QTest.mouseRelease(preview, Qt.LeftButton, pos=start + type(start)(40, 0))
        self.assertEqual(point["points"][0], QPointF(50.0, 50.0))

    def test_progress_text_formatting(self):
        self.assertEqual(format_duration(0), "0:00")
        self.assertEqual(format_duration(194.2), "3:15")
        self.assertEqual(format_duration(3725), "1:02:05")
        self.assertEqual(format_progress(0.42, 195), "42 % \u00b7 3:15 left")
        self.assertEqual(format_progress(0.5, None), "50 %")
        self.assertEqual(format_progress(1.3, -2), "100 % \u00b7 0:00 left")

    def test_real_measurement_shows_scan_progress_instead_of_integration_time(self):
        window = self.window
        window._show_measurement_progress(0.42, 195.0)
        self.assertEqual(window.status_field_3.text(), "42 % \u00b7 3:15 left")
        window._show_measurement_progress(0.1, None)
        self.assertEqual(window.status_field_3.text(), "10 %")

    def test_measurement_worker_monitors_progress_while_waiting(self):
        from step_scan_app import SingleMeasurementWorker
        measurement = Mock()
        measurement.__enter__ = Mock(return_value=measurement)
        measurement.__exit__ = Mock(return_value=False)
        measurement.is_completed = True
        measurement.data = {"Z": np.zeros((2, 2))}
        context = SimpleNamespace(
            Logic=SimpleNamespace(DefaultScanParameters=SimpleNamespace(
                Spawn=lambda: SimpleNamespace(LaserSourceTargetWavelength=1.5)
            ))
        )
        handler = SimpleNamespace(connected=True, scan=None)
        worker = SingleMeasurementWorker(handler, context, StepScanParameters(), overview=True)
        events = []
        monitor = Mock()
        monitor.return_value.__enter__ = Mock(side_effect=lambda: events.append("monitor"))
        monitor.return_value.__exit__ = Mock(side_effect=lambda *a: events.append("done") or False)
        measurement.wait_for_scan.side_effect = lambda: events.append("wait")
        with patch("step_scan_app.CustomWhiteLightScan", return_value=measurement), \
                patch("step_scan_app.ScanProgressMonitor", monitor):
            worker.run()
        self.assertEqual(events, ["monitor", "wait", "done"])
        self.assertIs(monitor.call_args.args[0], measurement)
        self.assertIs(monitor.call_args.args[1], context)

    def test_phase_rotation_tool_opens_popup_from_spectrum_toolbar(self):
        window = self.window
        window.show()
        self.app.processEvents()
        button = window.phase_rotation_button
        self.assertIs(button.parentWidget(), window.spectrum_toolbar)
        self.assertGreater(button.y(), window.spectrum_colors_button.y())
        popup = window.phase_rotation_popup
        button.click()
        self.app.processEvents()
        self.assertTrue(popup.isVisible())
        self.assertFalse(button.isChecked())
        self.assertFalse(popup.is_enabled())
        self.assertEqual(popup.parameters(), {"degree": 0.0, "wn_ref": 1000.0, "constant_shift": False})

        # Editing a parameter switches the rotation on; constant shift disables wn_ref.
        popup.degree_spin.setValue(45.0)
        self.assertTrue(popup.is_enabled())
        self.assertTrue(button.isChecked())
        popup.constant_box.setChecked(True)
        self.assertFalse(popup.wn_ref_spin.isEnabled())
        self.assertEqual(popup.parameters(), {"degree": 45.0, "wn_ref": 1000.0, "constant_shift": True})
        popup.enabled_box.setChecked(False)
        self.assertFalse(button.isChecked())

    def _phase_result(self):
        result = self._fourier_result(channels=("O1A", "O1P"))
        result["spectra"]["O1A"] = np.full(8, 3.0)
        result["spectra"]["O1P"] = np.full(8, 0.5)
        return result

    def test_phase_rotation_rotates_phase_channels_with_pysnom(self):
        window = self.window
        popup = window.phase_rotation_popup
        window._plot_spectrum(self._phase_result())
        window.spectrum_channel_selector.setCurrentText("O1P")
        wavenumber = np.linspace(500.0, 2500.0, 8)

        # Linear with wavenumber: 90 degrees at 1000 cm-1.
        popup.wn_ref_spin.setValue(1000.0)
        popup.degree_spin.setValue(90.0)
        expected = np.angle(np.exp(1j * (0.5 + wavenumber * np.pi / 2 / 1000.0)))
        np.testing.assert_allclose(self._plotted()[2], expected)
        self.assertIn("rotated", window.spectrum_plot.getAxis("left").labelText)
        self.assertEqual(window.status_field_4.text(), "Phase rotated 90\u00b0 at 1000 cm\u207b\u00b9")

        # Constant shift: 90 degrees everywhere.
        popup.constant_box.setChecked(True)
        np.testing.assert_allclose(self._plotted()[2], 0.5 + np.pi / 2)
        self.assertEqual(window.status_field_4.text(), "Phase rotated 90\u00b0 constant")

        # Amplitude channels are left alone.
        window.spectrum_channel_selector.setCurrentText("O1A")
        np.testing.assert_allclose(self._plotted()[2], 3.0)
        self.assertNotIn("rotated", window.spectrum_plot.getAxis("left").labelText)

        window.spectrum_channel_selector.setCurrentText("O1P")
        popup.enabled_box.setChecked(False)
        np.testing.assert_allclose(self._plotted()[2], 0.5)
        self.assertEqual(window.status_field_4.text(), "Phase rotation off")

    def test_phase_rotation_follows_reference_normalization(self):
        window = self.window
        window._plot_spectrum(self._phase_result())
        window.spectrum_channel_selector.setCurrentText("O1P")
        self._load_references(self._reference_record(phase=0.2))
        window.parameter_panel.reference_apply_button.click()
        popup = window.phase_rotation_popup
        popup.constant_box.setChecked(True)
        popup.degree_spin.setValue(-30.0)
        np.testing.assert_allclose(self._plotted()[2], 0.3 - np.pi / 6)
        self.assertIn("/ reference, rotated", window.spectrum_plot.getAxis("left").labelText)

    def test_tip_state_field_follows_connection_live(self):
        window = self.window
        bar_fields = [w for w in window.statusBar().findChildren(QLabel) if w.frameShape()]
        self.assertIn(window.tip_status, bar_fields)
        self.assertEqual(window.tip_status.text(), "Tip: \u2014")

        logic = SimpleNamespace(IsApproachingSample=False, IsInContactWithSample=False)
        microscope = SimpleNamespace(IsRegulatorOutputEnabled=False, IsRegulatorSetpointReachedZ=False)
        context = SimpleNamespace(Logic=logic, Microscope=microscope)
        window._connection_succeeded(Mock(), context, None, None, None)

        def wait(state):
            deadline = time.monotonic() + 3
            while window.tip_state != state and time.monotonic() < deadline:
                QTest.qWait(10)
            return window.tip_state == state
        try:
            self.assertTrue(wait("retracted"))
            self.assertIn("Retracted", window.tip_status.text())
            logic.IsApproachingSample = True
            self.assertTrue(wait("approaching"))
            self.assertIn("Approaching", window.tip_status.text())
            logic.IsApproachingSample = False
            logic.IsInContactWithSample = True
            microscope.IsRegulatorOutputEnabled = True
            self.assertTrue(wait("contact"))
            self.assertIn("In contact", window.tip_status.text())
            self.assertIn("#22c55e", window.tip_status.text())
            # neaSCAN retracts the tip: the SDK's contact flag stays set.
            microscope.IsRegulatorOutputEnabled = False
            self.assertTrue(wait("retracted"))
        finally:
            window._clear_connection_state()
        self.assertIsNone(window._tip_monitor)
        self.assertEqual(window.tip_status.text(), "Tip: \u2014")

    def _process_until(self, condition, timeout=5.0):
        # Not QTest.qWait: it holds the GIL, so a worker thread that finishes
        # meanwhile can block for good.
        deadline = time.monotonic() + timeout
        while not condition() and time.monotonic() < deadline:
            self.app.processEvents()
            time.sleep(0.01)
        self.assertTrue(condition())

    def test_disconnect_leaves_the_tip_and_says_so(self):
        window = self.window
        for contact, text in (
            (True, "Disconnected, tip still in contact"), (False, "Disconnected"),
        ):
            with self.subTest(contact=contact):
                context = SimpleNamespace(
                    Logic=SimpleNamespace(IsApproachingSample=False, IsInContactWithSample=contact),
                    Microscope=SimpleNamespace(IsRegulatorOutputEnabled=contact),
                )
                handler, depart = Mock(), Mock()
                window._connection_succeeded(handler, context, None, None, depart)
                self._process_until(lambda: window.tip_state is not None)
                window.disconnect_requested()
                self._process_until(lambda: window._disconnect_thread is None)
                self.assertFalse(window.connected)
                handler.close.assert_called_once_with()
                depart.assert_not_called()
                self.assertEqual(window.status_field_4.text(), text)

    def _connected_window(self, contact=True):
        """The window connected to a fake instrument; returns its handler."""
        context = SimpleNamespace(
            Logic=SimpleNamespace(IsApproachingSample=False, IsInContactWithSample=contact),
            Microscope=SimpleNamespace(IsRegulatorOutputEnabled=contact),
        )
        handler = Mock(connected=True)
        depart = handler.depart = Mock()
        self.window._connection_succeeded(handler, context, None, None, depart)
        return handler

    def _partial(self, rows, channels=("Z", "O2A")):
        data = {}
        for factor, name in enumerate(channels, 1):
            values = factor * np.add.outer(np.arange(6.0) ** 2, np.arange(8.0))
            values[rows:] = np.nan
            data[name] = values
        return data

    def test_unmeasured_pixels_are_transparent(self):
        preview = self.window.image_preview
        preview.set_image_data(self._partial(2)["Z"], "Z")
        # Row 0 is at the top.
        self.assertEqual(preview.image.pixelColor(3, 0).alpha(), 255)
        self.assertEqual(preview.image.pixelColor(3, 1).alpha(), 255)
        self.assertEqual(preview.image.pixelColor(3, 2).alpha(), 0)

    def test_the_image_is_shown_while_it_is_measured(self):
        window, preview = self.window, self.window.image_preview
        window.show()
        self._connected_window()
        proceed = threading.Event()
        measurement = MagicMock()
        measurement.__enter__.return_value = measurement
        measurement.is_completed = True
        measurement.data = self._partial(6)
        measurement.wait_for_scan.side_effect = lambda: proceed.wait(5)
        window.context.Logic.DefaultScanParameters = MagicMock()
        with patch("step_scan_app.CustomWhiteLightScan", return_value=measurement), \
             patch("step_scan_app.ScanProgressMonitor"), \
             patch("step_scan_app.LiveImageMonitor") as monitor:
            window.start_overview_map()
            try:
                self._process_until(lambda: measurement.wait_for_scan.called)
                report = monitor.call_args.args[1]
                report(self._partial(2))
                self._process_until(lambda: preview.image_data is not None)
                self.assertEqual(np.isfinite(preview.image_data).sum(), 16)
                self.assertTrue(window.measurement_running())
                # Another channel can be chosen meanwhile, and stays.
                window.image_channel_selector.setCurrentText("O2A")
                self.assertTrue(window.status_field_2.text().startswith("Measuring"))
                preview.view_size, zoom = preview.view_size / 2, preview.view_size / 2
                report(self._partial(3, ("Z",)))
                report(self._partial(4))
                self._process_until(lambda: np.isfinite(preview.image_data).sum() == 32)
                self.assertEqual(preview.image_channel, "O2A")
            finally:
                proceed.set()
            self._process_until(lambda: window._measurement_thread is None)
        np.testing.assert_array_equal(preview.image_data, measurement.data["O2A"])
        self.assertEqual(preview.view_size, zoom)
        self.assertEqual(window.status_field_2.text(), "Measured: O2A")

    def test_levelling_a_partial_image_uses_its_finished_lines(self):
        window = self.window
        window.line_level_button.setChecked(True)
        window.plane_level_button.setChecked(True)
        few = self._partial(2)["Z"]
        self.assertIs(window._display_data(few), few)
        partial = self._partial(5)["Z"]
        partial[4, 3:] = np.nan
        shown = window._display_data(partial)
        self.assertEqual(shown.shape, partial.shape)
        self.assertTrue(np.isfinite(shown[:4]).all())
        self.assertTrue(np.isnan(shown[4:]).all())

    def test_the_simulated_overview_builds_up(self):
        window, preview = self.window, self.window.image_preview
        window.simulated_overview_ms = 1500
        window.show()
        window.start_overview_map()
        self._process_until(lambda: preview.image_data is not None)
        self.assertTrue(window.measurement_running())
        self.assertTrue(np.isnan(preview.image_data).any())
        self._process_until(lambda: not window.measurement_running())
        self.assertTrue(np.isfinite(preview.image_data).all())

    def test_the_tip_marker_follows_the_microscope_while_connected(self):
        window, preview = self.window, self.window.image_preview
        window.show()
        self._connected_window()
        microscope = window.context.Microscope
        for x, y in ((48.5, 51.0), (50.25, 49.75)):
            microscope.TipPhysicalPosition = SimpleNamespace(X=x, Y=y)
            self._process_until(lambda: preview.tip_position == QPointF(x, y))
        window.disconnect_requested()
        self._process_until(lambda: window._disconnect_thread is None)
        self.assertIsNone(window._tip_position_monitor)
        microscope.TipPhysicalPosition = SimpleNamespace(X=10.0, Y=10.0)
        time.sleep(0.15)
        self.app.processEvents()
        # The last known position stays.
        self.assertEqual(preview.tip_position, QPointF(50.25, 49.75))

    def test_the_scan_area_button_outlines_the_overview_area(self):
        window, preview = self.window, self.window.image_preview
        panel = window.parameter_panel
        window.show()
        self.assertFalse(panel.show_scan_area_button.isChecked())
        self.assertIsNone(preview.scan_area_rect())
        hidden = preview.grab().toImage()

        def assert_outlines(x, y, width, height):
            rect = preview.scan_area_rect()
            low = preview._phys_to_screen(QPointF(x - width / 2, y - height / 2))
            high = preview._phys_to_screen(QPointF(x + width / 2, y + height / 2))
            for value, expected in (
                (rect.left(), low.x()), (rect.top(), low.y()),
                (rect.right(), high.x()), (rect.bottom(), high.y()),
            ):
                self.assertAlmostEqual(value, expected)

        panel.show_scan_area_button.click()
        assert_outlines(50, 50, 5, 5)
        # It follows the fields.
        panel.scanner_position_x.setValue(49.5)
        panel.scanner_position_y.setValue(50.5)
        panel.scan_area_x.setValue(3)
        panel.scan_area_y.setValue(2)
        assert_outlines(49.5, 50.5, 3, 2)
        self.assertNotEqual(preview.grab().toImage(), hidden)
        # The mouse pans instead of changing it, and it is no overlay.
        view = QPointF(preview.view_center)
        start = preview.scan_area_rect().topLeft().toPoint()
        QTest.mousePress(preview, Qt.LeftButton, pos=start)
        QTest.mouseMove(preview, start + QPoint(30, 20))
        QTest.mouseRelease(preview, Qt.LeftButton, pos=start + QPoint(30, 20))
        self.assertNotEqual(preview.view_center, view)
        assert_outlines(49.5, 50.5, 3, 2)
        self.assertEqual((panel.scan_area_x.value(), panel.scan_area_y.value()), (3, 2))
        self.assertEqual(preview.overlays, [])
        panel.scan_area_x.setValue(0)
        self.assertIsNone(preview.scan_area_rect())
        panel.scan_area_x.setValue(3)
        panel.show_scan_area_button.click()
        self.assertIsNone(preview.scan_area_rect())

    def test_the_tip_marker_stays_without_an_overview_area(self):
        window, preview = self.window, self.window.image_preview
        window.show()
        shown = preview.grab().toImage()
        for control in (window.parameter_panel.scan_area_x, window.parameter_panel.scan_area_y):
            control.setValue(0)
            self.assertEqual(preview.grab().toImage(), shown)
            self.assertIsNotNone(preview._drawn_tip)

    def _drag_tip(self, dx=60, dy=40, release=True):
        """Drag the tip marker by (dx, dy) px; returns the target in um."""
        preview = self.window.image_preview
        start = preview._phys_to_screen(preview.tip_position).toPoint()
        end = start + QPoint(dx, dy)
        offset = preview._screen_to_phys(QPointF(start)) - preview.tip_position
        QTest.mousePress(preview, Qt.LeftButton, pos=start)
        QTest.mouseMove(preview, end)
        if release:
            QTest.mouseRelease(preview, Qt.LeftButton, pos=end)
        return preview._screen_to_phys(QPointF(end)) - offset

    def test_dragging_the_tip_marker_moves_the_tip_on_release(self):
        window, preview = self.window, self.window.image_preview
        window.show()
        self._connected_window()
        view = QPointF(preview.view_center)
        with patch("step_scan_app.move_tip") as move:
            self._drag_tip(release=False)
            move.assert_not_called()
            self.assertIsNotNone(preview.tip_target)
            preview.grab()
            # The tip is still where it was.
            self.assertEqual(preview.tip_position, QPointF(50, 50))
            preview.cancel_tip_drag()
            target = self._drag_tip()
        move.assert_called_once()
        self.assertAlmostEqual(move.call_args.args[0], target.x())
        self.assertAlmostEqual(move.call_args.args[1], target.y())
        self.assertGreater(target.x(), 50)
        self.assertGreater(target.y(), 50)
        self.assertIsNone(preview.tip_target)
        # The marker follows the real tip, and the view was not panned.
        self.assertEqual(preview.tip_position, QPointF(50, 50))
        self.assertEqual(preview.view_center, view)
        self.assertTrue(window.status_field_4.text().startswith("Moving tip to"))

    def test_tip_drags_that_do_not_move_the_tip(self):
        window, preview = self.window, self.window.image_preview
        window.show()
        self._connected_window()
        with patch("step_scan_app.move_tip") as move:
            # A click, a release outside the image, another button.
            self._drag_tip(0, 0)
            self._drag_tip(-5000, 0)
            self._drag_tip(release=False)
            QTest.mousePress(preview, Qt.RightButton, pos=QPoint(100, 100))
            QTest.mouseRelease(preview, Qt.LeftButton, pos=QPoint(100, 100))
            # While measuring, dragging pans as before.
            window._simulation_busy = True
            view = QPointF(preview.view_center)
            self._drag_tip()
            window._simulation_busy = False
            self.assertNotEqual(preview.view_center, view)
            move.assert_not_called()
        self.assertIsNone(preview.tip_target)

    def test_a_refused_tip_move_is_reported(self):
        self.window.show()
        self._connected_window()
        with patch("step_scan_app.move_tip", side_effect=RuntimeError("busy")), \
             patch("step_scan_app.QMessageBox.critical") as critical:
            self._drag_tip()
        self.assertIn("busy", critical.call_args.args[2])
        self.assertEqual(self.window.status_field_4.text(), "Tip not moved")

    def test_offline_dragging_moves_only_the_marker(self):
        window, preview = self.window, self.window.image_preview
        window.show()
        with patch("step_scan_app.move_tip") as move:
            target = self._drag_tip()
        move.assert_not_called()
        self.assertAlmostEqual(preview.tip_position.x(), target.x())
        self.assertAlmostEqual(preview.tip_position.y(), target.y())

    def test_the_tip_target_stays_in_the_scanner_range(self):
        preview = self.window.image_preview
        self.window.show()
        preview.set_tip_position(99.9, 0.1)
        preview._start_tip_drag(preview._phys_to_screen(preview.tip_position))
        preview._drag_tip(preview._phys_to_screen(QPointF(130.0, -20.0)))
        self.assertEqual(preview.tip_target, QPointF(100.0, 0.0))

    def test_points_and_tools_come_before_the_tip_marker(self):
        preview = self.window.image_preview
        self.window.show()
        preview.set_overlay_editing_enabled(True)
        center = preview._phys_to_screen(preview.tip_position)
        self.assertTrue(preview._tip_hit(center))
        # Inside an area the tip can be grabbed, on a point it cannot.
        preview.overlays.append({"type": "rectangle", "points": [QPointF(49, 49), QPointF(51, 51)]})
        self.assertTrue(preview._tip_hit(center))
        preview.overlays.append({"type": "point", "points": [QPointF(50, 50)]})
        self.assertFalse(preview._tip_hit(center))
        preview.overlays.clear()
        preview.active_tool = "line"
        self.assertFalse(preview._tip_hit(center))

    def test_the_tip_marker_is_repainted_for_visible_moves_only(self):
        preview = self.window.image_preview
        self.window.show()
        self.app.processEvents()
        preview.set_tip_position(50.0, 50.0)
        preview.repaint()
        pixel = preview.view_size / preview._canvas_rect().width()

        def repaints(x):
            with patch.object(preview, "update") as update:
                preview.set_tip_position(x, 50.0)
            return update.called

        self.assertFalse(repaints(50.0 + 0.1 * pixel))
        self.assertTrue(repaints(50.0 + 2 * pixel))
        # Small steps add up to a visible move.
        self.assertTrue(repaints(50.0 + 0.8 * pixel))
        # Out of view: once to remove the marker, then not again.
        self.assertTrue(repaints(500.0))
        preview.repaint()
        self.assertFalse(repaints(501.0))
        self.assertTrue(repaints(50.0))

    def test_closing_the_window_disconnects_and_leaves_the_tip(self):
        handler = self._connected_window()
        self.window.close()
        handler.close.assert_called_once_with()
        handler.depart.assert_not_called()
        self.assertFalse(self.window.connected)
        self.assertIsNone(self.window._tip_monitor)
        self.window.close()
        handler.close.assert_called_once_with()

    def test_closing_goes_on_if_disconnecting_fails_or_hangs(self):
        released = threading.Event()
        self.addCleanup(released.set)
        for close, reported in (
            (Mock(side_effect=RuntimeError("no server")), "RuntimeError: no server"), (released.wait, ""),
        ):
            with self.subTest(close=close):
                self.window = StepScanGui()
                self._connected_window().close = close
                with patch("step_scan_app.DISCONNECT_ON_CLOSE_SECONDS", 0.2):
                    if reported:
                        # The error is logged, with its traceback.
                        with self.assertLogs("step_scan_app", logging.ERROR) as logs:
                            self.assertTrue(self.window.close())
                        self.assertIn(reported, "\n".join(logs.output))
                        self.assertNotIn("NameError", "\n".join(logs.output))
                    else:
                        with self.assertNoLogs("step_scan_app", logging.ERROR):
                            self.assertTrue(self.window.close())
                self.assertFalse(self.window.connected)

    def test_closing_cancels_a_single_scan_before_disconnecting(self):
        window, calls = self.window, []
        cancelled, waiting = threading.Event(), threading.Event()
        handler = self._connected_window()
        handler.close.side_effect = lambda: calls.append("disconnect")

        def fourier_scan(*_args, started, **_options):
            started(SimpleNamespace(cancel_scan=lambda: (calls.append("cancel"), cancelled.set())))
            waiting.set()
            if not cancelled.wait(5.0):
                raise AssertionError("not cancelled")
            calls.append("scan ended")
            raise RuntimeError("cancelled")

        self._process_until(lambda: window.tip_state is not None)
        with patch("step_scan_app.fourier_scan", fourier_scan), \
                patch("step_scan_app.QMessageBox.critical") as critical:
            window.get_image()
            self._process_until(waiting.is_set)
            with patch.object(StepScanGui, "_confirm_abort_and_quit", return_value=False):
                self.assertFalse(window.close())
            self.assertEqual(calls, [])
            self.assertTrue(window.connected)
            with patch.object(StepScanGui, "_confirm_abort_and_quit", return_value=True) as confirm:
                self.assertTrue(window.close())
            confirm.assert_called_once_with()
            self.assertEqual(calls, ["cancel", "scan ended", "disconnect"])
            self._process_until(lambda: window._measurement_thread is None)
        critical.assert_not_called()

    def test_closing_during_a_measurement_asks_first(self):
        window, asked = self.window, []
        window.show()

        def answer(press):
            def act():
                dialog = self.app.activeModalWidget()
                asked.append((dialog.text(), [button.text() for button in dialog.buttons()]))
                press(dialog)
            QTimer.singleShot(0, act)

        def click(text):
            return lambda dialog: next(b for b in dialog.buttons() if b.text() == text).click()

        window.get_image()
        self.assertTrue(window.simulation_running())
        for press in (
            click("Keep measuring"), lambda dialog: dialog.reject(),
            lambda dialog: QTest.keyClick(dialog, Qt.Key_Escape),
            lambda dialog: dialog.defaultButton().click(),
        ):
            answer(press)
            self.assertFalse(window.close())
            self.assertTrue(window.isVisible())
            self.assertTrue(window.live_scan_window.isVisible())
            self.assertTrue(window.simulation_running())
        answer(click("Abort and quit"))
        self.assertTrue(window.close())
        self.assertFalse(window.isVisible())
        self.assertEqual(len(asked), 5)
        self.assertIn("Measure Single (simulated) is still running", asked[0][0])
        self.assertEqual(set(asked[0][1]), {"Abort and quit", "Keep measuring"})

    def test_closing_without_a_measurement_does_not_ask(self):
        with patch.object(StepScanGui, "_confirm_abort_and_quit") as confirm:
            self.assertTrue(self.window.close())
        confirm.assert_not_called()

    def test_closing_while_connecting_closes_the_new_connection(self):
        window, connecting, go_on = self.window, threading.Event(), threading.Event()

        def connect():
            connecting.set()
            go_on.wait(5.0)

        handler = Mock(connect_to_sensor=connect)
        with patch("step_scan_app.neaSNOM", return_value=handler):
            window.connect_requested()
            self._process_until(connecting.is_set)
            threading.Timer(0.1, go_on.set).start()
            window.close()
            handler.close.assert_called_once_with()
            self._process_until(lambda: window._connection_thread is None)
        self.assertFalse(window.connected)
        self.assertIsNone(window._tip_monitor)

    def test_offline_acquisition_does_not_approach(self):
        window = self.window
        window.get_image_button.click()
        self.assertIsNone(window.tip_state)
        self.assertEqual(window.tip_status.text(), "Tip: \u2014")
        window._finish_simulated_acquisition()

    def _connect_with_tip(self, approaching=False, contact=False):
        logic = SimpleNamespace(
            IsApproachingSample=approaching, IsInContactWithSample=contact,
            DefaultScanParameters=SimpleNamespace(
                Spawn=lambda: SimpleNamespace(LaserSourceTargetWavelength=1.5)
            ),
        )
        self.window.handler = SimpleNamespace(connected=True, scan=None)
        self.window.context = SimpleNamespace(
            Logic=logic, Microscope=SimpleNamespace(IsRegulatorOutputEnabled=approaching or contact)
        )
        self.window.approach_sample = Mock()
        self.window.connected = True
        self.addCleanup(setattr, self.window, "connected", False)

    def test_measurements_out_of_contact_show_error_and_do_not_start(self):
        window = self._connect_with_tip() or self.window
        self._draw_reference()
        panel = window.parameter_panel
        for name, start in (
            ("Overview Map", panel.scan_start_button.click),
            ("Reference", panel.reference_start_button.click),
            ("Measure Single", window.get_image),
        ):
            with self.subTest(measurement=name), \
                 patch("step_scan_app.QMessageBox.critical") as critical, \
                 patch("step_scan_app.SingleMeasurementWorker") as worker:
                start()
                critical.assert_called_once()
                self.assertTrue(critical.call_args.args[1].startswith(name))
                self.assertIn("out of contact", critical.call_args.args[2])
                self.assertIn("Approach the sample", critical.call_args.args[2])
                worker.assert_not_called()
                self.assertIsNone(window._measurement_thread)
                self.assertEqual(window.status_field_4.text(), "Tip out of contact")
                self.assertEqual(window.tip_state, "retracted")
        window.approach_sample.assert_not_called()

    def test_measurement_while_approaching_asks_to_wait(self):
        self._connect_with_tip(approaching=True)
        with patch("step_scan_app.QMessageBox.critical") as critical, \
             patch("step_scan_app.SingleMeasurementWorker") as worker:
            self.window.parameter_panel.scan_start_button.click()
        self.assertIn("still approaching", critical.call_args.args[2])
        worker.assert_not_called()
        self.window.approach_sample.assert_not_called()

if __name__ == "__main__":
    unittest.main()
