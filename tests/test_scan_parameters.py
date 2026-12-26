import os
import unittest
from dataclasses import fields, replace
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QLocale, QPointF, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QDialog, QDoubleSpinBox, QFormLayout, QScrollArea

from step_scan_app import (
    BasicScanParameters, ImagePreview, LEFT_PANEL_WIDTH, ParameterPanel, StepScanGui,
    StepScanParameters, WhiteLightScanParameters, format_pixel_size, pixel_size_text,
    rapid_point_seconds, scan_speed_text,
)


class ScanParametersTests(unittest.TestCase):
    def test_numeric_controls_use_dot_with_comma_system_locale(self):
        app = QApplication.instance() or QApplication([])
        previous_locale = QLocale()
        self.addCleanup(QLocale.setDefault, previous_locale)
        QLocale.setDefault(QLocale(QLocale.German, QLocale.Germany))

        window = StepScanGui()
        self.addCleanup(window.close)
        panel = ParameterPanel()
        self.addCleanup(panel.close)
        for root in (window, panel):
            for control in root.findChildren(QDoubleSpinBox):
                with self.subTest(control=control.objectName()):
                    self.assertEqual(control.locale().decimalPoint(), ".")
                    if control.text() != "Not set":
                        self.assertIn(".", control.text())
                    else:
                        self.assertFalse(control.isEnabled())

        control = window.parameter_panel.scanner_position_x
        control.lineEdit().selectAll()
        QTest.keyClicks(control.lineEdit(), "42.75")
        QTest.keyClick(control.lineEdit(), Qt.Key_Return)
        self.assertEqual(window.overview_map_parameters.scanner_position_x, 42.75)
        self.assertEqual(control.text(), "42.75")

        preview = ImagePreview()
        self.addCleanup(preview.close)
        dialog_texts = []

        def capture_dialog():
            dialog = preview.findChild(QDialog)
            for field in dialog.findChildren(QDoubleSpinBox):
                field.setValue(12.5)
                dialog_texts.append(field.text())
            return QDialog.Accepted

        with patch.object(QDialog, "exec", side_effect=capture_dialog):
            preview._show_spacing_dialog(
                {
                    "type": "rectangle", "points": [QPointF(0.0, 0.0), QPointF(0.1, 0.1)],
                    "spacing_x": 0.02, "spacing_y": 0.03,
                },
                QPointF(0, 0),
            )
        self.assertEqual(dialog_texts, ["12.5 nm", "12.5 nm"])

    def test_overview_spin_box_values_are_visible_and_editable(self):
        app = QApplication.instance() or QApplication([])
        window = StepScanGui()
        self.addCleanup(window.close)
        window.show()
        app.processEvents()

        panel = window.parameter_panel
        for name in (
            "purge_delay", "scanner_position_x", "scanner_position_y",
            "scan_area_x", "scan_area_y", "pixel_area_x", "pixel_area_y",
            "rotation", "mirror_position",
        ):
            with self.subTest(control=name):
                control = getattr(panel, name)
                self.assertTrue(control.isVisible())
                editor = control.lineEdit()
                self.assertEqual(editor.text(), control.text())
                self.assertGreaterEqual(
                    editor.width(), editor.fontMetrics().horizontalAdvance(editor.text()) + 8
                )

        panel.scanner_position_x.setFocus()
        panel.scanner_position_x.lineEdit().selectAll()
        QTest.keyClicks(panel.scanner_position_x.lineEdit(), "42")
        QTest.keyClick(panel.scanner_position_x.lineEdit(), Qt.Key_Return)
        self.assertEqual(window.overview_map_parameters.scanner_position_x, 42.0)

    def test_parameter_panel_fits_fixed_width_across_tabs_and_themes(self):
        app = QApplication.instance() or QApplication([])
        window = StepScanGui()
        self.addCleanup(window.close)
        window.show()
        app.processEvents()
        scroll = window.findChild(QScrollArea)
        panel = window.parameter_panel
        left_panel = scroll.parentWidget()
        fixed_width = left_panel.width()
        self.assertGreaterEqual(fixed_width, LEFT_PANEL_WIDTH)
        self.assertEqual(left_panel.minimumWidth(), fixed_width)
        self.assertEqual(left_panel.maximumWidth(), fixed_width)

        for theme in ("Dark", "Light"):
            if window.theme_name != theme:
                window.theme_action.trigger()
            for width in (1180, 1500):
                for height in (500, 760, 1100):
                    window.resize(width, height)
                    for index in range(panel.tabs.count()):
                        panel.tabs.setCurrentIndex(index)
                        app.processEvents()
                        with self.subTest(theme=theme, width=width, height=height, tab=index):
                            self.assertEqual(left_panel.width(), fixed_width)
                            self.assertEqual(scroll.horizontalScrollBar().maximum(), 0)
                            self.assertFalse(scroll.horizontalScrollBar().isVisible())
                            self.assertLessEqual(
                                panel.minimumSizeHint().width(), scroll.viewport().width()
                            )

        for control in (
            panel.scanner_position_x,
            panel.drift_reference_position_x,
            panel.drift_reference_scan_area_x,
        ):
            control.setValue(control.maximum())
            editor = control.lineEdit()
            self.assertGreaterEqual(
                editor.width(), editor.fontMetrics().horizontalAdvance(editor.text()) + 8
            )

    def test_basic_fields_are_inherited_by_step_scan(self):
        basic_fields = {field.name for field in fields(BasicScanParameters)}
        self.assertEqual(
            basic_fields,
            {
                "scanner_position_x", "scanner_position_y",
                "scan_area_x", "scan_area_y",
                "pixel_area_x", "pixel_area_y",
                "integration_time", "rotation", "name",
            },
        )
        basic = BasicScanParameters(scanner_position_x=12, scan_area_y=4)
        step = StepScanParameters(scanner_position_x=12, scan_area_y=4, purge_delay=3)
        self.assertIsInstance(step, BasicScanParameters)
        for name in basic_fields:
            self.assertEqual(getattr(step, name), getattr(basic, name))
        changed = replace(step, scan_area_x=2)
        self.assertIsInstance(changed, StepScanParameters)
        self.assertEqual(changed.purge_delay, 3)
        self.assertEqual(changed.scan_area_x, 2)

    def test_edit_controls_update_persistent_independent_instances(self):
        app = QApplication.instance() or QApplication([])
        window = StepScanGui()
        self.addCleanup(window.close)
        panel = window.parameter_panel
        overview = window.overview_map_parameters
        step = window.step_scan_parameters
        self.assertIsNone(window.reference_area_parameters)
        self.assertFalse(panel.drift_reference_position_x.isEnabled())
        self.assertEqual(panel.drift_reference_position_x.text(), "Not set")
        window.show()
        app.processEvents()
        panel.drift_reference_area.click()
        center = window.image_preview._canvas_rect().center().toPoint()
        offset = type(center)(30, 30)
        QTest.mousePress(window.image_preview, Qt.LeftButton, pos=center - offset)
        QTest.mouseMove(window.image_preview, center + offset)
        QTest.mouseRelease(window.image_preview, Qt.LeftButton, pos=center + offset)
        reference = window.reference_area_parameters
        self.assertIsNotNone(reference)
        self.assertIs(overview, panel.overview_map_parameters)
        self.assertIs(reference, panel.reference_area_parameters)
        self.assertIs(step, panel.step_scan_parameters)
        self.assertIs(type(overview), WhiteLightScanParameters)
        self.assertIs(type(reference), WhiteLightScanParameters)
        self.assertIs(type(step), StepScanParameters)
        for parameters in (overview, step):
            self.assertEqual((parameters.scanner_position_x, parameters.scanner_position_y), (50, 50))
        self.assertEqual((panel.scanner_position_x.value(), panel.scanner_position_y.value()), (50, 50))
        self.assertEqual(panel.mirror_position.value(), 800)
        self.assertEqual(overview.mirror_position, 800)
        initial_reference = replace(reference)
        initial_step = replace(step)

        updates = [
            ("scanner_position_x", 21.3), ("scanner_position_y", 32.4),
            ("scan_area_x", 5.2), ("scan_area_y", 6.3),
            ("pixel_area_x", 100), ("pixel_area_y", 200), ("rotation", 37.5),
            ("mirror_position", 640),
        ]
        for name, value in updates:
            with self.subTest(overview=name):
                getattr(panel, name).setValue(value)
                self.assertEqual(getattr(overview, name), value)
        panel.integration_time_combo.setCurrentIndex(30)
        self.assertEqual(overview.integration_time, float(panel.integration_time_combo.currentText()))
        self.assertEqual(reference, initial_reference)
        self.assertEqual(step, initial_step)
        self.assertEqual(window.image_preview.parameters.scanner_position_x, 21.3)

        overview_snapshot = replace(overview)
        reference_updates = [
            ("scanner_position_x", 15.2), ("scanner_position_y", 16.3),
            ("scan_area_x", 2.3), ("scan_area_y", 3.4),
            ("pixel_area_x", 33), ("pixel_area_y", 44), ("rotation", 18.5),
        ]
        for name, value in reference_updates:
            with self.subTest(reference=name):
                getattr(panel, "drift_reference_" + name.removeprefix("scanner_")).setValue(value)
                self.assertEqual(getattr(reference, name), value)
        panel.drift_reference_integration_time.setCurrentIndex(40)
        self.assertEqual(reference.integration_time, float(panel.drift_reference_integration_time.currentText()))
        panel.drift_reference_mirror_position.setValue(345)
        self.assertEqual(reference.mirror_position, 345)
        self.assertEqual(overview, overview_snapshot)
        self.assertEqual(step, initial_step)
        self.assertEqual(window.image_preview.parameters.scanner_position_x, 21.3)

        step_updates = [
            ("purge_delay", 3), ("ifg_start_pos", 123.0),
            ("ifg_end_pos", 42.0), ("num_scans", 12),
            ("restart_ifg_start_pos", 78.0), ("restart_ifg_end_pos", 30.0),
        ]
        for name, value in step_updates:
            with self.subTest(step=name):
                getattr(panel, name).setValue(value)
                self.assertEqual(getattr(step, name), value)
        panel.sequence_name.setText("  TiO2 step scan ")
        self.assertEqual(step.name, "TiO2 step scan")
        self.assertEqual(overview.name, overview_snapshot.name)
        self.assertEqual(step.scanner_position_x, initial_step.scanner_position_x)
        self.assertEqual(overview, overview_snapshot)
        self.assertIs(window.step_scan_parameters, step)
        self.assertIs(window.overview_map_parameters, overview)
        self.assertIs(window.reference_area_parameters, reference)

        snapshot = panel.current_parameters()
        self.assertEqual(snapshot.scanner_position_x, overview.scanner_position_x)
        self.assertEqual(snapshot.ifg_start_pos, step.ifg_start_pos)
        self.assertEqual(snapshot.name, "TiO2 step scan")
        panel.scanner_position_x.setValue(25)
        self.assertEqual(snapshot.scanner_position_x, 21.3)


class MirrorPositionLimitTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.panel = ParameterPanel()
        self.addCleanup(self.panel.close)

    def test_mirror_positions_are_limited_to_the_mirror_travel(self):
        panel = self.panel
        for name in (
            "mirror_position", "drift_reference_mirror_position",
            "ifg_start_pos", "ifg_end_pos", "restart_ifg_start_pos", "restart_ifg_end_pos",
            "rapid_interferometer_center",
        ):
            with self.subTest(control=name):
                control = getattr(panel, name)
                self.assertEqual((control.minimum(), control.maximum()), (0.0, 800.0))
                control.setValue(-5)
                self.assertEqual(control.value(), 0.0)
                control.setValue(900)
                self.assertEqual(control.value(), 800.0)
        self.assertEqual(
            (panel.rapid_interferometer_distance.minimum(), panel.rapid_interferometer_distance.maximum()),
            (0.0, 800.0),
        )

    def test_default_rapid_range_spans_the_mirror_travel(self):
        panel = self.panel
        self.assertEqual(panel.rapid_interferometer_center.value(), 400.0)
        self.assertEqual(panel.rapid_interferometer_distance.value(), 800.0)
        self.assertEqual(panel.rapid_interferometer_range_values(), (0.0, 800.0))
        self.assertEqual(panel.rapid_interferometer_range.text(), "0.00 \u2013 800.00 um")

    def test_edited_center_keeps_its_value_and_shrinks_the_distance(self):
        panel = self.panel
        panel.rapid_interferometer_center.setValue(600)
        # 600 -/+ 200: the distance shrinks from 800 to 400.
        self.assertEqual(panel.rapid_interferometer_center.value(), 600.0)
        self.assertEqual(panel.rapid_interferometer_distance.value(), 400.0)
        self.assertEqual(panel.rapid_interferometer_range_values(), (400.0, 800.0))
        self.assertEqual(panel.rapid_interferometer_range.text(), "400.00 \u2013 800.00 um")
        # A range that fits is left alone.
        panel.rapid_interferometer_center.setValue(500)
        self.assertEqual(panel.rapid_interferometer_distance.value(), 400.0)
        self.assertEqual(panel.rapid_interferometer_range_values(), (300.0, 700.0))
        panel.rapid_interferometer_center.setValue(50)
        self.assertEqual(panel.rapid_interferometer_distance.value(), 100.0)
        self.assertEqual(panel.rapid_interferometer_range_values(), (0.0, 100.0))

    def test_too_long_distance_becomes_the_longest_that_fits_and_center_stays(self):
        panel = self.panel
        panel.rapid_interferometer_center.setValue(700)
        self.assertEqual(panel.rapid_interferometer_distance.value(), 200.0)
        # 700 -/+ 150 would end above 800: the longest distance is 200.
        panel.rapid_interferometer_distance.setValue(300)
        self.assertEqual(panel.rapid_interferometer_center.value(), 700.0)
        self.assertEqual(panel.rapid_interferometer_distance.value(), 200.0)
        self.assertEqual(panel.rapid_interferometer_range_values(), (600.0, 800.0))
        self.assertEqual(panel.rapid_interferometer_range.text(), "600.00 \u2013 800.00 um")
        # A distance that fits is kept.
        panel.rapid_interferometer_distance.setValue(120)
        self.assertEqual(panel.rapid_interferometer_center.value(), 700.0)
        self.assertEqual(panel.rapid_interferometer_distance.value(), 120.0)
        self.assertEqual(panel.rapid_interferometer_range_values(), (640.0, 760.0))
        # Near the low end as well.
        panel.rapid_interferometer_center.setValue(100)
        panel.rapid_interferometer_distance.setValue(500)
        self.assertEqual(panel.rapid_interferometer_center.value(), 100.0)
        self.assertEqual(panel.rapid_interferometer_distance.value(), 200.0)
        self.assertEqual(panel.rapid_interferometer_range_values(), (0.0, 200.0))

    def test_typed_distance_does_not_move_the_center(self):
        panel = self.panel
        panel.rapid_interferometer_center.setValue(600)
        line = panel.rapid_interferometer_distance.lineEdit()
        line.selectAll()
        QTest.keyClicks(line, "750")
        QTest.keyClick(line, Qt.Key_Return)
        self.assertEqual(panel.rapid_interferometer_center.value(), 600.0)
        self.assertEqual(panel.rapid_interferometer_distance.value(), 400.0)

class PixelSizeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_pixel_size_text(self):
        self.assertEqual(pixel_size_text(1.0, 67), "14.9 nm")
        self.assertEqual(pixel_size_text(0.4, 200), "2.00 nm")
        self.assertEqual(pixel_size_text(50.0, 10), "5.000 \u00b5m")
        self.assertEqual(pixel_size_text(1.0, 0), "\u2014")
        self.assertEqual(pixel_size_text(-1.0, 20), "\u2014")
        self.assertEqual(format_pixel_size(1.0, 100, 2.0, 50), "x 10.0 nm \u00b7 y 40.0 nm")

    def test_overview_pixel_size_follows_area_and_pixels(self):
        panel = ParameterPanel()
        self.addCleanup(panel.close)
        panel.scan_area_x.setValue(5.0)
        panel.scan_area_y.setValue(2.0)
        panel.pixel_area_x.setValue(250)
        panel.pixel_area_y.setValue(100)
        self.assertEqual(panel.pixel_size_label.text(), "Pixel size x 20.0 nm \u00b7 y 20.0 nm")
        panel.pixel_area_y.setValue(400)
        self.assertEqual(panel.pixel_size_label.text(), "Pixel size x 20.0 nm \u00b7 y 5.00 nm")
        panel.scan_area_x.setValue(30.0)
        self.assertEqual(panel.pixel_size_label.text(), "Pixel size x 120.0 nm \u00b7 y 5.00 nm")

    def test_drift_reference_pixel_size_follows_its_fields_and_clears(self):
        panel = ParameterPanel()
        self.addCleanup(panel.close)
        for control in (panel.drift_reference_scan_area_x, panel.drift_reference_scan_area_y):
            control.setSpecialValueText("")
            control.setMinimum(0)
        panel.drift_reference_scan_area_x.setValue(0.4)
        panel.drift_reference_scan_area_y.setValue(0.6)
        panel.drift_reference_pixel_area_x.setValue(20)
        panel.drift_reference_pixel_area_y.setValue(30)
        self.assertEqual(
            panel.drift_reference_pixel_size_label.text(), "Pixel size x 20.0 nm \u00b7 y 20.0 nm"
        )
        # The overview pixel size is separate.
        self.assertNotEqual(panel.pixel_size_label.text(), panel.drift_reference_pixel_size_label.text())
        panel.clear_reference_area()
        self.assertEqual(
            panel.drift_reference_pixel_size_label.text(), "Pixel size x \u2014 \u00b7 y \u2014"
        )

    def test_scan_time_follows_pixels_and_integration_time(self):
        panel = ParameterPanel()
        self.addCleanup(panel.close)
        for pixels_x, pixels_y, combo, label in (
            (panel.pixel_area_x, panel.pixel_area_y, panel.integration_time_combo, panel.scan_time_label),
            (
                panel.drift_reference_pixel_area_x, panel.drift_reference_pixel_area_y,
                panel.drift_reference_integration_time, panel.drift_reference_scan_time_label,
            ),
        ):
            with self.subTest(label=label):
                pixels_x.setValue(100)
                pixels_y.setValue(50)
                combo.setCurrentText("9.8")
                # 2 (back and forth) x 100 x 50 px x 9.8 ms = 98 s.
                self.assertEqual(label.text(), "Scan time \u2248 0:01:38")
                pixels_y.setValue(1000)
                self.assertEqual(label.text(), "Scan time \u2248 0:32:40")
                combo.setCurrentText("20.1")
                self.assertEqual(label.text(), "Scan time \u2248 1:07:00")
                pixels_x.setValue(0)
                self.assertEqual(label.text(), "Scan time \u2248 0:00:00")
        # Overview and reference times are separate.
        panel.pixel_area_x.setValue(10)
        self.assertNotEqual(panel.scan_time_label.text(), panel.drift_reference_scan_time_label.text())

    def test_default_scan_settings(self):
        panel = ParameterPanel()
        self.addCleanup(panel.close)
        overview = panel.overview_map_parameters
        self.assertEqual((overview.scan_area_x, overview.scan_area_y), (5.0, 5.0))
        self.assertEqual((overview.pixel_area_x, overview.pixel_area_y), (100, 100))
        self.assertEqual((panel.scan_area_x.value(), panel.pixel_area_x.value()), (5.0, 100))
        self.assertEqual(panel.integration_time_combo.currentText(), "3.3")
        self.assertEqual(overview.integration_time, 3.3)
        self.assertEqual(panel.drift_reference_integration_time.currentText(), "3.3")
        self.assertEqual(panel._reference_settings.integration_time, 3.3)
        rapid = panel.rapid_scan_parameters()
        self.assertEqual((rapid["averaging"], rapid["integration_time"]), (16, 20.1))

    def test_rapid_integration_time_has_the_steps_of_the_image_scans(self):
        panel = ParameterPanel()
        self.addCleanup(panel.close)

        def steps(combo):
            return [combo.itemText(i) for i in range(combo.count())]

        # All but 0 ms.
        self.assertEqual(steps(panel.rapid_integration_time), steps(panel.integration_time_combo)[1:])
        before = panel.rapid_point_time_label.text()
        panel.rapid_integration_time.setCurrentText("9.8")
        self.assertEqual(panel.rapid_scan_parameters()["integration_time"], 9.8)
        self.assertNotEqual(panel.rapid_point_time_label.text(), before)

    def test_info_lines_sit_below_all_fields_of_their_group(self):
        panel = ParameterPanel()
        self.addCleanup(panel.close)
        for lines, last_field, start in (
            (
                (panel.pixel_size_label, panel.scan_speed_label, panel.scan_time_label),
                panel.mirror_position, panel.scan_start_button,
            ),
            (
                (
                    panel.drift_reference_pixel_size_label, panel.drift_reference_scan_speed_label,
                    panel.drift_reference_scan_time_label,
                ),
                panel.drift_reference_mirror_position, panel.reference_start_button,
            ),
        ):
            with self.subTest(group=lines[0].text()):
                block = lines[0].parentWidget()
                self.assertTrue(all(line.parentWidget() is block for line in lines))
                # Pixel size, scan speed, then the scan time.
                self.assertEqual([block.layout().indexOf(line) for line in lines], [0, 1, 2])
                form = block.parentWidget().layout()
                row, role = form.getWidgetPosition(block)
                # In the field column (aligned with the fields' left edge),
                # after the last field, before Start.
                self.assertEqual(role, QFormLayout.ItemRole.FieldRole)
                field = form.itemAt(row - 1, QFormLayout.ItemRole.FieldRole).widget()
                self.assertEqual(block.geometry().left(), field.geometry().left())
                self.assertTrue(
                    form.itemAt(row - 1, QFormLayout.ItemRole.FieldRole).widget().isAncestorOf(last_field)
                )
                # Start is the last row: no field below the information.
                self.assertEqual(form.getWidgetPosition(start)[0], row + 1)
                self.assertEqual(form.rowCount(), row + 2)

    def test_scan_speed_text(self):
        # 1 um over 67 px x 9.8 ms = 0.6566 s per line.
        self.assertEqual(scan_speed_text(1.0, 67, 9.8), "1.52 \u00b5m/s")
        self.assertEqual(scan_speed_text(0.4, 20, 20.1), "995 nm/s")
        self.assertEqual(scan_speed_text(0.1, 100, 20.0), "50 nm/s")
        self.assertEqual(scan_speed_text(30.0, 100, 2.0), "150 \u00b5m/s")
        for args in ((0.0, 67, 9.8), (1.0, 0, 9.8), (1.0, 67, 0.0), (-1.0, 67, 9.8)):
            with self.subTest(args=args):
                self.assertEqual(scan_speed_text(*args), "\u2014")

    def test_scan_speed_follows_x_size_x_pixels_and_integration_time(self):
        panel = ParameterPanel()
        self.addCleanup(panel.close)
        panel.scan_area_x.setValue(2.0)
        panel.pixel_area_x.setValue(100)
        panel.integration_time_combo.setCurrentText("10.2")
        # 2 um / (100 x 10.2 ms) = 1.96 um/s.
        self.assertEqual(panel.scan_speed_label.text(), "Scan speed 1.96 \u00b5m/s")
        panel.scan_area_x.setValue(4.0)
        self.assertEqual(panel.scan_speed_label.text(), "Scan speed 3.92 \u00b5m/s")
        panel.pixel_area_x.setValue(200)
        self.assertEqual(panel.scan_speed_label.text(), "Scan speed 1.96 \u00b5m/s")
        panel.integration_time_combo.setCurrentText("20.5")
        self.assertEqual(panel.scan_speed_label.text(), "Scan speed 976 nm/s")
        # y does not change it.
        panel.scan_area_y.setValue(9.0)
        panel.pixel_area_y.setValue(7)
        self.assertEqual(panel.scan_speed_label.text(), "Scan speed 976 nm/s")

    def test_drift_reference_scan_speed_follows_its_fields_and_clears(self):
        panel = ParameterPanel()
        self.addCleanup(panel.close)
        control = panel.drift_reference_scan_area_x
        control.setSpecialValueText("")
        control.setMinimum(0)
        control.setValue(0.4)
        panel.drift_reference_pixel_area_x.setValue(20)
        panel.drift_reference_integration_time.setCurrentText("4.9")
        # 0.4 um / (20 x 4.9 ms) = 4.08 um/s.
        self.assertEqual(panel.drift_reference_scan_speed_label.text(), "Scan speed 4.08 \u00b5m/s")
        panel.clear_reference_area()
        self.assertEqual(panel.drift_reference_scan_speed_label.text(), "Scan speed \u2014")

    def test_rapid_point_seconds(self):
        # 1024 x 45 x 20.1 ms = 926.208 s.
        self.assertAlmostEqual(rapid_point_seconds(1024, 45, 20.1), 926.208)
        self.assertEqual(rapid_point_seconds(1000, 1, 9.8), 9.8)
        self.assertEqual(rapid_point_seconds(0, 45, 20.1), 0.0)

    def test_rapid_measurement_time_follows_parameters_and_points(self):
        panel = ParameterPanel()
        self.addCleanup(panel.close)
        panel.rapid_pixels_spectral_bandwidth.setValue(1024)
        panel.rapid_averaging.setValue(45)
        panel.rapid_integration_time.setCurrentText("20.1")
        self.assertEqual(panel.rapid_point_time_label.text(), "Time per point \u2248 0:15:27")
        self.assertEqual(panel.rapid_total_time_label.text(), "Measurement time \u2014 no points")
        panel.set_rapid_points([(1.0, 2.0), (3.0, 4.0), (5.0, 6.0)])
        # 3 x 926.208 s = 2778.6 s.
        self.assertEqual(
            panel.rapid_total_time_label.text(), "Measurement time (3 points) \u2248 0:46:19"
        )
        panel.rapid_averaging.setValue(10)
        # 1024 x 10 x 20.1 ms = 205.824 s per point.
        self.assertEqual(panel.rapid_point_time_label.text(), "Time per point \u2248 0:03:26")
        self.assertEqual(
            panel.rapid_total_time_label.text(), "Measurement time (3 points) \u2248 0:10:18"
        )
        panel.set_rapid_points([(1.0, 2.0)])
        self.assertEqual(
            panel.rapid_total_time_label.text(), "Measurement time (1 point) \u2248 0:03:26"
        )
        # Below all fields of the group, aligned with them.
        block = panel.rapid_point_time_label.parentWidget()
        self.assertIs(panel.rapid_total_time_label.parentWidget(), block)
        form = block.parentWidget().layout()
        row, role = form.getWidgetPosition(block)
        self.assertEqual(role, QFormLayout.ItemRole.FieldRole)
        self.assertEqual(row, form.rowCount() - 1)
        self.assertEqual(form.getWidgetPosition(panel.rapid_drift_enabled)[0], row - 1)

    def test_pixel_area_allows_up_to_10000_pixels(self):
        panel = ParameterPanel()
        self.addCleanup(panel.close)
        for control in (
            panel.pixel_area_x, panel.pixel_area_y,
            panel.drift_reference_pixel_area_x, panel.drift_reference_pixel_area_y,
        ):
            with self.subTest(control=control):
                self.assertEqual(control.maximum(), 10000)
                control.setValue(5000)
                self.assertEqual(control.value(), 5000)
                control.setValue(20000)
                self.assertEqual(control.value(), 10000)

if __name__ == "__main__":
    unittest.main()
