import os
import unittest
from dataclasses import fields, replace
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QLocale, QPointF, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QDialog, QDoubleSpinBox, QScrollArea

from step_scan_app import (
    BasicScanParameters, ImagePreview, LEFT_PANEL_WIDTH, ParameterPanel, StepScanGui,
    StepScanParameters, WhiteLightScanParameters,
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
                {"type": "rectangle", "spacing_x": 0.02, "spacing_y": 0.03},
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
            ("ifg_end_pos", -42.0), ("num_scans", 12),
            ("restart_ifg_start_pos", 78.0), ("restart_ifg_end_pos", -30.0),
        ]
        for name, value in step_updates:
            with self.subTest(step=name):
                getattr(panel, name).setValue(value)
                self.assertEqual(getattr(step, name), value)
        self.assertEqual(step.scanner_position_x, initial_step.scanner_position_x)
        self.assertEqual(overview, overview_snapshot)
        self.assertIs(window.step_scan_parameters, step)
        self.assertIs(window.overview_map_parameters, overview)
        self.assertIs(window.reference_area_parameters, reference)

        snapshot = panel.current_parameters()
        self.assertEqual(snapshot.scanner_position_x, overview.scanner_position_x)
        self.assertEqual(snapshot.ifg_start_pos, step.ifg_start_pos)
        panel.scanner_position_x.setValue(25)
        self.assertEqual(snapshot.scanner_position_x, 21.3)


if __name__ == "__main__":
    unittest.main()
