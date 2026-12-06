import os
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication, QGroupBox

from step_scan_app import ParameterPanel


class RapidDriftTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.panel = ParameterPanel()

    def tearDown(self):
        self.panel.close()

    def test_rapid_drift_parameters_group_contains_repeats_control(self):
        rapid_tab = self.panel.tabs.widget(1)
        groups = [
            group for group in rapid_tab.findChildren(QGroupBox)
            if group.title() == "Drift correction parameters"
        ]
        self.assertEqual(len(groups), 1)
        self.assertTrue(groups[0].isAncestorOf(self.panel.number_of_repeats))
        self.assertEqual(self.panel.number_of_repeats.value(), 1)

    def test_area_select_remains_visible_after_switching_tabs(self):
        self.panel.show()
        self.app.processEvents()
        group = self.panel.drift_reference_area.parentWidget()
        self.assertIsInstance(group, QGroupBox)
        self.assertEqual(group.title(), "Drift reference")
        self.assertFalse(group.isCheckable())
        self.assertTrue(self.panel.drift_reference_image.isVisible())
        self.panel.drift_reference_image.setCurrentText("Z")
        self.panel.drift_reference_scan_area_x.setValue(3)
        self.panel.tabs.setCurrentIndex(1)
        self.panel.tabs.setCurrentIndex(0)
        self.app.processEvents()
        self.assertTrue(self.panel.drift_reference_image.isVisible())
        self.assertTrue(self.panel.drift_reference_image.isEnabled())
        self.assertEqual(self.panel.drift_reference_image.currentText(), "Z")
        self.assertEqual(self.panel.drift_reference_scan_area_x.value(), 3)

    def test_rapid_drift_controls_are_independent_and_retain_selection(self):
        checkbox = self.panel.rapid_drift_enabled
        rapid_image = self.panel.drift_reference_image
        overview_tab = self.panel.tabs.widget(0)
        rapid_tab = self.panel.tabs.widget(1)
        self.assertNotIn(
            "Drift correction",
            [group.title() for group in overview_tab.findChildren(QGroupBox)],
        )
        self.assertTrue(rapid_tab.isAncestorOf(checkbox))
        rapid_group = checkbox.parentWidget()
        self.assertEqual(rapid_group.title(), "Rapid scan parameters")
        self.assertEqual(rapid_group.layout().labelForField(checkbox).text(), "Drift correction")
        self.assertNotIn(
            "Drift correction",
            [group.title() for group in rapid_tab.findChildren(QGroupBox)],
        )
        self.assertTrue(overview_tab.isAncestorOf(rapid_image))
        self.assertEqual(rapid_image.parentWidget().title(), "Drift reference")
        self.assertFalse(rapid_tab.isAncestorOf(rapid_image))
        self.assertEqual(
            [rapid_image.itemText(i) for i in range(rapid_image.count())],
            ["M1A", "M1P", "Z"],
        )
        self.assertFalse(checkbox.isChecked())
        self.assertTrue(rapid_image.isEnabled())

        checkbox.setChecked(True)
        self.assertTrue(rapid_image.isEnabled())
        rapid_image.setCurrentText("Z")

        checkbox.setChecked(False)
        self.assertTrue(rapid_image.isEnabled())
        self.assertEqual(rapid_image.currentText(), "Z")

    def test_area_scan_fields_are_enabled_and_independent(self):
        names = [
            "scanner_position_x", "scanner_position_y",
            "scan_area_x", "scan_area_y",
            "pixel_area_x", "pixel_area_y", "rotation",
        ]
        fields = [
            getattr(self.panel, "drift_reference_" + name.removeprefix("scanner_"))
            for name in names
        ]
        integration = self.panel.drift_reference_integration_time
        overview_tab = self.panel.tabs.widget(0)
        for name, field in zip(names, fields):
            self.assertTrue(overview_tab.isAncestorOf(field))
            self.assertTrue(field.isEnabled())
            self.assertEqual(field.value(), getattr(self.panel, name).value())
        self.assertTrue(integration.isEnabled())
        self.assertTrue(overview_tab.isAncestorOf(integration))
        self.assertEqual(integration.currentText(), self.panel.integration_time_combo.currentText())

        self.panel.rapid_drift_enabled.setChecked(True)
        self.assertTrue(all(field.isEnabled() for field in fields))
        self.assertTrue(integration.isEnabled())
        self.panel.drift_reference_position_x.setValue(20)
        self.panel.drift_reference_scan_area_x.setValue(3)
        self.panel.drift_reference_pixel_area_x.setValue(25)
        integration.setCurrentIndex(30)
        self.panel.drift_reference_rotation.setValue(45)
        self.assertNotEqual(self.panel.scanner_position_x.value(), 20)
        self.assertNotEqual(self.panel.scan_area_x.value(), 3)
        self.assertNotEqual(self.panel.pixel_area_x.value(), 25)
        self.assertNotEqual(self.panel.integration_time_combo.currentIndex(), 30)
        self.assertNotEqual(self.panel.rotation.value(), 45)

        self.panel.rapid_drift_enabled.setChecked(False)
        self.assertTrue(all(field.isEnabled() for field in fields))
        self.assertTrue(integration.isEnabled())
        self.assertEqual(self.panel.drift_reference_position_x.value(), 20)
        self.assertEqual(self.panel.drift_reference_scan_area_x.value(), 3)
        self.assertEqual(self.panel.drift_reference_pixel_area_x.value(), 25)
        self.assertEqual(integration.currentIndex(), 30)
        self.assertEqual(self.panel.drift_reference_rotation.value(), 45)


if __name__ == "__main__":
    unittest.main()
