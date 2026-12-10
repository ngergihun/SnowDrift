import os
import unittest
from dataclasses import replace
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QPoint, QPointF, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QScrollArea

from step_scan_app import StepScanGui, StepScanParameters


class OverlayToolbarTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.window = StepScanGui()
        self.window.show()
        self.app.processEvents()

    def tearDown(self):
        self.window.close()

    def test_cast_points_are_listed_with_rapid_scan_parameters(self):
        self.window.show()
        self.app.processEvents()
        preview = self.window.image_preview
        panel = self.window.parameter_panel
        preview.overlays.append({"type": "point", "points": [QPointF(50.5, 49.25)]})
        preview.overlays.append({"type": "line", "points": [QPointF(49, 49), QPointF(51, 49)], "spacing": 1.0})
        preview.update()
        self.app.processEvents()
        self.app.processEvents()
        self.assertEqual(panel.rapid_points_list.count(), 4)
        self.assertIn("50.5000", panel.rapid_point_widget(0).coordinates_text())
        panel.rapid_averaging.setValue(7)
        parameters = panel.rapid_point_parameters()
        self.assertEqual(len(parameters), 4)
        self.assertEqual((parameters[0].position_x, parameters[0].position_y), (50.5, 49.25))
        self.assertTrue(all(p.averaging == 7 for p in parameters))
        preview.clear_overlays()
        self.app.processEvents()
        self.app.processEvents()
        self.assertEqual(panel.rapid_points_list.count(), 0)

    def _cast_point_and_line(self):
        preview = self.window.image_preview
        preview.overlays.append({"type": "point", "points": [QPointF(50.5, 49.25)]})
        preview.overlays.append({"type": "line", "points": [QPointF(49, 49), QPointF(51, 49)], "spacing": 1.0})
        preview._notify_points()
        return preview, self.window.parameter_panel

    def _select_rows(self, panel, rows):
        panel.rapid_points_list.clearSelection()
        for row in rows:
            panel.rapid_points_list.item(row).setSelected(True)

    def test_deleting_listed_points_removes_them_from_overlays(self):
        preview, panel = self._cast_point_and_line()
        self.assertEqual(panel.rapid_points_list.count(), 4)
        self.assertFalse(panel.rapid_points_delete_button.isEnabled())

        # The single point overlay disappears entirely.
        self._select_rows(panel, [0])
        self.assertTrue(panel.rapid_points_delete_button.isEnabled())
        self.assertEqual(preview.highlighted_points, [0])
        panel.rapid_points_delete_button.click()
        self.assertEqual([o["type"] for o in preview.overlays], ["line"])
        self.assertEqual(preview.overlay_points(), [(49.0, 49.0), (50.0, 49.0), (51.0, 49.0)])
        self.assertEqual(panel.rapid_points_list.count(), 3)
        self.assertEqual(panel.rapid_points_count.text(), "3 points")
        self.assertEqual(preview.highlighted_points, [])
        self.assertFalse(panel.rapid_points_delete_button.isEnabled())

        # Grid points are excluded; the list and parameters follow.
        self._select_rows(panel, [0, 2])
        panel.rapid_points_delete_button.click()
        self.assertEqual(preview.overlay_points(), [(50.0, 49.0)])
        self.assertEqual(
            [(p.position_x, p.position_y) for p in panel.rapid_point_parameters()],
            [(50.0, 49.0)],
        )
        self.assertEqual(panel.rapid_point_widget(0).index_label.text(), "1")
        self.assertIn("x = 50.0000", panel.rapid_point_widget(0).coordinates_text())

        # Moving keeps the exclusions, deleting the last point removes the line.
        preview._move_overlay(preview.overlays[0], QPointF(0.5, 0.0))
        preview._notify_points()
        self.assertEqual(preview.overlay_points(), [(50.5, 49.0)])
        self._select_rows(panel, [0])
        panel.delete_selected_rapid_points()
        self.assertEqual(preview.overlays, [])
        self.assertEqual(panel.rapid_points_list.count(), 0)

    def _rename(self, panel, row, name):
        editor = panel.rapid_point_widget(row).name_edit
        editor.clear()
        QTest.keyClicks(editor, name)

    def test_cast_points_get_incremental_default_names(self):
        preview, panel = self._cast_point_and_line()
        self.assertEqual(
            [r[2] for r in preview.overlay_point_records()], ["P1", "P2", "P3", "P4"]
        )
        self.assertEqual(panel.rapid_point_widget(3).name(), "P4")
        self.assertEqual([p.name for p in panel.rapid_point_parameters()], ["P1", "P2", "P3", "P4"])

        # Deleted numbers are not reused; new points continue the count.
        preview.delete_points([1])
        preview.overlays.append({"type": "point", "points": [QPointF(50, 50)]})
        preview._notify_points()
        self.assertEqual(
            [r[2] for r in preview.overlay_point_records()], ["P1", "P3", "P4", "P5"]
        )

        # A longer line keeps its names (and its deleted point) and only
        # names the new points.
        line = preview.overlays[1]
        line["points"][1] = QPointF(53, 49)
        preview._notify_points()
        self.assertEqual(
            [r[2] for r in preview.overlay_point_records()],
            ["P1", "P3", "P4", "P6", "P7", "P5"],
        )

        # No numbers are used while an overlay is being dragged.
        preview.drag_mode = "line_end"
        line["points"][1] = QPointF(55, 49)
        preview._notify_points()
        self.assertEqual([r[2] for r in preview.overlay_point_records()][-3:], ["", "", "P5"])
        preview.drag_mode = None
        preview._notify_points()
        self.assertEqual(
            [r[2] for r in preview.overlay_point_records()],
            ["P1", "P3", "P4", "P6", "P7", "P8", "P9", "P5"],
        )

        # The count starts over once every point is gone.
        preview.clear_overlays()
        preview._notify_points()
        preview.overlays.append({"type": "point", "points": [QPointF(50, 50)]})
        preview._notify_points()
        self.assertEqual([r[2] for r in preview.overlay_point_records()], ["P1"])

    def test_point_names_follow_their_points(self):
        preview, panel = self._cast_point_and_line()
        self._rename(panel, 0, "Gold edge")
        self._rename(panel, 2, "Substrate")
        self.assertEqual(
            [r[2] for r in preview.overlay_point_records()],
            ["Gold edge", "P2", "Substrate", "P4"],
        )
        self.assertEqual(
            [p.name for p in panel.rapid_point_parameters()],
            ["Gold edge", "P2", "Substrate", "P4"],
        )
        # Typing does not rebuild the row, so the editor keeps its cursor.
        editor = panel.rapid_point_widget(0).name_edit
        self.assertEqual(editor.cursorPosition(), len("Gold edge"))

        # Moving the line keeps its names; deleting a row shifts the rest up.
        preview._move_overlay(preview.overlays[1], QPointF(0.0, 0.5))
        preview._notify_points()
        self.assertEqual(panel.rapid_point_widget(2).name(), "Substrate")
        self.assertIn("y = 49.5000", panel.rapid_point_widget(2).coordinates_text())
        panel.rapid_point_widget(1).delete_button.click()
        self.assertEqual(panel.rapid_points_list.count(), 3)
        self.assertEqual(panel.rapid_point_widget(1).name(), "Substrate")
        self.assertEqual(panel.rapid_point_widget(1).index_label.text(), "2")

        # A cleared name stays empty instead of getting a default again.
        self._rename(panel, 0, "")
        panel.rapid_point_widget(0).name_edit.textEdited.emit("")
        preview._notify_points()
        self.assertEqual(preview.overlay_point_records()[0][2], "")
        self.assertEqual(panel.rapid_point_widget(0).name(), "")

    def test_delete_key_removes_selected_points(self):
        preview, panel = self._cast_point_and_line()
        panel.tabs.setCurrentIndex(1)  # Rapid Scan
        self.window.activateWindow()
        self.app.processEvents()
        self._select_rows(panel, [1, 2])
        panel.rapid_points_list.setFocus()
        QTest.keyClick(panel.rapid_points_list, Qt.Key_Delete)
        self.assertEqual(preview.overlay_points(), [(50.5, 49.25), (51.0, 49.0)])
        self._select_rows(panel, [0])
        QTest.keyClick(panel.rapid_points_list, Qt.Key_Backspace)
        self.assertEqual(preview.overlay_points(), [(51.0, 49.0)])

    def test_reshaping_grid_restores_deleted_points(self):
        preview = self.window.image_preview
        preview.overlays.append({
            "type": "rectangle",
            "points": [QPointF(49, 49), QPointF(50, 50)],
            "spacing_x": 1.0,
            "spacing_y": 1.0,
        })
        preview._notify_points()
        preview.delete_points([0, 3])
        self.assertEqual(len(preview.overlay_points()), 2)
        preview._paint_overlay_grid(preview.overlays[0])
        self.assertNotIn("excluded", preview.overlays[0])
        self.assertGreater(len(preview.overlay_points()), 4)

    def test_parameter_and_image_panels_are_adjacent(self):
        left_panel = self.window.findChild(QScrollArea).parentWidget()
        image_panel = self.window.image_preview.parentWidget()
        for theme in ("Dark", "Light"):
            if self.window.theme_name != theme:
                self.window.theme_action.trigger()
            self.app.processEvents()
            with self.subTest(theme=theme):
                self.assertEqual(
                    image_panel.mapTo(self.window, QPoint(0, 0)).x(),
                    left_panel.geometry().right() + 1 + 8,
                )

    def test_toolbar_position_and_editing_follow_active_tab(self):
        tabs = self.window.parameter_panel.tabs
        toolbar = self.window.overlay_toolbar
        self.assertTrue(toolbar.isVisible())
        self.assertFalse(self.window.overlay_menu_button.isEnabled())
        self.assertFalse(self.window.image_preview.overlay_editing_enabled)
        preview_panel = self.window.image_preview.parentWidget()
        self.assertGreater(
            toolbar.mapTo(self.window, QPoint(0, 0)).x(),
            preview_panel.mapTo(self.window, QPoint(preview_panel.width(), 0)).x() - 1,
        )
        spectrum_toolbar = self.window.spectrum_toolbar
        self.assertEqual(
            spectrum_toolbar.mapTo(self.window, QPoint(0, 0)).x(),
            toolbar.mapTo(self.window, QPoint(0, 0)).x(),
        )
        self.assertGreater(
            spectrum_toolbar.mapTo(self.window, QPoint(0, 0)).y(),
            toolbar.mapTo(self.window, QPoint(0, 0)).y(),
        )
        self.window._show_overlay_popup()
        self.app.processEvents()
        buttons = list(self.window.overlay_tool_buttons.values())
        self.assertTrue(all(button.x() == buttons[0].x() for button in buttons))
        self.assertTrue(all(a.y() < b.y() for a, b in zip(buttons, buttons[1:])))

        tabs.setCurrentIndex(2)
        self.assertTrue(toolbar.isVisible())
        self.assertFalse(self.window.overlay_menu_button.isEnabled())
        self.assertFalse(self.window.image_preview.overlay_editing_enabled)

        tabs.setCurrentIndex(1)
        self.app.processEvents()
        self.assertTrue(toolbar.isVisible())
        self.assertTrue(self.window.overlay_menu_button.isEnabled())
        self.assertTrue(self.window.image_preview.overlay_editing_enabled)

        self.window.overlay_tool_buttons["line"].click()
        self.assertEqual(self.window.image_preview.active_tool, "line")
        tabs.setCurrentIndex(0)
        self.assertTrue(toolbar.isVisible())
        self.assertFalse(self.window.overlay_menu_button.isEnabled())
        self.assertFalse(self.window.image_preview.overlay_editing_enabled)
        tabs.setCurrentIndex(1)
        self.assertFalse(self.window.overlay_tool_buttons["point"].isChecked())
        self.assertIsNone(self.window.image_preview.active_tool)

        preview = self.window.image_preview
        self.window.overlay_tool_buttons["point"].click()
        QTest.mouseClick(preview, Qt.LeftButton, pos=preview._canvas_rect().center().toPoint())
        self.assertEqual(preview.overlays[-1]["type"], "point")

    def test_reference_tool_is_in_overview_area_select_and_exclusive(self):
        panel = self.window.parameter_panel
        reference = panel.drift_reference_area
        self.assertNotIn("scan_region", self.window.overlay_tool_buttons)
        area_group = reference.parentWidget()
        self.assertEqual(area_group.title(), "Drift reference")
        self.assertEqual(area_group.layout().labelForField(reference).text(), "Reference area")
        self.assertTrue(reference.isEnabled())
        self.assertFalse(reference.icon().isNull())

        reference.click()
        self.assertTrue(reference.isChecked())
        self.assertEqual(self.window.image_preview.active_tool, "scan_region")
        self.assertTrue(self.window.image_preview.overlay_editing_enabled)
        self.assertFalse(self.window.overlay_menu_button.isEnabled())
        self.assertFalse(self.window.overlay_tool_buttons["point"].isChecked())
        panel.tabs.setCurrentIndex(1)
        self.assertFalse(reference.isChecked())
        self.assertIsNone(self.window.image_preview.active_tool)
        self.window.overlay_tool_buttons["line"].click()
        self.assertEqual(self.window.image_preview.active_tool, "line")
        panel.tabs.setCurrentIndex(0)
        reference.click()
        panel.rapid_drift_enabled.setChecked(True)
        panel.rapid_drift_enabled.setChecked(False)
        self.assertTrue(reference.isEnabled())
        self.assertTrue(reference.isChecked())
        self.assertEqual(self.window.image_preview.active_tool, "scan_region")
        self.assertTrue(self.window.image_preview.overlay_editing_enabled)

        panel.tabs.setCurrentIndex(1)
        panel.tabs.setCurrentIndex(0)
        self.assertFalse(reference.isChecked())
        self.assertIsNone(self.window.image_preview.active_tool)
        self.assertFalse(self.window.image_preview.overlay_editing_enabled)

    def test_scan_region_emits_physical_bounds_without_points(self):
        panel = self.window.parameter_panel
        panel.scanner_position_x.setValue(50)
        panel.scanner_position_y.setValue(40)
        panel.scan_area_x.setValue(10)
        panel.scan_area_y.setValue(8)
        self.app.processEvents()
        reference_before = replace(panel._reference_settings)
        panel.drift_reference_area.click()
        preview = self.window.image_preview
        original = panel.current_parameters()
        results = []
        preview.scan_region_selected.connect(results.append)

        def assert_reference_matches(selected):
            for name, control in (
                ("scanner_position_x", panel.drift_reference_position_x),
                ("scanner_position_y", panel.drift_reference_position_y),
                ("scan_area_x", panel.drift_reference_scan_area_x),
                ("scan_area_y", panel.drift_reference_scan_area_y),
            ):
                value = getattr(reference, name)
                self.assertEqual(value, control.value())
                self.assertAlmostEqual(value, getattr(selected, name), delta=0.00005)
            self.assertEqual(reference.pixel_area_x, reference_before.pixel_area_x)
            self.assertEqual(reference.pixel_area_y, reference_before.pixel_area_y)
            self.assertEqual(reference.integration_time, reference_before.integration_time)
            self.assertEqual(reference.rotation, reference_before.rotation)

        canvas = preview._canvas_rect()
        start = (canvas.center() + (canvas.bottomRight() - canvas.center()) * 0.6).toPoint()
        end = (canvas.center() + (canvas.topLeft() - canvas.center()) * 0.4).toPoint()
        start_phys = preview._screen_to_phys(start)
        end_phys = preview._screen_to_phys(end)

        QTest.mousePress(preview, Qt.LeftButton, pos=start)
        QTest.mouseMove(preview, end)
        QTest.mouseRelease(preview, Qt.LeftButton, pos=end)

        reference = panel.reference_area_parameters
        self.assertEqual(len(results), 1)
        selected = results[0]
        self.assertIsInstance(selected, StepScanParameters)
        self.assertAlmostEqual(selected.scanner_position_x, (start_phys.x() + end_phys.x()) / 2)
        self.assertAlmostEqual(selected.scanner_position_y, (start_phys.y() + end_phys.y()) / 2)
        self.assertAlmostEqual(selected.scan_area_x, abs(start_phys.x() - end_phys.x()))
        self.assertAlmostEqual(selected.scan_area_y, abs(start_phys.y() - end_phys.y()))
        self.assertEqual(
            selected,
            replace(
                original,
                scanner_position_x=selected.scanner_position_x,
                scanner_position_y=selected.scanner_position_y,
                scan_area_x=selected.scan_area_x,
                scan_area_y=selected.scan_area_y,
            ),
        )
        self.assertEqual(panel.current_parameters(), original)
        self.assertIs(panel.reference_area_parameters, reference)
        assert_reference_matches(selected)
        self.assertTrue(panel.drift_reference_area.isEnabled())
        self.assertFalse(panel.drift_reference_area.isChecked())
        self.assertFalse(preview.overlay_editing_enabled)
        self.assertIsNone(preview.active_tool)
        self.assertFalse(self.window.overlay_tool_buttons["point"].isChecked())
        overlay = preview.overlays[-1]
        self.assertEqual(overlay["type"], "scan_region")
        self.assertEqual(preview._generated_points(overlay), [])
        self.assertNotIn("spacing_x", overlay)

        corner = preview._phys_to_screen(preview._rect_corners(overlay)[0]).toPoint()
        new_corner = corner + (end - start) / 5
        QTest.mousePress(preview, Qt.LeftButton, pos=corner)
        QTest.mouseMove(preview, new_corner)
        QTest.mouseRelease(preview, Qt.LeftButton, pos=new_corner)
        self.assertEqual(len(results), 2)
        self.assertFalse(panel.drift_reference_area.isChecked())
        left, right, bottom, top = preview._normalized_rect(overlay)
        self.assertAlmostEqual(results[-1].scanner_position_x, (left + right) / 2, delta=0.00005)
        self.assertAlmostEqual(results[-1].scan_area_y, top - bottom, delta=0.0001)
        assert_reference_matches(results[-1])
        self.assertEqual(preview._generated_points(overlay), [])

        center = preview._phys_to_screen((overlay["points"][0] + overlay["points"][1]) / 2).toPoint()
        moved_center = center + type(center)(15, 10)
        QTest.mousePress(preview, Qt.LeftButton, pos=center)
        QTest.mouseMove(preview, moved_center)
        QTest.mouseRelease(preview, Qt.LeftButton, pos=moved_center)
        self.assertEqual(len(results), 3)
        left, right, bottom, top = preview._normalized_rect(overlay)
        self.assertAlmostEqual(results[-1].scanner_position_y, (bottom + top) / 2, delta=0.00005)
        assert_reference_matches(results[-1])
        self.assertFalse(panel.drift_reference_area.isChecked())

        with patch.object(preview, "_show_spacing_dialog") as spacing:
            QTest.mouseDClick(preview, Qt.LeftButton, pos=preview._phys_to_screen(overlay["points"][0]).toPoint())
        spacing.assert_not_called()
        preview._paint_overlay_grid(overlay)
        self.assertNotIn("spacing_x", overlay)

    def test_scan_region_rejects_zero_width(self):
        self.window.parameter_panel.drift_reference_area.click()
        preview = self.window.image_preview
        reference_before = self.window.reference_area_parameters
        results = []
        preview.scan_region_selected.connect(results.append)
        start = preview._canvas_rect().center().toPoint()
        end = start + type(start)(0, 30)
        QTest.mousePress(preview, Qt.LeftButton, pos=start)
        QTest.mouseMove(preview, end)
        QTest.mouseRelease(preview, Qt.LeftButton, pos=end)
        self.assertEqual(results, [])
        self.assertEqual(preview.overlays, [])
        self.assertEqual(self.window.reference_area_parameters, reference_before)
        self.assertTrue(self.window.parameter_panel.drift_reference_area.isChecked())
        self.assertTrue(preview.overlay_editing_enabled)

    def test_reference_rejects_unrepresentable_selection(self):
        panel = self.window.parameter_panel
        preview = self.window.image_preview
        original = panel.reference_area_parameters

        for selected, message in (
            (replace(panel.current_parameters(), scanner_position_x=-1), "outside"),
            (replace(panel.current_parameters(), scan_area_x=0.00001), "too small"),
        ):
            with self.subTest(message=message):
                preview.scan_region_selected.emit(selected)
                self.assertEqual(panel.reference_area_parameters, original)
                self.assertIn(message, self.window.statusBar().currentMessage())

    def test_reference_fields_update_one_rectangle_across_tab_changes_and_deletion(self):
        panel = self.window.parameter_panel
        preview = self.window.image_preview
        panel.scanner_position_x.setValue(50)
        panel.scanner_position_y.setValue(40)
        panel.scan_area_x.setValue(10)
        panel.scan_area_y.setValue(8)
        panel.drift_reference_position_x.setValue(49)
        self.assertEqual(preview.overlays, [])
        panel.drift_reference_area.click()
        canvas = preview._canvas_rect()

        def draw(x1, y1, x2, y2):
            start = (canvas.topLeft() + type(canvas.topLeft())(
                canvas.width() * x1, canvas.height() * y1
            )).toPoint()
            end = (canvas.topLeft() + type(canvas.topLeft())(
                canvas.width() * x2, canvas.height() * y2
            )).toPoint()
            QTest.mousePress(preview, Qt.LeftButton, pos=start)
            QTest.mouseMove(preview, end)
            QTest.mouseRelease(preview, Qt.LeftButton, pos=end)

        def assert_bounds():
            left, right, bottom, top = preview._normalized_rect(preview.reference_overlay)
            reference = panel.reference_area_parameters
            self.assertAlmostEqual((left + right) / 2, reference.scanner_position_x)
            self.assertAlmostEqual((bottom + top) / 2, reference.scanner_position_y)
            self.assertAlmostEqual(right - left, reference.scan_area_x)
            self.assertAlmostEqual(top - bottom, reference.scan_area_y)

        draw(0.4, 0.4, 0.6, 0.6)
        first = preview.reference_overlay
        self.assertIsNotNone(first)
        events = []
        preview.scan_region_selected.connect(events.append)
        for control, value in (
            (panel.drift_reference_position_x, 51),
            (panel.drift_reference_position_y, 41),
            (panel.drift_reference_scan_area_x, 3.2),
            (panel.drift_reference_scan_area_y, 2.4),
        ):
            control.setValue(value)
            assert_bounds()
        self.assertEqual(events, [])
        panel.drift_reference_scan_area_x.setValue(2.2)
        self.assertEqual(panel.reference_area_parameters.scan_area_x, 2.2)
        assert_bounds()

        panel.tabs.setCurrentIndex(1)
        panel.drift_reference_position_x.setValue(52)
        assert_bounds()
        panel.tabs.setCurrentIndex(0)
        panel.drift_reference_area.click()
        draw(0.1, 0.1, 0.25, 0.25)
        self.assertIsNot(preview.reference_overlay, first)
        self.assertEqual(sum(overlay["type"] == "scan_region" for overlay in preview.overlays), 1)
        assert_bounds()

        center = preview._phys_to_screen(
            (preview.reference_overlay["points"][0] + preview.reference_overlay["points"][1]) / 2
        ).toPoint()
        QTest.mouseClick(preview, Qt.LeftButton, pos=center)
        panel.drift_reference_mirror_position.setValue(345)
        preview.delete_selected_overlay()
        self.assertIsNone(preview.reference_overlay)
        self.assertIsNone(panel.reference_area_parameters)
        self.assertIsNone(self.window.reference_area_parameters)
        self.assertFalse(panel.drift_reference_position_x.isEnabled())
        self.assertEqual(panel.drift_reference_position_x.text(), "Not set")
        self.assertEqual(panel.drift_reference_mirror_position.value(), 345)
        with patch("step_scan_app.QMessageBox.warning") as warning, \
             patch("step_scan_app.CustomWhiteLightScan") as factory:
            panel.reference_start_button.click()
        self.assertIn("rectangle", warning.call_args.args[2].lower())
        factory.assert_not_called()
        panel.drift_reference_scan_area_x.setValue(1.5)
        self.assertEqual(preview.overlays, [])
        self.assertIsNone(panel.reference_area_parameters)
        panel.drift_reference_area.click()
        draw(0.3, 0.3, 0.5, 0.5)
        self.assertIsNotNone(panel.reference_area_parameters)
        self.assertEqual(panel.reference_area_parameters.mirror_position, 345)
        self.assertTrue(panel.drift_reference_position_x.isEnabled())
        assert_bounds()

    def test_inactive_reference_tool_only_edits_reference_in_overview(self):
        panel = self.window.parameter_panel
        preview = self.window.image_preview
        panel.tabs.setCurrentIndex(1)
        self.window.overlay_tool_buttons["point"].click()
        canvas = preview._canvas_rect()
        point_pos = (canvas.topLeft() + type(canvas.topLeft())(
            canvas.width() * 0.1, canvas.height() * 0.1
        )).toPoint()
        QTest.mouseClick(preview, Qt.LeftButton, pos=point_pos)
        point = preview.overlays[0]
        point_before = point["points"][0]

        panel.tabs.setCurrentIndex(0)
        panel.drift_reference_area.click()
        start = (canvas.topLeft() + type(canvas.topLeft())(
            canvas.width() * 0.4, canvas.height() * 0.4
        )).toPoint()
        end = (canvas.topLeft() + type(canvas.topLeft())(
            canvas.width() * 0.6, canvas.height() * 0.6
        )).toPoint()
        QTest.mousePress(preview, Qt.LeftButton, pos=start)
        QTest.mouseMove(preview, end)
        QTest.mouseRelease(preview, Qt.LeftButton, pos=end)
        self.assertFalse(panel.drift_reference_area.isChecked())
        reference_before = replace(panel.reference_area_parameters)

        QTest.mousePress(preview, Qt.LeftButton, pos=point_pos)
        QTest.mouseMove(preview, point_pos + type(point_pos)(20, 20))
        QTest.mouseRelease(preview, Qt.LeftButton, pos=point_pos + type(point_pos)(20, 20))
        self.assertEqual(point["points"][0], point_before)
        self.assertEqual(len(preview.overlays), 2)
        self.assertEqual(panel.reference_area_parameters, reference_before)

        panel.tabs.setCurrentIndex(2)
        center = preview._phys_to_screen(
            (preview.reference_overlay["points"][0] + preview.reference_overlay["points"][1]) / 2
        ).toPoint()
        QTest.mousePress(preview, Qt.LeftButton, pos=center)
        QTest.mouseMove(preview, center + type(center)(20, 20))
        QTest.mouseRelease(preview, Qt.LeftButton, pos=center + type(center)(20, 20))
        self.assertEqual(panel.reference_area_parameters, reference_before)

    def test_view_defaults_to_5um_and_zoom_is_independent_of_parameters(self):
        from PySide6.QtGui import QWheelEvent

        panel = self.window.parameter_panel
        preview = self.window.image_preview
        self.window.show()
        self.app.processEvents()
        x_min, x_max, y_min, y_max = preview._physical_bounds()
        self.assertAlmostEqual(x_max - x_min, 5.0)
        self.assertAlmostEqual(y_max - y_min, 5.0)
        panel.scan_area_x.setValue(20)
        self.assertAlmostEqual(preview._physical_bounds()[1] - preview._physical_bounds()[0], 5.0)
        center = preview._canvas_rect().center()
        wheel = QWheelEvent(
            center, preview.mapToGlobal(center), QPoint(), QPoint(0, 120),
            Qt.NoButton, Qt.NoModifier, Qt.NoScrollPhase, False,
        )
        self.app.sendEvent(preview, wheel)
        self.assertAlmostEqual(preview.view_size, 4.75)
        preview.zoom_view(1e6)
        self.assertAlmostEqual(preview.view_size, 100.0)
        self.assertEqual(preview._physical_bounds(), (0.0, 100.0, 0.0, 100.0))
        preview.reset_view()
        preview.view_center = QPointF(1.0, 99.0)
        preview.zoom_view(1.0)
        self.assertEqual(preview._physical_bounds(), (0.0, 5.0, 95.0, 100.0))
        preview.reset_view()
        start = preview._canvas_rect().center().toPoint()
        QTest.mousePress(preview, Qt.LeftButton, pos=start)
        QTest.mouseMove(preview, start + type(start)(50, 0))
        QTest.mouseRelease(preview, Qt.LeftButton, pos=start + type(start)(50, 0))
        self.assertLess(preview.view_center.x(), 50.0)
        QTest.mouseClick(preview, Qt.RightButton, pos=start)
        self.assertAlmostEqual(preview.view_size, 5.0)
        panel.tabs.setCurrentIndex(1)
        before = preview.view_center
        QTest.mousePress(preview, Qt.LeftButton, pos=start)
        QTest.mouseMove(preview, start + type(start)(50, 0))
        QTest.mouseRelease(preview, Qt.LeftButton, pos=start + type(start)(50, 0))
        self.assertNotEqual(preview.view_center, before)
        QTest.mouseClick(preview, Qt.RightButton, pos=start)
        self.assertEqual(preview.view_center, QPointF(50.0, 50.0))

    def test_tool_turns_off_after_overlay_is_drawn(self):
        preview = self.window.image_preview
        self.window.show()
        self.window.parameter_panel.tabs.setCurrentIndex(1)
        self.app.processEvents()
        canvas = preview._canvas_rect()
        center = canvas.center().toPoint()
        self.assertIsNone(preview.active_tool)
        self.window.overlay_tool_buttons["point"].click()
        QTest.mouseClick(preview, Qt.LeftButton, pos=center)
        self.assertIsNone(preview.active_tool)
        self.assertFalse(self.window.overlay_tool_buttons["point"].isChecked())
        QTest.mouseClick(preview, Qt.LeftButton, pos=center + type(center)(80, 0))
        self.assertEqual(len(preview.overlays), 1)
        self.window.overlay_tool_buttons["line"].click()
        end = center + type(center)(60, 60)
        QTest.mousePress(preview, Qt.LeftButton, pos=center + type(center)(0, 60))
        QTest.mouseMove(preview, end)
        QTest.mouseRelease(preview, Qt.LeftButton, pos=end)
        self.assertEqual(len(preview.overlays), 2)
        self.assertIsNone(preview.active_tool)
        self.assertFalse(self.window.overlay_tool_buttons["line"].isChecked())

    def test_double_click_keeps_tool_active_until_clicked_again(self):
        preview = self.window.image_preview
        self.window.show()
        self.window.parameter_panel.tabs.setCurrentIndex(1)
        self.app.processEvents()
        button = self.window.overlay_tool_buttons["point"]
        QTest.mouseClick(button, Qt.LeftButton)
        QTest.mouseDClick(button, Qt.LeftButton)
        QTest.mouseRelease(button, Qt.LeftButton)
        self.assertTrue(preview.sticky_tool)
        self.assertEqual(preview.active_tool, "point")
        center = preview._canvas_rect().center().toPoint()
        for dx in (0, 40, 80):
            QTest.mouseClick(preview, Qt.LeftButton, pos=center + type(center)(dx, 0))
        self.assertEqual(len(preview.overlays), 3)
        self.assertEqual(preview.active_tool, "point")
        self.assertTrue(button.isChecked())
        QTest.mouseClick(button, Qt.LeftButton)
        self.assertIsNone(preview.active_tool)
        self.assertFalse(button.isChecked())
        self.assertFalse(preview.sticky_tool)

    def test_clear_all_keeps_only_reference_area(self):
        preview = self.window.image_preview
        self.window.parameter_panel.tabs.setCurrentIndex(1)
        preview.overlays = [{"type": "point", "points": [QPointF(1, 1)]}]
        reference = {"type": "scan_region", "points": [QPointF(0, 0), QPointF(1, 1)]}
        preview.overlays.append(reference)
        preview.reference_overlay = reference
        self.window.clear_overlays_button.click()
        self.assertEqual(preview.overlays, [reference])
        preview.reference_overlay = None
        self.window.clear_overlays_button.click()
        self.assertEqual(preview.overlays, [])

    def test_rejected_new_rectangle_preserves_existing_reference(self):
        panel = self.window.parameter_panel
        preview = self.window.image_preview
        panel.scanner_position_x.setValue(0)
        panel.scanner_position_y.setValue(0)
        panel.scan_area_x.setValue(10)
        panel.scan_area_y.setValue(10)
        panel.drift_reference_area.click()
        preview.view_center = QPointF(0.0, 0.0)
        preview.view_size = 10.0
        canvas = preview._canvas_rect()

        def draw(x1, x2):
            start = (canvas.topLeft() + type(canvas.topLeft())(
                canvas.width() * x1, canvas.height() * 0.2
            )).toPoint()
            end = (canvas.topLeft() + type(canvas.topLeft())(
                canvas.width() * x2, canvas.height() * 0.4
            )).toPoint()
            QTest.mousePress(preview, Qt.LeftButton, pos=start)
            QTest.mouseMove(preview, end)
            QTest.mouseRelease(preview, Qt.LeftButton, pos=end)

        draw(0.65, 0.85)
        original_overlay = preview.reference_overlay
        original_parameters = replace(panel.reference_area_parameters)
        panel.drift_reference_area.click()
        draw(0.1, 0.3)
        self.assertIs(preview.reference_overlay, original_overlay)
        self.assertEqual(preview.overlays, [original_overlay])
        self.assertEqual(panel.reference_area_parameters, original_parameters)
        self.assertIn("outside", self.window.statusBar().currentMessage())
        self.assertTrue(panel.drift_reference_area.isChecked())

    def test_reference_selection_does_not_edit_rapid_scan_overlays(self):
        panel = self.window.parameter_panel
        preview = self.window.image_preview
        panel.tabs.setCurrentIndex(1)
        self.window.overlay_tool_buttons["point"].click()
        center = preview._canvas_rect().center().toPoint()
        QTest.mouseClick(preview, Qt.LeftButton, pos=center)
        self.assertEqual(preview.overlays[0]["type"], "point")
        point = preview.overlays[0]["points"][0]

        panel.tabs.setCurrentIndex(0)
        panel.drift_reference_area.click()
        end = center + type(center)(30, 30)
        QTest.mousePress(preview, Qt.LeftButton, pos=center)
        QTest.mouseMove(preview, end)
        QTest.mouseRelease(preview, Qt.LeftButton, pos=end)

        self.assertEqual(preview.overlays[0]["points"][0], point)
        self.assertEqual(preview.overlays[-1]["type"], "scan_region")


if __name__ == "__main__":
    unittest.main()
