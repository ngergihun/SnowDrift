import os
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QPoint, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import (
    QApplication, QFormLayout, QGroupBox, QLabel, QPushButton, QSplitter, QVBoxLayout, QWidget,
)

from collapsible import CollapsibleGroupBox
from step_scan_app import LiveScanWindow, ParameterPanel, StepScanGui


class CollapsibleGroupBoxTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def _box(self):
        window = QWidget()
        layout = QVBoxLayout(window)
        box = CollapsibleGroupBox("Section")
        form = QFormLayout(box)
        rows = [QLabel(f"row {index}") for index in range(4)]
        for row in rows:
            form.addRow("Name", row)
        button = QPushButton("Start")
        button.setMinimumHeight(42)
        form.addRow(button)
        layout.addWidget(box)
        layout.addStretch(1)
        window.resize(300, 400)
        window.show()
        QTest.qWait(20)
        self.addCleanup(window.close)
        return window, box, rows + [button]

    def _click_header(self, box):
        QTest.mouseClick(box, Qt.LeftButton, pos=QPoint(20, box.header_height() // 2))
        QTest.qWait(20)

    def test_clicking_the_title_bar_folds_and_unfolds(self):
        _window, box, widgets = self._box()
        height = box.height()
        changes = []
        box.expanded_changed.connect(changes.append)

        self._click_header(box)
        self.assertFalse(box.expanded)
        self.assertEqual(box.height(), box.header_height())
        # The content keeps its visibility and stays below the title bar,
        # where the box clips it away.
        for widget in widgets:
            self.assertTrue(widget.isVisible())
            self.assertGreaterEqual(widget.geometry().top(), box.header_height())

        self._click_header(box)
        self.assertTrue(box.expanded)
        self.assertEqual(box.height(), height)
        self.assertEqual(changes, [False, True])

    def test_clicking_the_content_does_not_fold(self):
        _window, box, _widgets = self._box()
        QTest.mouseClick(box, Qt.LeftButton, pos=QPoint(20, box.height() - 5))
        self.assertTrue(box.expanded)

    def test_content_shown_while_folded_stays_out_of_the_title_bar(self):
        _window, box, widgets = self._box()
        widgets[1].hide()
        box.collapse()
        widgets[1].show()
        QTest.qWait(20)
        self.assertEqual(box.height(), box.header_height())
        for widget in widgets:
            self.assertGreaterEqual(widget.geometry().top(), box.header_height())
        box.expand()
        QTest.qWait(20)
        self.assertGreater(box.height(), box.header_height())

    def test_every_section_of_the_app_folds(self):
        panel = ParameterPanel()
        self.addCleanup(panel.close)
        window = StepScanGui()
        self.addCleanup(window.close)
        live = LiveScanWindow(window.theme_colors, window.accent_color, window)
        for widget in (panel, live, window):
            groups = widget.findChildren(QGroupBox)
            self.assertTrue(groups)
            for group in groups:
                with self.subTest(section=group.title()):
                    self.assertIsInstance(group, CollapsibleGroupBox)


class SplitterSectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_folded_image_gives_its_height_to_the_spectrum_and_gets_it_back(self):
        window = StepScanGui()
        self.addCleanup(window.close)
        window.resize(1400, 900)
        window.show()
        QTest.qWait(50)
        groups = {group.title(): group for group in window.findChildren(CollapsibleGroupBox)}
        image, spectrum = groups["Image"], groups["Spectrum"]
        self.assertIsInstance(image, CollapsibleGroupBox)
        self.assertIsInstance(spectrum, CollapsibleGroupBox)
        splitter = image.parentWidget().parentWidget()
        self.assertIsInstance(splitter, QSplitter)
        sizes = splitter.sizes()

        image.collapse()
        QTest.qWait(50)
        self.assertFalse(window.overlay_toolbar.isVisible())
        folded = splitter.sizes()
        self.assertEqual(folded[0], image.header_height())
        self.assertEqual(sum(folded), sum(sizes))

        image.expand()
        QTest.qWait(50)
        self.assertTrue(window.overlay_toolbar.isVisible())
        self.assertEqual(splitter.sizes(), sizes)


if __name__ == "__main__":
    unittest.main()
