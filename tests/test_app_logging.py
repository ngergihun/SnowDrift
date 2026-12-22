import logging
import os
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication

import app_logging
from step_scan_app import (
    SingleMeasurementWorker, StepScanGui, StepScanParameters, StepScanSequenceWorker,
)
from step_scan_sequence import DRIFT_CHANNEL, DriftCorrectedStepScan


class SetupLoggingTests(unittest.TestCase):
    def setUp(self):
        self.folder = Path(tempfile.mkdtemp())
        self.addCleanup(app_logging.reset_logging)
        self.hooks = (sys.excepthook, threading.excepthook)

    def _text(self):
        for handler in logging.getLogger().handlers:
            handler.flush()
        return (self.folder / app_logging.LOG_FILE_NAME).read_text(encoding="utf-8")

    def test_records_of_every_module_go_to_the_file(self):
        path = app_logging.setup_logging(self.folder)
        self.assertEqual(path, self.folder / app_logging.LOG_FILE_NAME)
        self.assertEqual(app_logging.log_file(), path)
        self.assertEqual(app_logging.log_dir(), self.folder)
        logging.getLogger("scan_control").info("Scan started at 5 \u00b5m")
        logging.getLogger("step_scan_app").debug("Some detail")
        text = self._text()
        self.assertIn("Logging started", text)
        self.assertRegex(text, r"INFO +\[MainThread\] scan_control: Scan started at 5 \u00b5m")
        self.assertIn("DEBUG    [MainThread] step_scan_app: Some detail", text)

    def test_setting_up_again_does_not_duplicate_records(self):
        app_logging.setup_logging(self.folder)
        app_logging.setup_logging(self.folder)
        logging.getLogger("snowdrift.test").warning("once")
        self.assertEqual(self._text().count("once"), 1)

    def test_reset_restores_the_exception_hooks(self):
        app_logging.setup_logging(self.folder)
        self.assertIs(sys.excepthook, app_logging.log_uncaught)
        self.assertTrue(app_logging.is_set_up())
        app_logging.reset_logging()
        self.assertEqual((sys.excepthook, threading.excepthook), self.hooks)
        self.assertFalse(app_logging.is_set_up())
        self.assertIsNone(app_logging.log_file())

    def test_an_unwritable_folder_leaves_the_console_only(self):
        blocker = self.folder / "file"
        blocker.write_text("")
        with self.assertLogs("snowdrift", logging.WARNING) as logs:
            self.assertIsNone(app_logging.setup_logging(blocker / "logs"))
        self.assertIn("No log file", logs.output[0])
        self.assertTrue(app_logging.is_set_up())

    def test_uncaught_exceptions_are_logged_with_their_traceback(self):
        app_logging.setup_logging(self.folder)
        try:
            raise ValueError("boom in a slot")
        except ValueError:
            sys.excepthook(*sys.exc_info())
        text = self._text()
        self.assertIn("CRITICAL", text)
        self.assertIn("Uncaught exception", text)
        self.assertIn("Traceback (most recent call last)", text)
        self.assertIn("ValueError: boom in a slot", text)

    def test_uncaught_exceptions_of_threads_are_logged(self):
        app_logging.setup_logging(self.folder)

        def fail():
            raise RuntimeError("boom in a thread")

        thread = threading.Thread(target=fail, name="Worker")
        thread.start()
        thread.join()
        text = self._text()
        self.assertIn("Uncaught exception in thread Worker", text)
        self.assertIn("RuntimeError: boom in a thread", text)

    def test_the_folder_can_be_set_by_the_environment(self):
        with patch.dict(os.environ, {app_logging.LOG_DIR_ENV: str(self.folder / "custom")}):
            self.assertEqual(app_logging.default_log_dir(), self.folder / "custom")
        with patch.dict(os.environ, {app_logging.LOG_DIR_ENV: ""}):
            self.assertEqual(app_logging.default_log_dir(), Path.home() / ".snowdrift" / "logs")


class AppLoggingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_a_failed_measurement_logs_its_traceback(self):
        worker = SingleMeasurementWorker(None, None, StepScanParameters())
        failures = []
        worker.failed.connect(failures.append)
        with self.assertLogs("step_scan_app", logging.ERROR) as logs:
            worker.run()
        self.assertEqual(failures, ["Instrument is not connected."])
        self.assertIn("Measurement failed", logs.output[0])
        self.assertIn("ConnectionError: Instrument is not connected.", logs.output[0])

    def test_a_failed_sequence_logs_its_traceback(self):
        def scanner(image):
            raise RuntimeError("scan lost")

        worker = StepScanSequenceWorker(StepScanParameters(), [1.0, 2.0], scanner)
        failures = []
        worker.failed.connect(failures.append)
        with self.assertLogs("step_scan_app", logging.ERROR) as logs:
            worker.run()
        self.assertEqual(failures, ["scan lost"])
        self.assertIn("Sequence failed", logs.output[0])
        self.assertIn("RuntimeError: scan lost", logs.output[0])

    def test_the_step_scan_logs_every_image_with_its_drift(self):
        data = {DRIFT_CHANNEL: [[0.0, 1.0], [1.0, 0.0]]}
        sequence = DriftCorrectedStepScan(
            StepScanParameters(), [1.0, 2.0], lambda image: data,
            align=lambda reference, image, parameters: ((0.1, -0.2), 0.01),
        )
        with self.assertLogs("step_scan_sequence", logging.INFO) as logs:
            sequence.run()
        self.assertEqual(len(logs.output), 3)
        self.assertIn("drift reference", logs.output[0])
        self.assertIn("drift +0.1000, -0.2000 um (alignment error 0.01)", logs.output[1])

    def test_show_log_folder(self):
        window = StepScanGui()
        self.addCleanup(window.close)
        self.assertIn(window.log_folder_action, window.menuBar().actions()[0].menu().actions())
        with patch("step_scan_app.QMessageBox.information") as information:
            window.show_log_folder()
        information.assert_called_once()

        folder = Path(tempfile.mkdtemp())
        self.addCleanup(app_logging.reset_logging)
        app_logging.setup_logging(folder)
        with patch("step_scan_app.QDesktopServices.openUrl", return_value=True) as open_url:
            window.show_log_folder()
        self.assertEqual(Path(open_url.call_args[0][0].toLocalFile()), folder)


if __name__ == "__main__":
    unittest.main()
