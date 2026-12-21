import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent


class UnusablePySnomTests(unittest.TestCase):
    def test_app_opens_when_pysnom_has_newer_syntax(self):
        # As on Python 3.9, where pySNOM's match statements are a SyntaxError.
        with tempfile.TemporaryDirectory() as folder:
            package = Path(folder) / "pySNOM"
            package.mkdir()
            (package / "__init__.py").write_text("not valid python\n")
            code = (
                "from PySide6.QtWidgets import QApplication\n"
                "import step_scan_app as app\n"
                "qt = QApplication([])\n"
                "window = app.StepScanGui()\n"
                "assert app.NormalizeSpectrum is None\n"
                "print(app.PYSNOM_PROBLEM)\n"
            )
            environment = dict(
                os.environ,
                PYTHONPATH=os.pathsep.join([folder, str(PROJECT)]),
                QT_QPA_PLATFORM="offscreen",
            )
            result = subprocess.run(
                [sys.executable, "-B", "-c", code],
                env=environment, capture_output=True, text=True, timeout=60,
            )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("does not support Python", result.stdout)


if __name__ == "__main__":
    unittest.main()
