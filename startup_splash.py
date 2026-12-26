"""Logo shown while the step-scan GUI loads.

Importing step_scan_app takes most of the startup time (pySNOM, scipy, pandas),
so the logo has to be on screen before that import. Keep this module light:
PySide6 and the theme palette only.
"""

import sys
from pathlib import Path

from PySide6.QtCore import QPointF, QRect, QRectF, Qt
from PySide6.QtGui import QColor, QGuiApplication, QImage, QPainter, QPen, QPixmap
from PySide6.QtWidgets import QApplication, QLabel

import app_logging
from step_scan_style import THEMES

LOGO_FILE = Path(__file__).resolve().parent / "snow_drift_logo-new.png"
# The drawn part of the image; the rest is a transparent margin.
LOGO_CROP = QRect(0, 281, 2624, 876)
SPLASH_WIDTH = 560
SPLASH_HEIGHT = 250
LOGO_WIDTH = 546

_splash = None


def _splash_pixmap(colors):
    """The logo on a card in the theme colors, or None if it cannot be drawn."""
    logo = QImage(str(LOGO_FILE))
    if logo.isNull():
        return None
    ratio = QGuiApplication.primaryScreen().devicePixelRatio()
    pixmap = QPixmap(round(SPLASH_WIDTH * ratio), round(SPLASH_HEIGHT * ratio))
    pixmap.setDevicePixelRatio(ratio)
    pixmap.fill(QColor(colors["background"]))
    logo = logo.copy(LOGO_CROP).scaledToWidth(
        round(LOGO_WIDTH * ratio), Qt.SmoothTransformation
    )
    logo.setDevicePixelRatio(ratio)
    logo_height = logo.height() / ratio
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.Antialiasing)
    # Flush left: the laser beam enters from the edge of the card.
    painter.drawImage(QPointF(0, (SPLASH_HEIGHT - 30 - logo_height) / 2), logo)
    painter.setPen(QColor(colors["muted"]))
    painter.drawText(
        QRectF(0, SPLASH_HEIGHT - 44, SPLASH_WIDTH, 24), Qt.AlignCenter, "Loading\u2026"
    )
    painter.setPen(QPen(QColor(colors["card_border"]), 1))
    painter.drawRect(QRectF(0.5, 0.5, SPLASH_WIDTH - 1, SPLASH_HEIGHT - 1))
    painter.end()
    return pixmap


def show_splash():
    """Show the logo; creates the QApplication if there is none yet.

    Without a usable logo file the app starts as before, with no splash.
    """
    global _splash
    app = QApplication.instance() or QApplication(sys.argv)
    colors = THEMES["Dark"]
    pixmap = _splash_pixmap(colors)
    if pixmap is None:
        return
    # Not a QSplashScreen: its show() blocks for a second on macOS.
    _splash = QLabel()
    _splash.setWindowFlags(Qt.SplashScreen | Qt.FramelessWindowHint)
    _splash.setPixmap(pixmap)
    _splash.setFixedSize(SPLASH_WIDTH, SPLASH_HEIGHT)
    _splash.move(
        app.primaryScreen().availableGeometry().center() - _splash.rect().center()
    )
    _splash.show()
    # No event loop runs during the imports: paint the logo now.
    app.processEvents()


def close_splash():
    """Close the logo; call it after showing the main window."""
    global _splash
    if _splash is not None:
        # Paint the main window first, so there is no gap between the two.
        QApplication.processEvents()
        _splash.close()
        _splash = None


def main():
    """Entry point of the autoscan-gui command."""
    # First, so that errors while the app loads are logged as well.
    app_logging.setup_logging()
    show_splash()
    import step_scan_app

    return step_scan_app.main()


if __name__ == "__main__":
    sys.exit(main())
