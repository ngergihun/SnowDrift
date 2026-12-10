"""Reusable accordion-style collapsible frame for PySide6 applications."""

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

_QWIDGETSIZE_MAX = 16777215


class CollapsibleFrame(QFrame):
    """A titled frame whose content is shown or hidden by clicking the title bar.

    When collapsed the frame shrinks to its title bar, so a parent layout or
    splitter gives the freed space to its other widgets.

    Args:
        title: Text shown in the title bar.
        content: Widget shown below the title bar while the frame is expanded.
        parent: Optional parent widget.
        expanded: Initial state.
        header_height: Height of the title bar in pixels.
        title_font_size: Title font size in pixels.
        bottom_margin: Space below the content in pixels.

    Signals:
        toggled(bool): Emitted with the new expanded state after every change.
    """

    toggled = Signal(bool)

    def __init__(
        self,
        title: str,
        content: QWidget,
        parent: QWidget | None = None,
        *,
        expanded: bool = True,
        header_height: int = 10,
        title_font_size: int = 11,
        bottom_margin: int = 6,
    ):
        super().__init__(parent)
        self.setObjectName("collapsibleFrame")
        self.setStyleSheet("QFrame#collapsibleFrame { border: none; }")
        self._content = content
        self._expanded = True
        self._bottom_margin = bottom_margin

        self.header = QPushButton()
        self.header.setFlat(True)
        self.header.setCursor(Qt.PointingHandCursor)
        self.header.setFixedHeight(header_height)
        self.header.setStyleSheet("QPushButton { border: none; text-align: left; }")
        header_layout = QHBoxLayout(self.header)
        header_layout.setContentsMargins(10, 0, 8, 0)

        self.title_label = QLabel(title)
        self.title_label.setStyleSheet(
            f"font-weight: bold; font-size: {title_font_size}px; "
            "border: none; padding: 0; margin: 0;"
        )
        self.title_label.setAttribute(Qt.WA_TransparentForMouseEvents)

        self.chevron = QToolButton()
        self.chevron.setArrowType(Qt.UpArrow)
        self.chevron.setAutoRaise(True)
        self.chevron.setFixedSize(header_height, header_height)
        self.chevron.setAttribute(Qt.WA_TransparentForMouseEvents)

        header_layout.addWidget(self.title_label)
        header_layout.addStretch(1)
        header_layout.addWidget(self.chevron)
        self.header.clicked.connect(self.toggle)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, bottom_margin)
        layout.setSpacing(0)
        layout.addWidget(self.header)
        layout.addWidget(content, 1)

        self.set_expanded(expanded)

    @property
    def content(self) -> QWidget:
        return self._content

    @property
    def expanded(self) -> bool:
        return self._expanded

    def title(self) -> str:
        return self.title_label.text()

    def set_title(self, title: str) -> None:
        self.title_label.setText(title)

    def toggle(self) -> None:
        self.set_expanded(not self._expanded)

    def expand(self) -> None:
        self.set_expanded(True)

    def collapse(self) -> None:
        self.set_expanded(False)

    def set_expanded(self, expanded: bool) -> None:
        expanded = bool(expanded)
        first_call = not hasattr(self, "_initialized")
        self._initialized = True
        if expanded == self._expanded and not first_call:
            return
        self._expanded = expanded
        self._content.setVisible(expanded)
        self.chevron.setArrowType(Qt.UpArrow if expanded else Qt.DownArrow)
        self.setMaximumHeight(
            _QWIDGETSIZE_MAX if expanded else self.header.height() + self._bottom_margin
        )
        if not first_call:
            self.toggled.emit(expanded)
