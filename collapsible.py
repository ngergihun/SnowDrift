"""Reusable accordion-style collapsible frame for PySide6 applications."""

from PySide6.QtCore import QEasingCurve, QPointF, QRectF, Qt, QVariantAnimation, Signal
from PySide6.QtGui import QColor, QPainter, QPalette, QPen, QPolygonF
from PySide6.QtWidgets import (
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QToolButton,
    QToolTip,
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


class CollapsibleGroupBox(QGroupBox):
    """A QGroupBox that folds to its title bar when its title bar is clicked.

    A small chevron handle at the right of the title bar shows the state:
    pointing down while expanded, right while collapsed. Collapsing only
    shrinks the box to its title bar, so the content is clipped away rather
    than hidden: the visibility of the child widgets is never touched, and
    code that shows or hides them keeps working while the box is collapsed.

    Signals:
        expanded_changed(bool): Emitted with the new state after every change.
    """

    expanded_changed = Signal(bool)

    HANDLE_SIZE = 16
    HANDLE_MARGIN = 6

    def __init__(self, title: str = "", parent: QWidget | None = None, *, expanded: bool = True):
        super().__init__(title, parent)
        self._expanded = True
        self._hover = False
        self._saved_height = None
        # The contents margins QGroupBox gave the frame, kept while collapsed.
        self._frame_margins = None
        # Chevron angle: 0 points down (expanded), -90 points right (collapsed).
        self._angle = 0.0
        self._animation = QVariantAnimation(self)
        self._animation.setDuration(140)
        self._animation.setEasingCurve(QEasingCurve.OutCubic)
        self._animation.valueChanged.connect(self._set_angle)
        self.setMouseTracking(True)
        if not expanded:
            self.set_expanded(False, animate=False)

    @property
    def expanded(self) -> bool:
        return self._expanded

    def toggle(self) -> None:
        self.set_expanded(not self._expanded)

    def expand(self) -> None:
        self.set_expanded(True)

    def collapse(self) -> None:
        self.set_expanded(False)

    def header_height(self) -> int:
        """Height of the title bar: the space above the content."""
        return max(self.contentsMargins().top(), self.HANDLE_SIZE + 4)

    def _fold_margins(self) -> None:
        """While collapsed, give the layout room for its full content below
        the title bar: a negative bottom margin. A layout squeezed into the
        title bar would push its widgets up over the title; this way they keep
        their size, below the title bar, where the box clips them away."""
        margins = self._frame_margins
        content = self.layout().sizeHint().height() if self.layout() is not None else 0
        self.setContentsMargins(
            margins.left(), margins.top(), margins.right(), -(content + margins.top())
        )

    def changeEvent(self, event) -> None:
        # QGroupBox recomputes its contents margins on style and font changes.
        super().changeEvent(event)
        if self._frame_margins is not None and event.type() in (
            event.Type.StyleChange, event.Type.FontChange
        ):
            self._frame_margins = self.contentsMargins()
            self._fold_margins()
            self.setFixedHeight(self.header_height())

    def setTitle(self, title: str) -> None:
        # QGroupBox recomputes its contents margins on a new title as well.
        super().setTitle(title)
        if self._frame_margins is not None:
            self._frame_margins = self.contentsMargins()
            self._fold_margins()

    def set_expanded(self, expanded: bool, *, animate: bool = True) -> None:
        expanded = bool(expanded)
        if expanded == self._expanded:
            return
        self._expanded = expanded
        if expanded:
            self.setContentsMargins(self._frame_margins)
            self._frame_margins = None
            self.setMaximumHeight(self._saved_height)
            self._saved_height = None
            # Clear the minimum size so that the layout manages it again. A
            # minimum size set on the box itself is not kept.
            self.setMinimumSize(0, 0)
            if self.layout() is not None:
                self.layout().invalidate()
        else:
            self._saved_height = self.maximumHeight()
            self._frame_margins = self.contentsMargins()
            self._fold_margins()
            self.setFixedHeight(self.header_height())
        self.updateGeometry()
        target = 0.0 if expanded else -90.0
        self._animation.stop()
        if animate and self.isVisible():
            self._animation.setStartValue(self._angle)
            self._animation.setEndValue(target)
            self._animation.start()
        else:
            self._set_angle(target)
        self.expanded_changed.emit(expanded)

    def _set_angle(self, angle) -> None:
        self._angle = float(angle)
        self.update()

    def _handle_rect(self) -> QRectF:
        size = self.HANDLE_SIZE
        top = (min(self.header_height(), self.height()) - size) / 2.0
        return QRectF(self.width() - size - self.HANDLE_MARGIN, top, size, size)

    def _in_header(self, position) -> bool:
        return 0 <= position.y() < self.header_height()

    def paintEvent(self, event) -> None:
        super().paintEvent(event)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        rect = self._handle_rect()
        color = QColor(self.palette().color(QPalette.WindowText))
        if self._hover:
            fill = QColor(color)
            fill.setAlpha(36)
            painter.setPen(Qt.NoPen)
            painter.setBrush(fill)
            painter.drawRoundedRect(rect, 4, 4)
        color.setAlpha(235 if self._hover else 150)
        pen = QPen(color, 1.6)
        pen.setCapStyle(Qt.RoundCap)
        pen.setJoinStyle(Qt.RoundJoin)
        painter.setPen(pen)
        painter.setBrush(Qt.NoBrush)
        painter.translate(rect.center())
        painter.rotate(self._angle)
        half = rect.width() * 0.22
        painter.drawPolyline(QPolygonF([
            QPointF(-half, -half / 2.0), QPointF(0.0, half / 2.0), QPointF(half, -half / 2.0)
        ]))

    def _set_hover(self, hover: bool) -> None:
        if hover != self._hover:
            self._hover = hover
            if hover:
                self.setCursor(Qt.PointingHandCursor)
            else:
                self.unsetCursor()
            self.update()

    def mouseMoveEvent(self, event) -> None:
        self._set_hover(self._in_header(event.position()))
        super().mouseMoveEvent(event)

    def leaveEvent(self, event) -> None:
        self._set_hover(False)
        super().leaveEvent(event)

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.LeftButton and self._in_header(event.position()):
            self.toggle()
            event.accept()
            return
        super().mousePressEvent(event)

    def event(self, event) -> bool:
        if event.type() == event.Type.ToolTip and self._handle_rect().contains(QPointF(event.pos())):
            QToolTip.showText(
                event.globalPos(), "Collapse" if self._expanded else "Expand", self
            )
            return True
        return super().event(event)
