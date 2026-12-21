"""Theme palettes and stylesheet for the step-scan GUI."""

from string import Template


THEMES = {
    "Dark": {
        "background": "#1e1e1e", "text": "#cccccc", "card": "#252526",
        "card_border": "#3c3c3c", "muted": "#a6a6a6",
        "section_title": "#f0f0f0", "input": "#1e1e1e",
        "input_text": "#e6e6e6", "input_border": "#454545",
        "button": "#3a3d41", "button_text": "#ffffff",
        "button_border": "#505357", "button_hover": "#50545a",
        "button_pressed": "#292b2e", "disabled_background": "#303030",
        "disabled_text": "#858585", "status_background": "#094771",
        "status_text": "#c8dff0", "scrollbar": "#555555",
        "axis": "#a6a6a6", "axis_line": "#737373",
    },
    "Light": {
        "background": "#f4f5f7", "text": "#24292f", "card": "#ffffff",
        "card_border": "#d0d7de", "muted": "#57606a",
        "section_title": "#24292f", "input": "#ffffff",
        "input_text": "#24292f", "input_border": "#a8b1ba",
        "button": "#f0f2f4", "button_text": "#24292f",
        "button_border": "#a8b1ba", "button_hover": "#e0e5e9",
        "button_pressed": "#cdd5dc", "disabled_background": "#e9ecef",
        "disabled_text": "#6e7781", "status_background": "#d9efff",
        "status_text": "#06456f", "scrollbar": "#9ca6af",
        "axis": "#57606a", "axis_line": "#a8b1ba",
    },
}

MATERIAL_STYLE = Template("""
QMainWindow {
    background-color: $background;
    color: $text;
    font-family: "Segoe UI", "Roboto", Arial, sans-serif;
    font-size: 11pt;
}
QMenuBar {
    background-color: $card;
    color: $text;
    padding: 4px;
}
QMenuBar::item, QMenu::item {
    border-radius: 3px;
    padding: 6px 10px;
}
QMenuBar::item:selected, QMenu::item:selected {
    background-color: $accent_container;
}
QMenu {
    background-color: $card;
    border: 1px solid $card_border;
    border-radius: 6px;
    padding: 6px;
}
QScrollArea, QScrollArea > QWidget > QWidget {
    background-color: $background;
}
QTabWidget::pane {
    border: 0;
    background-color: $background;
    top: -1px;
}
QTabBar::tab {
    min-height: 30px;
    padding: 7px 14px;
    color: $muted;
    background-color: transparent;
    border: 0;
    border-bottom: 3px solid transparent;
}
QTabBar::tab:selected {
    color: $accent;
    border-bottom-color: $accent;
}
QTabBar::tab:hover {
    background-color: $button_hover;
    border-radius: 3px;
}
QGroupBox {
    border: 1px solid $card_border;
    border-radius: 6px;
    margin-top: 0;
    padding: 28px 10px 10px 10px;
    background-color: $card;
    font-weight: 600;
    color: $section_title;
}
QGroupBox#displayGroup {
    padding: 22px 10px 4px 10px;
}
QGroupBox::title {
    subcontrol-origin: padding;
    subcontrol-position: top left;
    left: 6px;
    top: 4px;
    color: $section_title;
}
QLabel {
    color: $text;
    background-color: transparent;
}
QDoubleSpinBox, QSpinBox, QComboBox, QLineEdit {
    min-height: 22px;
    max-height: 30px;
    border: 1px solid $input_border;
    border-radius: 3px;
    padding: 3px 8px;
    background-color: $input;
    color: $input_text;
    selection-background-color: $accent;
    selection-color: #ffffff;
}
QListWidget, QTreeWidget {
    border: 1px solid $input_border;
    border-radius: 3px;
    background-color: $input;
    color: $input_text;
    selection-background-color: $accent;
    selection-color: #ffffff;
}
QTreeWidget#rapidPointsList::item,
QListWidget#referenceSpectraList::item {
    border-bottom: 1px solid $card_border;
}
QTreeWidget#rapidPointsList::item:selected,
QListWidget#referenceSpectraList::item:selected {
    background-color: $accent_container;
}
QTreeWidget#rapidPointsList::branch {
    background-color: transparent;
    border-bottom: 1px solid $card_border;
}
QTreeWidget#rapidPointsList::branch:selected {
    background-color: $accent_container;
}
QLineEdit#linescanName {
    min-height: 18px;
    padding: 1px 6px;
    font-weight: 600;
}
QToolButton#linescanToggle {
    border: none;
    background-color: transparent;
    color: $muted;
}
QLabel#pointIndex {
    color: $muted;
    font-weight: 600;
}
QLabel#pointPrefix {
    color: $text;
    font-weight: 600;
}
QLabel#fieldInfo {
    color: $muted;
}
QLabel#pointCoordinates {
    color: $muted;
    font-size: 11px;
}
QLineEdit#pointName {
    min-height: 18px;
    padding: 1px 6px;
}
QLineEdit#pointName[readOnly="true"] {
    border: 1px solid transparent;
    background-color: transparent;
}
QToolButton#pointDeleteButton {
    border: none;
    color: $muted;
}
QToolButton#pointDeleteButton:hover {
    color: #ef4444;
}
QDoubleSpinBox:focus, QSpinBox:focus, QComboBox:focus, QLineEdit:focus {
    border: 1px solid $accent;
}
QDoubleSpinBox#parameterSpinBox::up-button,
QDoubleSpinBox#parameterSpinBox::down-button,
QSpinBox#parameterSpinBox::up-button,
QSpinBox#parameterSpinBox::down-button {
    subcontrol-origin: border;
    width: 0px;
    border: none;
}
QComboBox::drop-down {
    border: 0;
    width: 22px;
}
QPushButton {
    min-height: 28px;
    max-height: 30px;
    border: 1px solid $button_border;
    border-radius: 3px;
    padding: 6px 14px;
    background-color: $button;
    color: $button_text;
    font-weight: 600;
}
QPushButton:hover {
    background-color: $button_hover;
}
QPushButton:pressed {
    background-color: $button_pressed;
}
QPushButton:checked {
    background-color: $accent;
    color: #ffffff;
    border-color: $accent;
}
QPushButton:disabled {
    background-color: $disabled_background;
    color: $disabled_text;
    border-color: $card_border;
}
QPushButton#measureButton {
    background-color: $accent;
    color: #ffffff;
    border-color: $accent;
}
QPushButton#measureButton:hover {
    background-color: $primary_hover;
    color: #ffffff;
}
QPushButton#measureButton:pressed {
    background-color: $primary_hover;
    color: #ffffff;
}
QPushButton#measureButton:disabled {
    background-color: $disabled_background;
    color: $disabled_text;
    border-color: $card_border;
}
QToolButton {
    border: 1px solid $button_border;
    border-radius: 3px;
    background-color: transparent;
    color: $text;
}
QToolButton:hover {
    background-color: $button_hover;
}
QToolButton:checked {
    background-color: $accent_container;
}
QToolButton:disabled {
    background-color: transparent;
    color: $disabled_text;
}
QFrame#overlayToolbar {
    background-color: $card;
    border: 1px solid $card_border;
    border-radius: 6px;
}
QProgressBar {
    background-color: $input;
    border: 1px solid $input_border;
    border-radius: 4px;
    color: $text;
    min-height: 18px;
    text-align: center;
}
QProgressBar::chunk {
    background-color: $accent_container;
    border-radius: 3px;
}
QStatusBar {
    background-color: $background;
    border-top: 0;
}
QStatusBar QLabel {
    min-height: 22px;
    border: 1px solid $card_border;
    border-radius: 3px;
    padding: 3px 8px;
    background-color: $status_background;
    color: $status_text;
}
QMessageBox, QDialog {
    background-color: $background;
    color: $text;
}
QScrollBar:vertical {
    background-color: $card;
    width: 10px;
    margin: 0;
}
QScrollBar::handle:vertical {
    background-color: $scrollbar;
    min-height: 25px;
    border-radius: 4px;
}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
    height: 0;
}
""")

STYLE_ACCENTS = {
    "Blue": ("#007acc", "#d9efff", "#094771"),
    "Hot Pink": ("#ff1493", "#ffd6ea", "#5a2440"),
    "Coral": ("#ff6f61", "#ffe0dc", "#5a2a27"),
    "Amber": ("#d18b00", "#ffedc2", "#4d390e"),
    "Teal": ("#00897b", "#ccefeb", "#123f3b"),
    "Indigo": ("#5b5fc7", "#e0e0ff", "#30315e"),
}


def material_style(accent, accent_container, theme="Dark", primary_hover="#094771"):
    colors = {
        **THEMES[theme],
        "accent": accent,
        "accent_container": accent_container,
        "primary_hover": primary_hover,
    }
    return MATERIAL_STYLE.substitute(colors)

