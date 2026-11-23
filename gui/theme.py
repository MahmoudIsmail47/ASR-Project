# gui/theme.py -- Dark card theme matching gui_preview.html for the PySide6 Desktop App
from PySide6.QtGui import QColor, QPalette

COLORS = {
    "bg": "#0B1120",
    "surface": "#111827",
    "card": "#162033",
    "input_bg": "#0F172A",
    "border": "#283548",
    "border_focus": "#3B82F6",
    "text": "#F1F5F9",
    "muted": "#94A3B8",
    "primary": "#2563EB",
    "primary_hover": "#1D4ED8",
    "success": "#22C55E",
    "warning": "#F59E0B",
    "error": "#EF4444",
}

APP_QSS = """
QMainWindow, QDialog, QWidget {
    background-color: #0B1120;
    color: #F1F5F9;
    font-family: "Segoe UI", "Inter", "Ubuntu", sans-serif;
    font-size: 13px;
}

QFrame[card="true"] {
    background-color: #162033;
    border: 1px solid #283548;
    border-radius: 8px;
}

QFrame[subcard="true"] {
    background-color: #0F172A;
    border: 1px solid #283548;
    border-radius: 6px;
}

QFrame[alert="ok"] {
    background-color: #052E16;
    border: 1px solid #166534;
    border-left: 4px solid #22C55E;
    border-radius: 6px;
}

QFrame[alert="info"] {
    background-color: #0C1A3B;
    border: 1px solid #1D4ED8;
    border-left: 4px solid #3B82F6;
    border-radius: 6px;
}

QFrame[alert="warn"] {
    background-color: #2A1B04;
    border: 1px solid #B45309;
    border-left: 4px solid #F59E0B;
    border-radius: 6px;
}

QFrame[alert="error"] {
    background-color: #2B0A0A;
    border: 1px solid #991B1B;
    border-left: 4px solid #EF4444;
    border-radius: 6px;
}

QGroupBox {
    background-color: #162033;
    border: 1px solid #283548;
    border-radius: 8px;
    margin-top: 10px;
    padding: 14px 10px 10px 10px;
    font-weight: 600;
}

QGroupBox::title {
    subcontrol-origin: margin;
    subcontrol-position: top left;
    left: 12px;
    padding: 0 6px;
    color: #F8FAFC;
    background-color: #0B1120;
    border-radius: 4px;
}

QLabel {
    background: transparent;
    color: #F1F5F9;
}

QLabel[muted="true"] {
    color: #94A3B8;
}

QLabel[chip="cached"] {
    background-color: #052E16;
    border: 1px solid #22C55E;
    color: #4ADE80;
    border-radius: 5px;
    padding: 3px 9px;
    font-size: 12px;
    font-weight: 600;
}

QLabel[chip="downloading"] {
    background-color: #0C1A3B;
    border: 1px solid #3B82F6;
    color: #93C5FD;
    border-radius: 5px;
    padding: 3px 9px;
    font-size: 12px;
    font-weight: 600;
}

QLabel[chip="missing"] {
    background-color: #0F172A;
    border: 1px solid #334155;
    color: #94A3B8;
    border-radius: 5px;
    padding: 3px 9px;
    font-size: 12px;
}

QTabWidget::pane {
    border: 1px solid #283548;
    border-radius: 8px;
    background-color: #0B1120;
    top: -1px;
    padding: 6px;
}

QTabBar::tab {
    background-color: #111827;
    color: #94A3B8;
    border: 1px solid #1E293B;
    border-bottom: none;
    border-top-left-radius: 6px;
    border-top-right-radius: 6px;
    padding: 8px 16px;
    margin-right: 4px;
    font-weight: 500;
}

QTabBar::tab:hover {
    background-color: #162033;
    color: #E2E8F0;
}

QTabBar::tab:selected {
    background-color: #162033;
    color: #F8FAFC;
    border: 1px solid #283548;
    border-top: 2px solid #3B82F6;
    font-weight: 600;
}

QPushButton {
    background-color: #0F172A;
    border: 1px solid #334155;
    border-radius: 6px;
    padding: 6px 12px;
    min-height: 18px;
    color: #E2E8F0;
    font-weight: 500;
}

QPushButton[tablebtn="true"] {
    padding: 3px 10px;
    min-height: 20px;
    min-width: 76px;
    font-size: 12px;
}

QPushButton:hover {
    background-color: #1E293B;
    border-color: #475569;
}

QPushButton:pressed {
    background-color: #0B1120;
}

QPushButton:disabled {
    background-color: #111827;
    color: #475569;
    border-color: #1E293B;
}

QPushButton[variant="primary"] {
    background-color: #2563EB;
    border: 1px solid #2563EB;
    color: #FFFFFF;
    font-weight: 600;
}

QPushButton[variant="primary"]:hover {
    background-color: #1D4ED8;
    border-color: #1D4ED8;
}

QPushButton[variant="primary"]:disabled {
    background-color: #1E3A8A;
    color: #93C5FD;
    border-color: #1E3A8A;
}

QPushButton[variant="success"] {
    background-color: #16A34A;
    border: 1px solid #16A34A;
    color: #FFFFFF;
    font-weight: 600;
}

QPushButton[variant="success"]:hover {
    background-color: #15803D;
}

QPushButton[variant="warning"] {
    background-color: #0F172A;
    border: 1px solid #D97706;
    color: #FBBF24;
    font-weight: 600;
}

QPushButton[variant="warning"]:hover {
    background-color: #2A1B04;
}

QPushButton[variant="danger"] {
    background-color: #0F172A;
    border: 1px solid #DC2626;
    color: #F87171;
    font-weight: 600;
}

QPushButton[variant="danger"]:hover {
    background-color: #2B0A0A;
}

QPushButton[variant="danger"]:disabled {
    background-color: #111827;
    color: #475569;
    border-color: #1E293B;
}

QPushButton[step_state="done"], QPushButton[step_state="done"]:disabled {
    background-color: #052E16;
    border: 1px solid #22C55E;
    color: #4ADE80;
    font-weight: 600;
}

QPushButton[step_state="done"]:hover {
    background-color: #064E3B;
    border-color: #4ADE80;
}

QPushButton[step_state="running"], QPushButton[step_state="running"]:disabled {
    background-color: #0C1A3B;
    border: 1px solid #3B82F6;
    color: #93C5FD;
    font-weight: 600;
}

QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox, QTextEdit, QTextBrowser, QPlainTextEdit {
    background-color: #0F172A;
    border: 1px solid #334155;
    border-radius: 6px;
    padding: 5px 8px;
    min-height: 20px;
    color: #F1F5F9;
    selection-background-color: #2563EB;
    selection-color: #FFFFFF;
}

QLineEdit:focus, QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus, QTextEdit:focus, QPlainTextEdit:focus {
    border-color: #3B82F6;
}

QLineEdit:read-only {
    background-color: #111827;
    border-color: #1E293B;
    color: #94A3B8;
}

QComboBox::drop-down {
    border: none;
    width: 22px;
}

QComboBox QAbstractItemView {
    background-color: #0F172A;
    color: #F1F5F9;
    border: 1px solid #334155;
    selection-background-color: #2563EB;
}

QPlainTextEdit[console="true"] {
    background-color: #0B1120;
    color: #CBD5E1;
    border: 1px solid #283548;
    font-family: "Cascadia Code", "Consolas", "Courier New", monospace;
    font-size: 12px;
}

QTableWidget {
    background-color: #0F172A;
    alternate-background-color: #131C31;
    gridline-color: #1E293B;
    border: 1px solid #283548;
    border-radius: 6px;
    color: #F1F5F9;
    selection-background-color: #1E3A8A;
    selection-color: #FFFFFF;
}

QTableWidget::item {
    padding: 4px 8px;
}

QHeaderView::section {
    background-color: #162033;
    color: #94A3B8;
    border: none;
    border-bottom: 1px solid #283548;
    border-right: 1px solid #1E293B;
    padding: 6px 8px;
    font-weight: 600;
}

QCheckBox, QRadioButton {
    background: transparent;
    color: #E2E8F0;
    spacing: 6px;
}

QRadioButton[pill="true"], QCheckBox[toggle="true"] {
    background-color: #162033;
    border: 1px solid #475569;
    border-radius: 6px;
    padding: 5px 12px;
    min-height: 20px;
    color: #CBD5E1;
    font-weight: 500;
}

QRadioButton[pill="true"]:hover, QCheckBox[toggle="true"]:hover {
    background-color: #1E293B;
    border-color: #60A5FA;
    color: #F8FAFC;
}

QRadioButton[pill="true"]:checked, QCheckBox[toggle="true"]:checked {
    background-color: #1E3A8A;
    border: 1px solid #3B82F6;
    color: #FFFFFF;
    font-weight: 600;
}

QCheckBox::indicator, QRadioButton::indicator {
    width: 15px;
    height: 15px;
}

QSplitter::handle {
    background-color: #283548;
}

QScrollArea {
    border: none;
    background: transparent;
}

QScrollArea > QWidget > QWidget {
    background: transparent;
}

QScrollBar:vertical {
    background: #0B1120;
    width: 10px;
    border-radius: 5px;
}

QScrollBar::handle:vertical {
    background: #334155;
    min-height: 24px;
    border-radius: 5px;
}

QScrollBar::handle:vertical:hover {
    background: #475569;
}

QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
    height: 0px;
}

QScrollBar:horizontal {
    background: #0B1120;
    height: 10px;
    border-radius: 5px;
}

QScrollBar::handle:horizontal {
    background: #334155;
    min-width: 24px;
    border-radius: 5px;
}

QScrollBar::handle:horizontal:hover {
    background: #475569;
}

QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {
    width: 0px;
}

QScrollBar[timeline="true"]:horizontal {
    background: #0F172A;
    border: 1px solid #283548;
    height: 14px;
    border-radius: 6px;
}

QScrollBar[timeline="true"]::handle:horizontal {
    background: #3B82F6;
    min-width: 36px;
    border-radius: 5px;
}

QScrollBar[timeline="true"]::handle:horizontal:hover {
    background: #60A5FA;
}
"""


def set_prop(widget, name: str, value: str) -> None:
    """Set a Qt dynamic property and polish the widget so QSS updates immediately."""
    widget.setProperty(name, value)
    style = widget.style()
    if style is not None:
        style.unpolish(widget)
        style.polish(widget)
    widget.update()


def apply_theme(app) -> None:
    """Apply Fusion style, dark QPalette base, and modern slate card QSS."""
    app.setStyle("Fusion")
    pal = app.palette()
    pal.setColor(QPalette.Window, QColor(COLORS["bg"]))
    pal.setColor(QPalette.WindowText, QColor(COLORS["text"]))
    pal.setColor(QPalette.Base, QColor(COLORS["input_bg"]))
    pal.setColor(QPalette.AlternateBase, QColor("#131C31"))
    pal.setColor(QPalette.ToolTipBase, QColor(COLORS["card"]))
    pal.setColor(QPalette.ToolTipText, QColor(COLORS["text"]))
    pal.setColor(QPalette.Text, QColor(COLORS["text"]))
    pal.setColor(QPalette.Button, QColor(COLORS["input_bg"]))
    pal.setColor(QPalette.ButtonText, QColor(COLORS["text"]))
    pal.setColor(QPalette.Highlight, QColor(COLORS["primary"]))
    pal.setColor(QPalette.HighlightedText, QColor("#FFFFFF"))
    app.setPalette(pal)
    app.setStyleSheet(APP_QSS)
