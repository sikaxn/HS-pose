"""Fixed high contrast Fusion palette for the VISCA desk on Windows."""

from PyQt5 import QtGui, QtWidgets


def apply_dark_theme(app: QtWidgets.QApplication) -> None:
    app.setStyle("Fusion")
    palette = QtGui.QPalette()
    colors = {
        QtGui.QPalette.Window: "#24272D",
        QtGui.QPalette.WindowText: "#F2F5F8",
        QtGui.QPalette.Base: "#1B1D22",
        QtGui.QPalette.AlternateBase: "#2C3037",
        QtGui.QPalette.ToolTipBase: "#1B1D22",
        QtGui.QPalette.ToolTipText: "#F2F5F8",
        QtGui.QPalette.Text: "#F2F5F8",
        QtGui.QPalette.Button: "#343942",
        QtGui.QPalette.ButtonText: "#F2F5F8",
        QtGui.QPalette.BrightText: "#FFFFFF",
        QtGui.QPalette.Highlight: "#3B76B4",
        QtGui.QPalette.HighlightedText: "#FFFFFF",
        QtGui.QPalette.Link: "#82BCFF",
    }
    for role, color in colors.items():
        palette.setColor(role, QtGui.QColor(color))
    palette.setColor(QtGui.QPalette.Disabled, QtGui.QPalette.Text, QtGui.QColor("#A7B0BC"))
    palette.setColor(QtGui.QPalette.Disabled, QtGui.QPalette.ButtonText, QtGui.QColor("#A7B0BC"))
    app.setPalette(palette)
    app.setStyleSheet("""
        QWidget { background: #24272D; color: #F2F5F8; }
        QMainWindow, QDialog { background: #24272D; }
        QGroupBox { background: #2C3037; border: 1px solid #52606D;
            border-radius: 7px; margin-top: 12px; padding: 8px; font-weight: bold; }
        QGroupBox::title { subcontrol-origin: margin; left: 10px; padding: 0 4px; }
        QPushButton, QToolButton { background: #343942; color: #F2F5F8;
            border: 1px solid #657483; border-radius: 4px; padding: 5px 9px; }
        QPushButton:hover, QToolButton:hover { background: #3B76B4; color: white; }
        QPushButton:pressed, QPushButton:checked { background: #285B91; color: white; }
        QPushButton:disabled { background: #333840; color: #A7B0BC; border-color: #4D5863; }
        QLineEdit, QSpinBox, QComboBox, QKeySequenceEdit { background: #1B1D22;
            color: #F2F5F8; border: 1px solid #657483; border-radius: 4px; padding: 4px; }
        QKeySequenceEdit QLineEdit { background: #1B1D22; color: #F2F5F8; border: none; }
        QListWidget, QTableWidget, QTreeWidget { background: #1B1D22;
            alternate-background-color: #2C3037; color: #F2F5F8;
            border: 1px solid #52606D; gridline-color: #52606D; }
        QListWidget::item:selected, QTableWidget::item:selected { background: #3B76B4; color: white; }
        QHeaderView::section { background: #343942; color: #F2F5F8;
            border: 1px solid #52606D; padding: 5px; }
        QMenu, QComboBox QAbstractItemView { background: #1B1D22; color: #F2F5F8;
            border: 1px solid #52606D; }
        QMenu::item:selected { background: #3B76B4; color: white; }
        QStatusBar, QToolBar { background: #1B1D22; color: #F2F5F8; }
        QTabWidget::pane { border: 1px solid #52606D; }
        QTabBar::tab { background: #343942; color: #F2F5F8; padding: 7px 12px; }
        QTabBar::tab:selected { background: #3B76B4; color: white; }
        QScrollArea, QScrollArea > QWidget > QWidget { background: #24272D; }
        QToolTip { background: #1B1D22; color: #F2F5F8; border: 1px solid #657483; }
    """)
