from PySide6.QtCore import Qt


def draw(painter, rect):
    painter.drawText(
        rect,
        Qt.AlignmentFlag.AlignCenter,
        "Input Features →",
    )