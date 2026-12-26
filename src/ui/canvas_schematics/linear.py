from PySide6.QtCore import Qt
from PySide6.QtGui import QFont, QPainter, QPen



def draw(painter, rect, module_name=None):
    painter.save()
    painter.setRenderHint(
        QPainter.RenderHint.Antialiasing
    )


    pen = QPen()
    pen.setWidth(2)
    painter.setPen(pen)


    center_y = rect.center().y()


    painter.drawLine(
        rect.left() + 20,
        center_y,
        rect.right() - 20,
        center_y,
    )


    painter.drawLine(
        rect.left() + 20,
        center_y - 20,
        rect.right() - 20,
        center_y - 20,
    )


    painter.drawLine(
        rect.left() + 20,
        center_y + 20,
        rect.right() - 20,
        center_y + 20,
    )


    painter.setPen(QPen())
    painter.setFont(
        QFont("Arial", 10, QFont.Weight.Bold)
    )


    painter.drawText(
        rect,
        Qt.AlignmentFlag.AlignCenter,
        "Linear",
    )


    painter.restore()
    