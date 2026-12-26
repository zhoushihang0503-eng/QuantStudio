from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QBrush, QColor, QFont, QPainter, QPen


def draw(painter, rect):
    painter.save()
    try:
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        center_x = rect.center().x()
        center_y = rect.center().y()
        box_width = min(108.0, rect.width() * 0.72)
        box_height = min(38.0, rect.height() * 0.62)
        box = QRectF(
            center_x - box_width / 2,
            center_y - box_height / 2,
            box_width,
            box_height,
        )
        painter.setPen(QPen(QColor("#B7791F"), 2))
        painter.drawLine(
            QPointF(rect.left() + rect.width() * 0.06, center_y),
            QPointF(box.left(), center_y),
        )
        painter.drawLine(
            QPointF(box.right(), center_y),
            QPointF(rect.right() - rect.width() * 0.06, center_y),
        )
        painter.setBrush(QBrush(QColor("#FFF1D6")))
        painter.setPen(QPen(QColor("#B7791F"), 1))
        painter.drawRoundedRect(box, 5, 5)
        painter.setPen(QPen(QColor("#684515")))
        painter.setFont(QFont("Arial", 9, QFont.Weight.Bold))
        painter.drawText(
            box,
            Qt.AlignmentFlag.AlignCenter,
            "AdaptiveAvg\nPool2d",
        )
    finally:
        painter.restore()