from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QBrush, QColor, QFont, QPainter, QPen


def draw(painter, rect):
    painter.save()
    try:
        painter.setRenderHint(
            QPainter.RenderHint.Antialiasing
        )

        center_x = rect.center().x()
        center_y = rect.center().y()

        box_width = min(
            96.0,
            rect.width() * 0.68,
        )
        box_height = min(
            38.0,
            rect.height() * 0.62,
        )

        box = QRectF(
            center_x - box_width / 2,
            center_y - box_height / 2,
            box_width,
            box_height,
        )

        painter.setPen(
            QPen(QColor("#2B6CB0"), 2)
        )

        painter.drawLine(
            QPointF(
                rect.left()
                + rect.width() * 0.06,
                center_y,
            ),
            QPointF(box.left(), center_y),
        )

        painter.drawLine(
            QPointF(box.right(), center_y),
            QPointF(
                rect.right()
                - rect.width() * 0.06,
                center_y,
            ),
        )

        painter.setBrush(
            QBrush(QColor("#DBEAFE"))
        )
        painter.setPen(
            QPen(QColor("#2B6CB0"), 1)
        )
        painter.drawRoundedRect(box, 5, 5)

        painter.setPen(
            QPen(QColor("#1E4E8C"))
        )
        painter.setFont(
            QFont(
                "Arial",
                10,
                QFont.Weight.Bold,
            )
        )
        painter.drawText(
            box,
            Qt.AlignmentFlag.AlignCenter,
            "LSTM",
        )
    finally:
        painter.restore()