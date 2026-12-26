from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QPen


def draw(painter, rect, name):
    center_y = rect.center().y()

    painter.setPen(
        QPen(QColor("#2F6FED"), 2)
    )
    painter.drawLine(
        QPointF(rect.left() + 15, center_y),
        QPointF(
            rect.center().x() - 20,
            center_y,
        ),
    )
    painter.drawLine(
        QPointF(
            rect.center().x() + 20,
            center_y,
        ),
        QPointF(rect.right() - 15, center_y),
    )

    painter.drawText(
        QRectF(
            rect.center().x() - 20,
            center_y - 22,
            40,
            44,
        ),
        Qt.AlignmentFlag.AlignCenter,
        name,
    )