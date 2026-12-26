from PySide6.QtCore import QPointF
from PySide6.QtGui import QBrush, QColor, QPen


def draw(painter, rect):
    center_y = rect.center().y()

    painter.setPen(
        QPen(QColor("#2F6FED"), 2)
    )
    painter.drawLine(
        QPointF(rect.left() + 15, center_y),
        QPointF(rect.right() - 15, center_y),
    )

    painter.setBrush(
        QBrush(QColor("#FFFFFF"))
    )
    painter.setPen(
        QPen(QColor("#E05252"), 2)
    )

    for offset in (-25, 0, 25):
        center_x = rect.center().x() + offset

        painter.drawEllipse(
            center_x - 5,
            center_y - 5,
            10,
            10,
        )
        painter.drawLine(
            QPointF(center_x - 6, center_y - 6),
            QPointF(center_x + 6, center_y + 6),
        )