from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QBrush, QColor, QPen


def draw(painter, rect):
    center_y = rect.center().y()

    painter.setPen(
        QPen(QColor("#2F6FED"), 2)
    )
    painter.drawLine(
        QPointF(rect.left() + 15, center_y),
        QPointF(
            rect.center().x() - 25,
            center_y,
        ),
    )
    painter.drawLine(
        QPointF(
            rect.center().x() + 25,
            center_y,
        ),
        QPointF(rect.right() - 15, center_y),
    )

    painter.setBrush(
        QBrush(QColor("#DCE7FB"))
    )
    painter.setPen(
        QPen(QColor("#2F6FED"), 1)
    )
    painter.drawRect(
        rect.center().x() - 25,
        center_y - 16,
        50,
        32,
    )

    painter.setPen(QPen(QColor("#1F2A44")))
    painter.drawText(
        QRectF(
            rect.center().x() - 25,
            center_y - 16,
            50,
            32,
        ),
        Qt.AlignmentFlag.AlignCenter,
        "μ σ",
    )