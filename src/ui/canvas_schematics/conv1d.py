from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QBrush, QColor, QPen


def draw(painter, rect):
    center = rect.center()

    painter.setBrush(
        QBrush(QColor("#DCE7FB"))
    )
    painter.setPen(
        QPen(QColor("#2F6FED"), 1)
    )

    for index in range(6):
        painter.drawRect(
            rect.left() + 25 + index * 14,
            center.y() - 8,
            12,
            16,
        )

    painter.setBrush(
        QBrush(QColor("#2F6FED"))
    )
    painter.setPen(Qt.PenStyle.NoPen)

    painter.drawRect(
        center.x() - 8,
        center.y() - 14,
        16,
        28,
    )

    painter.setPen(QPen(QColor("#5A6473")))
    painter.drawText(
        QRectF(
            center.x() + 20,
            center.y() - 12,
            70,
            24,
        ),
        Qt.AlignmentFlag.AlignCenter,
        "Conv1d",
    )