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
            rect.left() + 25 + index * 28,
            center.y() - 10,
            22,
            20,
        )

    painter.setBrush(
        QBrush(QColor("#2F6FED"))
    )
    painter.setPen(Qt.PenStyle.NoPen)

    painter.drawEllipse(
        rect.right() - 40,
        center.y() - 8,
        16,
        16,
    )

    painter.setPen(QPen(QColor("#5A6473")))
    painter.drawText(
        QRectF(
            rect.left(),
            center.y() + 18,
            rect.width(),
            20,
        ),
        Qt.AlignmentFlag.AlignCenter,
        "全局平均 → 单值",
    )