from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QBrush, QColor, QPen


def draw(painter, rect):
    center = rect.center()
    grid_left = center.x() - 45
    grid_top = center.y() - 22

    painter.setBrush(
        QBrush(QColor("#DCE7FB"))
    )
    painter.setPen(
        QPen(QColor("#2F6FED"), 1)
    )

    for row in range(4):
        for column in range(4):
            painter.drawRect(
                grid_left + column * 10,
                grid_top + row * 10,
                9,
                9,
            )

    painter.setBrush(
        QBrush(QColor("#2F6FED"))
    )
    painter.setPen(Qt.PenStyle.NoPen)

    painter.drawEllipse(
        center.x() + 25,
        center.y() - 8,
        16,
        16,
    )

    painter.setPen(QPen(QColor("#5A6473")))
    painter.drawText(
        QRectF(
            center.x() + 48,
            center.y() - 12,
            80,
            24,
        ),
        Qt.AlignmentFlag.AlignCenter,
        "全局平均",
    )