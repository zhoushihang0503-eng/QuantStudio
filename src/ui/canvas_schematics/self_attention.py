from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QBrush, QColor, QPen


def draw(painter, rect):
    center = rect.center()

    points = [
        QPointF(center.x() - 35, center.y() - 15),
        QPointF(center.x() + 35, center.y() - 15),
        QPointF(center.x(), center.y() + 20),
    ]

    painter.setPen(
        QPen(QColor("#8A94A6"), 1)
    )

    for first in points:
        for second in points:
            painter.drawLine(
                first,
                second,
            )

    painter.setBrush(
        QBrush(QColor("#2F6FED"))
    )
    painter.setPen(Qt.PenStyle.NoPen)

    for point in points:
        painter.drawEllipse(
            point.x() - 5,
            point.y() - 5,
            10,
            10,
        )

    painter.setPen(QPen(QColor("#5A6473")))
    painter.drawText(
        QRectF(
            rect.left(),
            center.y() + 28,
            rect.width(),
            18,
        ),
        Qt.AlignmentFlag.AlignCenter,
        "Q K V",
    )