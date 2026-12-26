from PySide6.QtCore import Qt
from PySide6.QtGui import (
    QFont,
    QPainter,
    QPen,
)





def draw(painter, rect):
    painter.save()



    painter.setRenderHint(
        QPainter.RenderHint.Antialiasing
    )



    painter.setPen(QPen())



    painter.setFont(
        QFont(
            "Arial",
            10,
            QFont.Weight.Bold,
        )
    )



    painter.drawText(
        rect,
        Qt.AlignmentFlag.AlignCenter,
        "MultiheadAttention",
    )



    painter.restore()