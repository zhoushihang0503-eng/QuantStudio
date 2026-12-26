from PySide6.QtGui import (
    QColor,
    QFont,
    QPainterPath,
    QPen,
)
from PySide6.QtWidgets import (
    QGraphicsPathItem,
)

from ui.canvas_update.constants import (
    HORIZONTAL_GAP,
)

def draw_connection(
    window,
    source_block,
    target_block,
    state="ok",
    label_text="Pending",
    tooltip_text="",
):
    start = source_block.output_port_scene_pos()
    end = target_block.input_port_scene_pos()

    path = QPainterPath(start)

    if start.y() == end.y():
        path.lineTo(end)
    else:
        right_x = (
            start.x() + HORIZONTAL_GAP / 2
        )
        corridor_y = (
            source_block.connection_corridor_y
        )
        left_x = (
            end.x() - HORIZONTAL_GAP / 2
        )

        path.lineTo(right_x, start.y())
        path.lineTo(right_x, corridor_y)
        path.lineTo(left_x, corridor_y)
        path.lineTo(left_x, end.y())
        path.lineTo(end)

    if state == "warning":
        connection_color = QColor("#E05252")
    else:
        connection_color = QColor("#2F6FED")

    path.moveTo(end.x()-17,end.y()-6)
    path.lineTo(end.x()-7,end.y())
    path.lineTo(end.x()-17,end.y()+6)
    connection = QGraphicsPathItem(path)
    connection.setPen(
        QPen(connection_color, 2)
    )
    connection.setToolTip(tooltip_text)

    window.model_canvas_scene.addItem(
        connection
    )

    label = window.model_canvas_scene.addText(
        label_text
    )
    label.setToolTip(tooltip_text)
    label.setDefaultTextColor(
        connection_color
    )
    label.setFont(
        QFont("Microsoft YaHei", 9)
    )

    if start.y() == end.y():
        label_x = (
            (start.x() + end.x()) / 2
            - label.boundingRect().width() / 2
        )
        label_y = start.y() - 28
    else:
        right_x = (
            start.x() + HORIZONTAL_GAP / 2
        )
        corridor_y = (
            source_block.connection_corridor_y
        )

        label_x = (
            right_x
            - label.boundingRect().width() / 2
        )
        label_y = (
            corridor_y
            - label.boundingRect().height() / 2
        )

    if start.y()!=end.y():label_y-=18
    label.setPos(label_x, label_y)