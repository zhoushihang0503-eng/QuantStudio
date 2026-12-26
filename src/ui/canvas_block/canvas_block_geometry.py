from PySide6.QtCore import QRectF


BLOCK_WIDTH = 250
BLOCK_HEIGHT = 180


def block_bounding_rect():
    return QRectF(
        0,
        0,
        BLOCK_WIDTH,
        BLOCK_HEIGHT,
    )


def input_port_scene_pos(item):
    return item.mapToScene(
        0,
        BLOCK_HEIGHT / 2,
    )


def output_port_scene_pos(item):
    return item.mapToScene(
        BLOCK_WIDTH,
        BLOCK_HEIGHT / 2,
    )