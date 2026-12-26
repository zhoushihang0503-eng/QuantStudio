from PySide6.QtGui import QColor, QFont

from ui.canvas_update.constants import MARGIN

def prepare_scene(scene, modules):
    scene.clear()

    title = scene.addText("Model Structure Canvas")
    title.setDefaultTextColor(
        QColor("#1F2A44")
    )
    title.setFont(
        QFont(
            "Microsoft YaHei",
            13,
            QFont.Weight.Bold,
        )
    )
    title.setPos(MARGIN, 10)

    if not modules:
        empty = scene.addText("No modules added yet")
        empty.setDefaultTextColor(
            QColor("#5A6473")
        )
        empty.setPos(MARGIN, 70)