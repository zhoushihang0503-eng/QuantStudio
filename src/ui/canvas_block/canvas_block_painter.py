from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import (
    QBrush,
    QColor,
    QFont,
    QPainter,
    QPen,
)

from core.module_registry import (
    get_module_capability,
    get_module_type_by_display_name,
    has_module_capability,
)
from ui.canvas_block.canvas_block_geometry import (
    BLOCK_HEIGHT,
    BLOCK_WIDTH,
    block_bounding_rect,
)
from ui.module_parameter_summary import (
    get_module_summary,
)

def paint_module_block(item, painter, option, widget=None):
    painter.setRenderHint(
        QPainter.RenderHint.Antialiasing
    )

    _draw_block_background(
        item,
        painter,
    )
    _draw_block_title(
        item,
        painter,
    )
    _draw_block_schematic(
        item,
        painter,
    )
    _draw_block_footer(
        item,
        painter,
    )
    _draw_block_ports(
        painter,
    )

def _draw_block_background(item, painter):
    if item.state == "warning":
        border_color = QColor("#E05252")
    else:
        border_color = QColor("#2F6FED")

    painter.setBrush(
        QBrush(QColor("#e2edff" if item.isSelected() else "#ffffff"))
    )
    painter.setPen(
        QPen(border_color, 4 if item.isSelected() else 2)
    )
    painter.drawRoundedRect(
        block_bounding_rect(),
        12,
        12,
    )

def _draw_block_title(item, painter):
    painter.setPen(
        QPen(QColor("#1F2A44"))
    )
    painter.setFont(
        QFont(
            "Microsoft YaHei",
            11,
            QFont.Weight.Bold,
        )
    )
    painter.drawText(
        QRectF(
            12,
            8,
            BLOCK_WIDTH - 24,
            26,
        ),
        Qt.AlignmentFlag.AlignCenter,
        f"{item.index+1:02}   {item.module.name}",
    )

def _draw_block_schematic(item, painter):
    if getattr(
        item,
        "parameter_card",
        None,
    ) is not None:
        schematic_height = BLOCK_HEIGHT - 56
    else:
        schematic_height = 70

    schematic_rect = QRectF(
        18,
        40,
        BLOCK_WIDTH - 36,
        schematic_height,
    )

    painter.setPen(
        QPen(QColor("#5A6473"), 1)
    )
    painter.setFont(
        QFont("Microsoft YaHei", 8)
    )

    module_type = (
        get_module_type_by_display_name(
            item.module.name
        )
    )

    from ui.diagram import draw, CUSTOM
    if module_type in CUSTOM:
        draw(painter,schematic_rect,module_type)
        return
    if not has_module_capability(
        module_type,
        "canvas_schematic",
    ):
        painter.drawText(
            schematic_rect,
            Qt.AlignmentFlag.AlignCenter,
            "Module",
        )
        return

    drawer = get_module_capability(
        module_type,
        "canvas_schematic",
    )

    if has_module_capability(
        module_type,
        "canvas_schematic_with_name",
    ):
        drawer(
            painter,
            schematic_rect,
            item.module.name,
        )
    else:
        drawer(
            painter,
            schematic_rect,
        )

def _draw_block_footer(item, painter):
    if getattr(
        item,
        "parameter_card",
        None,
    ) is not None:
        return

    _draw_default_block_footer(
        item,
        painter,
    )

def _draw_default_block_footer(item, painter):
    painter.setPen(
        QPen(QColor("#1F2A44"))
    )
    painter.setFont(
        QFont("Microsoft YaHei", 9)
    )

    param_text = get_module_summary(
        item.module,
    )

    painter.drawText(
        QRectF(
            12,
            118,
            BLOCK_WIDTH - 24,
            22,
        ),
        Qt.AlignmentFlag.AlignCenter,
        f"Parameters: {param_text}",
    )

    painter.setPen(
        QPen(QColor("#5A6473"))
    )

    painter.drawText(
        QRectF(
            12,
            140,
            BLOCK_WIDTH - 24,
            20,
        ),
        Qt.AlignmentFlag.AlignCenter,
        "Input channels: 1",
    )

    painter.drawText(
        QRectF(
            12,
            158,
            BLOCK_WIDTH - 24,
            20,
        ),
        Qt.AlignmentFlag.AlignCenter,
        "Output channels: 1",
    )

def _draw_block_ports(painter):
    painter.setBrush(
        QBrush(QColor("#2F6FED"))
    )
    painter.setPen(
        Qt.PenStyle.NoPen
    )

    painter.drawEllipse(
        -6,
        BLOCK_HEIGHT / 2 - 6,
        12,
        12,
    )
    painter.drawEllipse(
        BLOCK_WIDTH - 6,
        BLOCK_HEIGHT / 2 - 6,
        12,
        12,
    )