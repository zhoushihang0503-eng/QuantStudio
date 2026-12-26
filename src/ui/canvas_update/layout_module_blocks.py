from ui.canvas_block.canvas_block_geometry import (
    BLOCK_WIDTH,
)
from ui.canvas_update.constants import (
    BLOCKS_PER_ROW,
    HORIZONTAL_GAP,
    MARGIN,
    VERTICAL_GAP,
)


def layout_module_blocks(blocks):
    row_y = 70

    for row_start in range(
        0,
        len(blocks),
        BLOCKS_PER_ROW,
    ):
        row_blocks = blocks[
            row_start:
            row_start + BLOCKS_PER_ROW
        ]

        row_height = max(
            block.visual_bounding_rect().bottom()
            for block in row_blocks
        )

        row_bottom = row_y + row_height

        for column, block in enumerate(
            row_blocks
        ):
            x = MARGIN + column * (
                BLOCK_WIDTH + HORIZONTAL_GAP
            )

            block.setPos(x, row_y)

            block.connection_corridor_y = (
                row_bottom + VERTICAL_GAP / 2
            )

        row_y = row_bottom + VERTICAL_GAP