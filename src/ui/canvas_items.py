from PySide6.QtWidgets import QGraphicsItem
from PySide6.QtCore import Qt


from ui.module_parameter_editor import (
    edit_module,
)


from ui.canvas_block.canvas_block_geometry import (
    block_bounding_rect,
    input_port_scene_pos,
    output_port_scene_pos,
)
from ui.canvas_block.canvas_block_menu import show_context_menu
from ui.canvas_block.canvas_block_painter import paint_module_block


from functools import partial


from PySide6.QtCore import QTimer


from ui.module_parameter_card import (
    create_parameter_card,
)



class ModuleBlockItem(QGraphicsItem):
    def __init__(
        self,
        module,
        window=None,
        index=0,
        state="ok",
        parent=None,
    ):
        super().__init__(parent)
        self.module = module
        self.window = window
        self.index = index
        self.state = state
        self.setFlag(
            QGraphicsItem.GraphicsItemFlag.ItemIsSelectable,
            True,
        )
        self.parameter_card = (
            create_parameter_card(self)
        )



    def boundingRect(self):
        return block_bounding_rect()



    def visual_bounding_rect(self):
        return self.boundingRect().united(
            self.childrenBoundingRect()
        )



    def contextMenuEvent(self, event):
        show_context_menu(self, event)



    def mouseDoubleClickEvent(self, event):
        if (
            event.button()
            != Qt.MouseButton.LeftButton
        ):
            super().mouseDoubleClickEvent(event)
            return


        if self.window is None:
            super().mouseDoubleClickEvent(event)
            return


        event.accept()


        changed = edit_module(
            self.window,
            self.module,
        )


        if not changed:
            return


        window = self.window


        window.workflow_summary.setText(
            window.workflow.summary()
        )


        # 退出当前鼠标事件后再清空并重建画布。
        from ui.update_model_canvas import (
            update_model_canvas,
        )


        QTimer.singleShot(
            0,
            partial(
                update_model_canvas,
                window,
            ),
        )



    def input_port_scene_pos(self):
        return input_port_scene_pos(self)



    def output_port_scene_pos(self):
        return output_port_scene_pos(self)



    def paint(self, painter, option, widget=None):
        paint_module_block(
            self,
            painter,
            option,
            widget,
        )