from PySide6.QtCore import Qt
from PySide6.QtGui import (
    QBrush,
    QColor,
    QFont,
    QPen,
    QTextOption,
)
from PySide6.QtWidgets import (
    QGraphicsItem,
    QGraphicsRectItem,
    QGraphicsTextItem,
)


from ui.canvas_block.canvas_block_geometry import (
    BLOCK_HEIGHT,
    BLOCK_WIDTH,
)
from ui.module_parameter_summary import (
    get_module_summary,
)



CARD_GAP = 10
CARD_PADDING = 10



class ParameterCardItem(QGraphicsRectItem):
    def __init__(self, block):
        super().__init__(block)


        self.setFlag(
            QGraphicsItem.GraphicsItemFlag.ItemIsSelectable,
            True,
        )


        self.setPen(
            QPen(QColor("#CBD5E1"), 1)
        )
        self.setBrush(
            QBrush(QColor("#FFFFFF"))
        )


        self.text_item = QGraphicsTextItem(self)
        self.text_item.setAcceptedMouseButtons(
            Qt.MouseButton.NoButton
        )


        self.text_item.setDefaultTextColor(
            QColor("#1F2A44")
        )
        self.text_item.setFont(
            QFont("Microsoft YaHei", 9)
        )


        document = self.text_item.document()
        document.setDocumentMargin(0)


        option = document.defaultTextOption()
        option.setWrapMode(
            QTextOption.WrapMode.WrapAtWordBoundaryOrAnywhere
        )
        document.setDefaultTextOption(option)


        self.text_item.setTextWidth(
            BLOCK_WIDTH - CARD_PADDING * 2
        )


        summary = get_module_summary(
            block.module
        )


        self.text_item.setPlainText(
            summary
        )
        self.text_item.setPos(
            CARD_PADDING,
            CARD_PADDING,
        )


        height = (
            self.text_item.boundingRect().height()
            + CARD_PADDING * 2
        )


        self.setRect(
            0,
            0,
            BLOCK_WIDTH,
            height,
        )
        self.setPos(
            0,
            BLOCK_HEIGHT + CARD_GAP,
        )


    def mouseDoubleClickEvent(self, event):
        self.parentItem().mouseDoubleClickEvent(
            event
        )


    def set_summary(self, text):
        self.text_item.setPlainText(text)


        height = (
            self.text_item.boundingRect().height()
            + CARD_PADDING * 2
        )


        self.setRect(
            0,
            0,
            BLOCK_WIDTH,
            height,
        )