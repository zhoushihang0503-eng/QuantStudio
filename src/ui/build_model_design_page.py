from PySide6.QtCore import Qt, QCoreApplication
from PySide6.QtGui import QPainter
from PySide6.QtWidgets import (
    QGraphicsScene,
    QGraphicsView,
    QSplitter,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
)

from core.module_registry import (
    MODULE_REGISTRY,
)
from ui.update_model_canvas import (
    update_model_canvas,
)

CATEGORY_TITLES = {
    "input": "输入层",
    "core": "核心层",
    "activation": "激活函数",
    "normalization": "归一化",
    "regularization": "正则化",
    "pooling": "池化",
    "attention": "注意力",
    "output": "输出层",
    "loss": "损失函数",
}

def build_model_design_page(window):
    window.model_design_splitter = QSplitter(
        window.model_design_page
    )
    window.module_tree = QTreeWidget()
    window.module_tree.setHeaderHidden(True)

    _add_registry_modules(
        window.module_tree
    )

    window.module_tree.itemClicked.connect(
        window._on_module_item_clicked
    )

    window.model_canvas_scene = QGraphicsScene()
    from ui.studio import Canvas
    window.model_canvas = Canvas(
        window.model_canvas_scene
    )
    window.model_canvas.setObjectName(
        "model_canvas"
    )
    window.model_canvas.setRenderHint(
        QPainter.RenderHint.Antialiasing
    )

    update_model_canvas(window)

    window.model_design_splitter.addWidget(
        window.module_tree
    )
    window.model_design_splitter.addWidget(
        window.model_canvas
    )
    window.model_design_splitter.setStretchFactor(
        0,
        0,
    )
    window.model_design_splitter.setStretchFactor(
        1,
        1,
    )

    page_layout = QVBoxLayout(
        window.model_design_page
    )
    page_layout.addWidget(
        window.model_design_splitter
    )


def _add_registry_modules(module_tree):
    categories = []

    for definition in MODULE_REGISTRY.values():
        category = definition["category"]

        if category not in categories:
            categories.append(category)

    for category in categories:
        category_title = CATEGORY_TITLES.get(
            category,
            category,
        )

        category_title = QCoreApplication.translate(
            "MainWindow",
            category_title,
        )

        category_item = QTreeWidgetItem(
            [category_title]
        )

        module_tree.addTopLevelItem(
            category_item
        )

        for module_type, definition in (
            MODULE_REGISTRY.items()
        ):
            if (
                definition["category"]
                != category
            ):
                continue

            module_item = QTreeWidgetItem(
                [
                    definition[
                        "display_name"
                    ]
                ]
            )

            module_item.setFlags(
                Qt.ItemFlag.ItemIsEnabled
                | Qt.ItemFlag.ItemIsSelectable
            )

            module_item.setData(
                0,
                Qt.ItemDataRole.UserRole,
                module_type,
            )

            category_item.addChild(
                module_item
            )