from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QListWidget,
    QListWidgetItem,
    QVBoxLayout,
)



from core.module_registry import (
    MODULE_REGISTRY,
)



CATEGORY_TITLES = {
    "input": "输入层",
    "core": "核心层",
    "activation": "激活函数",
    "normalization": "归一化",
    "regularization": "正则化",
    "pooling": "池化",
    "attention": "注意力",
}




class ModuleSelectionDialog(QDialog):
    def __init__(
        self,
        parent=None,
        title="选择模块",
    ):
        super().__init__(parent)


        self.setWindowTitle(title)
        self.resize(360, 520)


        self.module_list = QListWidget(self)


        self._add_registry_modules()


        if self.module_list.count() > 0:
            self.module_list.setCurrentRow(0)


        self.module_list.itemDoubleClicked.connect(
            self.accept
        )


        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok
            | QDialogButtonBox.StandardButton.Cancel
        )


        buttons.accepted.connect(
            self.accept
        )
        buttons.rejected.connect(
            self.reject
        )


        layout = QVBoxLayout(self)
        layout.addWidget(
            self.module_list
        )
        layout.addWidget(buttons)



    def _add_registry_modules(self):
        categories = []


        for module_type, definition in (
            MODULE_REGISTRY.items()
        ):
            category = definition["category"]


            if category not in categories:
                categories.append(category)


        for category in categories:
            category_title = (
                CATEGORY_TITLES.get(
                    category,
                    category,
                )
            )


            category_item = QListWidgetItem(
                category_title
            )


            category_item.setFlags(
                Qt.ItemFlag.NoItemFlags
            )


            self.module_list.addItem(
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


                module_item = QListWidgetItem(
                    definition[
                        "display_name"
                    ]
                )


                module_item.setData(
                    Qt.ItemDataRole.UserRole,
                    module_type,
                )


                self.module_list.addItem(
                    module_item
                )



    def selected_module(self):
        item = self.module_list.currentItem()


        if item is None:
            return None


        module_type = item.data(
            Qt.ItemDataRole.UserRole
        )


        if module_type is None:
            return None


        definition = MODULE_REGISTRY[
            module_type
        ]


        return definition["display_name"]