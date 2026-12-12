from PySide6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QLabel,
    QVBoxLayout,
)



class ModuleParameterDialog(QDialog):
    def __init__(
        self,
        title,
        parent=None,
        params=None,
    ):
        super().__init__(parent)


        self.setWindowTitle(title)


        self.params = params or {}


        self.message_label = QLabel("")
        self.message_label.setWordWrap(True)


        self.buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok
            | QDialogButtonBox.StandardButton.Cancel
        )


        self.buttons.accepted.connect(
            self.accept
        )


        self.buttons.rejected.connect(
            self.reject
        )


        self.layout = QVBoxLayout(self)
        self.layout.addWidget(
            self.message_label
        )
        self.layout.addWidget(self.buttons)


    def accept(self):
        if not self.validate():
            return

        super().accept()


    def show_error(self, message):
        self.message_label.setText(message)
        self.message_label.setStyleSheet(
            "color: #E05252;"
        )


    def show_message(self, message):
        self.message_label.setText(message)
        self.message_label.setStyleSheet("")