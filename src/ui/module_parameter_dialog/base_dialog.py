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


        self.params = params if params is not None else {}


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


    def showEvent(self,event):
        super().showEvent(event)
        window=self.parentWidget()
        if getattr(self,'linked',False) or not hasattr(window,'studio'):return
        module=next((m for m in window.workflow.modules if m.params is self.params),None)
        if module is None or module.name=="Input":return
        self.linked=True
        from ui.autofill import install,KEYS
        install(self,window,module,self.layout,{k:getattr(self,k+'_input',None) for k in KEYS})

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