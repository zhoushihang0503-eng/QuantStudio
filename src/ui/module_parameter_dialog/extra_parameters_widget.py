from PySide6.QtWidgets import (
    QComboBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)


class ExtraParametersWidget(QWidget):
    def __init__(
        self,
        parameters=None,
        allowed_names=None,
        parent=None,
    ):
        super().__init__(parent)


        self._allowed_names = (
            list(allowed_names or [])
        )


        self._rows = []


        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)


        layout.addWidget(
            QLabel("Extra parameters (framework defaults are used when unset)")
        )


        self.rows_layout = QVBoxLayout()
        layout.addLayout(self.rows_layout)


        add_button = QPushButton("+ Add parameter")
        add_button.clicked.connect(
            lambda checked=False: self.add_row()
        )
        layout.addWidget(add_button)


        for parameter in parameters or []:
            self.add_row(
                parameter.get("name", ""),
                parameter.get("value", ""),
            )


    def add_row(self, name="", value=""):
        row_widget = QWidget(self)
        row_layout = QHBoxLayout(row_widget)
        row_layout.setContentsMargins(0, 0, 0, 0)


        name_input = QComboBox()
        name_input.setEditable(False)
        name_input.setInsertPolicy(
            QComboBox.InsertPolicy.NoInsert
        )


        name_input.addItems(
            self._allowed_names
        )


        if name:
            if name not in self._allowed_names:
                name_input.addItem(name)

            name_input.setCurrentText(name)


        value_input = QLineEdit(str(value))
        value_input.setPlaceholderText(
            "Parameter value, e.g. 2"
        )


        delete_button = QPushButton("Delete")


        row = (
            row_widget,
            name_input,
            value_input,
        )


        delete_button.clicked.connect(
            lambda checked=False: self._remove_row(row)
        )


        row_layout.addWidget(name_input)
        row_layout.addWidget(value_input)
        row_layout.addWidget(delete_button)


        self._rows.append(row)
        self.rows_layout.addWidget(row_widget)


    def _remove_row(self, row):
        self._rows.remove(row)


        row_widget = row[0]
        self.rows_layout.removeWidget(row_widget)
        row_widget.deleteLater()


    def get_rows(self):
        return [
            {
                "name": name_input.currentText().strip(),
                "value": value_input.text().strip(),
            }
            for _, name_input, value_input
            in self._rows
        ]