from PySide6.QtWidgets import QFormLayout, QLabel, QLineEdit
from ui.module_parameter_dialog.base_dialog import ModuleParameterDialog


class AdaptiveAvgPool1dParameterDialog(ModuleParameterDialog):
    def __init__(self, parent=None, params=None, previous_output_channels=None):
        super().__init__(
            "Configure AdaptiveAvgPool1d Parameters",
            parent,
            params,
        )
        self.previous_output_channels = previous_output_channels
        self._build_fields()
        self.layout.insertLayout(1, self.form)
        self.setMinimumWidth(500)

    def _build_fields(self):
        self.output_size_input = QLineEdit(
            str(self.params.get("output_size", 1))
        )
        self.output_size_input.setPlaceholderText(
            "Positive integer"
        )
        self.output_size_input.setToolTip(
            "Target output sequence length; 1 averages the entire sequence"
        )
        self.description_label = QLabel(
            "Channels remain unchanged. "
            "The output sequence length is set to output_size."
        )
        self.description_label.setWordWrap(True)
        self.description_label.setStyleSheet("color: #5A6473;")
        self.form = QFormLayout()
        self.form.addRow(
            "output_size (output length)",
            self.output_size_input,
        )
        self.form.addRow("", self.description_label)

    def get_parameters(self):
        return {
            "output_size": self.output_size_input.text().strip(),
        }

    def get_typed_parameters(self, previous_output_channels=None):
        values = self.get_parameters()
        try:
            output_size = int(values["output_size"])
        except ValueError:
            raise ValueError(
                "output_size must be a positive integer"
            ) from None
        if output_size <= 0:
            raise ValueError(
                "output_size must be a positive integer"
            )
        return {"output_size": output_size}

    def validate(self, previous_output_channels=None):
        try:
            self.get_typed_parameters(previous_output_channels)
        except ValueError as error:
            self.show_error(str(error))
            return False
        self.show_message("")
        return True

    def accept(self):
        if self.validate():
            super().accept()