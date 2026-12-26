import ast
from PySide6.QtWidgets import QFormLayout, QLabel, QLineEdit
from ui.module_parameter_dialog.base_dialog import ModuleParameterDialog


class AdaptiveAvgPool2dParameterDialog(ModuleParameterDialog):
    def __init__(self, parent=None, params=None, previous_output_channels=None):
        super().__init__(
            "Configure AdaptiveAvgPool2d Parameters",
            parent,
            params,
        )
        self.previous_output_channels = previous_output_channels
        self._build_fields()
        self.layout.insertLayout(1, self.form)
        self.setMinimumWidth(540)

    def _build_fields(self):
        self.output_size_input = QLineEdit(
            str(self.params.get("output_size", 1))
        )
        self.output_size_input.setPlaceholderText(
            "Positive integer or (H, W)"
        )
        self.output_size_input.setToolTip(
            "Examples: 1, (3, 5), (None, 5), (3, None), (None, None). "
            "None inside a pair preserves the corresponding input size."
        )
        self.description_label = QLabel(
            "Channels remain unchanged. Enter a positive integer "
            "for a square output, or (H, W) for separate dimensions. "
            "Use None inside the pair to preserve an input dimension."
        )
        self.description_label.setWordWrap(True)
        self.description_label.setStyleSheet("color: #5A6473;")
        self.form = QFormLayout()
        self.form.addRow(
            "output_size (H, W)",
            self.output_size_input,
        )
        self.form.addRow("", self.description_label)

    @staticmethod
    def _parse_output_size(text):
        try:
            value = ast.literal_eval(text.strip())
        except (ValueError, SyntaxError):
            raise ValueError(
                "output_size must be a positive integer or a pair "
                "(H, W); each dimension may be a positive integer or None"
            ) from None
        if type(value) is int:
            if value <= 0:
                raise ValueError(
                    "output_size must be a positive integer"
                )
            return value
        if not isinstance(value, (tuple, list)) or len(value) != 2:
            raise ValueError(
                "output_size must be a positive integer or a pair (H, W)"
            )
        for item in value:
            if item is not None and (
                type(item) is not int or item <= 0
            ):
                raise ValueError(
                    "Each output_size dimension must be "
                    "a positive integer or None"
                )
        return tuple(value)

    def get_parameters(self):
        return {
            "output_size": self.output_size_input.text().strip(),
        }

    def get_typed_parameters(self, previous_output_channels=None):
        values = self.get_parameters()
        return {
            "output_size": self._parse_output_size(values["output_size"]),
        }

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