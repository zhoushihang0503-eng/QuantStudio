from PySide6.QtWidgets import QCheckBox, QFormLayout, QLineEdit
from ui.module_parameter_dialog.base_dialog import ModuleParameterDialog


class MaxPool1dParameterDialog(ModuleParameterDialog):
    def __init__(self, parent=None, params=None, previous_output_channels=None):
        super().__init__("Configure MaxPool1d Parameters", parent, params)
        self.previous_output_channels = previous_output_channels
        self._build_fields()
        self.layout.insertLayout(1, self.form)
        self.setMinimumWidth(520)

    def _get_boolean_parameter(self, name, default=False):
        value = self.params.get(name, default)
        if isinstance(value, str):
            text = value.strip().lower()
            if text == "true":
                return True
            if text == "false":
                return False
        return bool(value)

    def _build_fields(self):
        self.kernel_size_input = QLineEdit(
            str(self.params.get("kernel_size", 2))
        )
        stride = self.params.get("stride", None)
        self.stride_input = QLineEdit(
            "None" if stride is None else str(stride)
        )
        self.stride_input.setPlaceholderText(
            "None or positive integer"
        )
        self.stride_input.setToolTip(
            "Leave empty or enter None to use kernel_size"
        )
        self.padding_input = QLineEdit(
            str(self.params.get("padding", 0))
        )
        self.padding_input.setToolTip(
            "Non-negative integer, at most kernel_size // 2"
        )
        self.dilation_input = QLineEdit(
            str(self.params.get("dilation", 1))
        )
        self.return_indices_check = QCheckBox(
            "Return maximum-value indices"
        )
        self.return_indices_check.setChecked(
            self._get_boolean_parameter("return_indices")
        )
        self.return_indices_check.setToolTip(
            "Returns both values and indices; runtime routing must "
            "handle the two outputs"
        )
        self.ceil_mode_check = QCheckBox(
            "Use ceil when calculating output length"
        )
        self.ceil_mode_check.setChecked(
            self._get_boolean_parameter("ceil_mode")
        )
        self.form = QFormLayout()
        self.form.addRow("kernel_size", self.kernel_size_input)
        self.form.addRow("stride", self.stride_input)
        self.form.addRow("padding", self.padding_input)
        self.form.addRow("dilation", self.dilation_input)
        self.form.addRow("return_indices", self.return_indices_check)
        self.form.addRow("ceil_mode", self.ceil_mode_check)

    @staticmethod
    def _parse_integer(name, text, minimum=1):
        try:
            value = int(text)
        except ValueError:
            requirement = (
                "a positive integer"
                if minimum == 1
                else "a non-negative integer"
            )
            raise ValueError(
                f"{name} must be {requirement}"
            ) from None
        if value < minimum:
            requirement = (
                "a positive integer"
                if minimum == 1
                else "a non-negative integer"
            )
            raise ValueError(
                f"{name} must be {requirement}"
            )
        return value

    def get_parameters(self):
        return {
            "kernel_size": self.kernel_size_input.text().strip(),
            "stride": self.stride_input.text().strip(),
            "padding": self.padding_input.text().strip(),
            "dilation": self.dilation_input.text().strip(),
            "return_indices": self.return_indices_check.isChecked(),
            "ceil_mode": self.ceil_mode_check.isChecked(),
        }

    def get_typed_parameters(self, previous_output_channels=None):
        values = self.get_parameters()
        kernel_size = self._parse_integer(
            "kernel_size", values["kernel_size"]
        )
        stride_text = values["stride"].lower()
        if stride_text in {"", "none"}:
            stride = None
        else:
            stride = self._parse_integer("stride", stride_text)
        padding = self._parse_integer(
            "padding", values["padding"], minimum=0
        )
        dilation = self._parse_integer(
            "dilation", values["dilation"]
        )
        if padding > kernel_size // 2:
            raise ValueError(
                "padding must not exceed kernel_size // 2"
            )
        return {
            "kernel_size": kernel_size,
            "stride": stride,
            "padding": padding,
            "dilation": dilation,
            "return_indices": values["return_indices"],
            "ceil_mode": values["ceil_mode"],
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