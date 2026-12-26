import ast
from PySide6.QtWidgets import QCheckBox, QFormLayout, QLineEdit
from ui.module_parameter_dialog.base_dialog import ModuleParameterDialog


class MaxPool2dParameterDialog(ModuleParameterDialog):
    def __init__(self, parent=None, params=None, previous_output_channels=None):
        super().__init__("Configure MaxPool2d Parameters", parent, params)
        self.previous_output_channels = previous_output_channels
        self._build_fields()
        self.layout.insertLayout(1, self.form)
        self.setMinimumWidth(540)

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
        self.padding_input = QLineEdit(
            str(self.params.get("padding", 0))
        )
        self.dilation_input = QLineEdit(
            str(self.params.get("dilation", 1))
        )
        self.kernel_size_input.setToolTip(
            "Positive integer or pair (height, width), e.g. 2 or (2, 3)"
        )
        self.stride_input.setPlaceholderText(
            "None, positive integer, or (height, width)"
        )
        self.stride_input.setToolTip(
            "Leave empty or enter None to use kernel_size"
        )
        self.padding_input.setToolTip(
            "Non-negative integer or pair; each value must not exceed "
            "the corresponding kernel_size // 2"
        )
        self.dilation_input.setToolTip(
            "Positive integer or pair (height, width)"
        )
        self.return_indices_check = QCheckBox(
            "Return maximum-value indices"
        )
        self.return_indices_check.setChecked(
            self._get_boolean_parameter("return_indices")
        )
        self.return_indices_check.setToolTip(
            "Returns values and indices; runtime routing must handle "
            "the two outputs"
        )
        self.ceil_mode_check = QCheckBox(
            "Use ceil when calculating output size"
        )
        self.ceil_mode_check.setChecked(
            self._get_boolean_parameter("ceil_mode")
        )
        self.form = QFormLayout()
        self.form.addRow("kernel_size (H, W)", self.kernel_size_input)
        self.form.addRow("stride (H, W)", self.stride_input)
        self.form.addRow("padding (H, W)", self.padding_input)
        self.form.addRow("dilation (H, W)", self.dilation_input)
        self.form.addRow("return_indices", self.return_indices_check)
        self.form.addRow("ceil_mode", self.ceil_mode_check)

    @staticmethod
    def _parse_spatial_parameter(name, text, minimum=1, allow_none=False):
        text = text.strip()
        if allow_none and text.lower() in {"", "none"}:
            return None
        try:
            value = ast.literal_eval(text)
        except (ValueError, SyntaxError):
            raise ValueError(
                f"{name} must be an integer or a pair of integers"
            ) from None
        if type(value) is int:
            items = (value,)
            result = value
        elif isinstance(value, (tuple, list)) and len(value) == 2:
            items = tuple(value)
            result = items
        else:
            raise ValueError(
                f"{name} must be an integer or a pair of integers"
            )
        if any(type(item) is not int for item in items):
            raise ValueError(
                f"{name} must contain integers only"
            )
        if any(item < minimum for item in items):
            requirement = "positive" if minimum == 1 else "non-negative"
            raise ValueError(
                f"{name} must contain {requirement} integers"
            )
        return result

    @staticmethod
    def _as_pair(value):
        return (value, value) if isinstance(value, int) else value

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
        kernel_size = self._parse_spatial_parameter(
            "kernel_size", values["kernel_size"]
        )
        stride = self._parse_spatial_parameter(
            "stride", values["stride"], allow_none=True
        )
        padding = self._parse_spatial_parameter(
            "padding", values["padding"], minimum=0
        )
        dilation = self._parse_spatial_parameter(
            "dilation", values["dilation"]
        )
        kernel_pair = self._as_pair(kernel_size)
        padding_pair = self._as_pair(padding)
        if any(
            pad > kernel // 2
            for pad, kernel in zip(padding_pair, kernel_pair)
        ):
            raise ValueError(
                "Each padding value must not exceed "
                "the corresponding kernel_size // 2"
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