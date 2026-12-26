import math
from PySide6.QtWidgets import QCheckBox, QFormLayout, QLabel, QLineEdit
from ui.module_parameter_dialog.base_dialog import ModuleParameterDialog

AUTO_VALUES = {"", "auto", "auto-infer", "automatic"}


class BatchNorm2dParameterDialog(ModuleParameterDialog):
    def __init__(self, parent=None, params=None, previous_output_channels=None):
        super().__init__("Configure BatchNorm2d Parameters", parent, params)
        self.previous_output_channels = previous_output_channels
        self._build_fields()
        self._update_auto_channel_label()
        self.layout.insertLayout(1, self.form)
        self.setMinimumWidth(520)

    def _get_boolean_parameter(self, name, default=True):
        value = self.params.get(name, default)
        for row in self.params.get("extra_params", []) or []:
            if str(row.get("name", "")).strip() == name:
                value = row.get("value", default)
        if isinstance(value, str):
            text = value.strip().lower()
            if text == "true":
                return True
            if text == "false":
                return False
        return bool(value)

    def _build_fields(self):
        num_features = str(
            self.params.get("num_features", "auto")
        ).strip()
        if num_features.lower() in AUTO_VALUES:
            num_features = "Auto-infer"
        self.num_features_input = QLineEdit(num_features)
        self.num_features_input.setPlaceholderText(
            "Auto-infer or positive integer"
        )
        self.num_features_input.setToolTip(
            "Leave empty to automatically match the input channels"
        )
        self.eps_input = QLineEdit(
            str(self.params.get("eps", 1e-5))
        )
        self.eps_input.setToolTip(
            "Enter a finite positive number; default: 1e-5"
        )
        self.momentum_input = QLineEdit(
            str(self.params.get("momentum", 0.1))
        )
        self.momentum_input.setToolTip(
            "Enter a number between 0 and 1, or None"
        )
        self.affine_check = QCheckBox(
            "Enable learnable affine parameters"
        )
        self.affine_check.setChecked(
            self._get_boolean_parameter("affine")
        )
        self.track_running_stats_check = QCheckBox(
            "Track running statistics"
        )
        self.track_running_stats_check.setChecked(
            self._get_boolean_parameter("track_running_stats")
        )
        self.auto_channel_label = QLabel("")
        self.auto_channel_label.setStyleSheet("color: #5A6473;")
        self.form = QFormLayout()
        self.form.addRow(
            "num_features (input channels)",
            self.num_features_input,
        )
        self.form.addRow("", self.auto_channel_label)
        self.form.addRow("eps", self.eps_input)
        self.form.addRow("momentum", self.momentum_input)
        self.form.addRow("affine", self.affine_check)
        self.form.addRow(
            "track_running_stats",
            self.track_running_stats_check,
        )

    def get_parameters(self):
        return {
            "num_features": self.num_features_input.text().strip(),
            "eps": self.eps_input.text().strip(),
            "momentum": self.momentum_input.text().strip(),
            "affine": self.affine_check.isChecked(),
            "track_running_stats": self.track_running_stats_check.isChecked(),
        }

    def get_typed_parameters(self, previous_output_channels=None):
        if previous_output_channels is None:
            previous_output_channels = self.previous_output_channels
        values = self.get_parameters()
        num_features_text = values["num_features"].lower()
        if num_features_text in AUTO_VALUES:
            num_features = "auto"
        else:
            try:
                num_features = int(num_features_text)
            except ValueError:
                raise ValueError(
                    "num_features must be empty, Auto-infer, "
                    "or a positive integer"
                ) from None
            if num_features <= 0:
                raise ValueError(
                    "num_features must be a positive integer"
                )
        if (
            num_features != "auto"
            and previous_output_channels is not None
            and num_features != previous_output_channels
        ):
            raise ValueError(
                "num_features must match the input channels "
                f"({previous_output_channels})"
            )
        try:
            eps = float(values["eps"])
        except ValueError:
            raise ValueError(
                "eps must be a finite positive number"
            ) from None
        if not math.isfinite(eps) or eps <= 0:
            raise ValueError(
                "eps must be a finite positive number"
            )
        momentum_text = values["momentum"].lower()
        if momentum_text == "none":
            momentum = None
        else:
            try:
                momentum = float(momentum_text)
            except ValueError:
                raise ValueError(
                    "momentum must be None or a number between 0 and 1"
                ) from None
            if not math.isfinite(momentum) or not 0 <= momentum <= 1:
                raise ValueError(
                    "momentum must be None or a number between 0 and 1"
                )
        return {
            "num_features": num_features,
            "eps": eps,
            "momentum": momentum,
            "affine": values["affine"],
            "track_running_stats": values["track_running_stats"],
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

    def _update_auto_channel_label(self):
        previous = self.previous_output_channels
        if previous is None:
            self.auto_channel_label.setText(
                "Automatically match input channels: unknown"
            )
        else:
            self.auto_channel_label.setText(
                f"Automatically match input channels: {previous}"
            )