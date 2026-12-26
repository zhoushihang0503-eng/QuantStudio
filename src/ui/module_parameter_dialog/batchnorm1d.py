from PySide6.QtWidgets import (
    QCheckBox,
    QDoubleSpinBox,
    QFormLayout,
    QLabel,
    QLineEdit,
)

from ui.module_parameter_dialog.base_dialog import (
    ModuleParameterDialog,
)

class BatchNorm1dParameterDialog(ModuleParameterDialog):
    def __init__(
        self,
        parent=None,
        params=None,
        previous_output_channels=None,
    ):
        super().__init__(
            "Configure BatchNorm1d Parameters",
            parent,
            params,
        )

        self.previous_output_channels = (
            previous_output_channels
        )

        self._build_fields()
        self._update_auto_channel_label()
        self._insert_fields_before_buttons()

        self.setMinimumWidth(420)

    def _build_fields(self):
        num_features = self.params.get(
            "num_features",
            "auto",
        )

        if num_features == "auto":
            num_features = "Auto-infer"

        self.num_features_input = QLineEdit(
            str(num_features)
        )
        self.num_features_input.setPlaceholderText(
            "Auto-infer or positive integer"
        )

        self.eps_input = QDoubleSpinBox(self)
        self.eps_input.setDecimals(6)
        self.eps_input.setRange(0.000001, 1.0)
        self.eps_input.setSingleStep(0.000001)
        self.eps_input.setValue(
            float(self.params.get("eps", 0.00001))
        )

        self.momentum_input = QDoubleSpinBox(self)
        self.momentum_input.setDecimals(4)
        self.momentum_input.setRange(0.0, 1.0)
        self.momentum_input.setSingleStep(0.01)
        self.momentum_input.setValue(
            float(self.params.get("momentum", 0.1))
        )

        self.affine_input = QCheckBox(
            "Enable learnable scale and bias"
        )
        self.affine_input.setChecked(
            bool(self.params.get("affine", True))
        )

        self.track_running_stats_input = QCheckBox(
            "Maintain running mean and variance"
        )
        self.track_running_stats_input.setChecked(
            bool(
                self.params.get(
                    "track_running_stats",
                    True,
                )
            )
        )

        self.form = QFormLayout()

        self.form.addRow(
            "num_features (feature channels)",
            self.num_features_input,
        )

        self.auto_channel_label = QLabel("")
        self.auto_channel_label.setStyleSheet(
            "color: #5A6473;"
        )

        self.form.addRow(
            "",
            self.auto_channel_label,
        )

        self.form.addRow(
            "eps",
            self.eps_input,
        )

        self.form.addRow(
            "momentum",
            self.momentum_input,
        )

        self.form.addRow(
            "affine",
            self.affine_input,
        )

        self.form.addRow(
            "track_running_stats",
            self.track_running_stats_input,
        )

    def _insert_fields_before_buttons(self):
        self.layout.insertLayout(
            1,
            self.form,
        )

    def get_parameters(self):
        return {
            "num_features": (
                self.num_features_input.text().strip()
            ),
            "eps": self.eps_input.value(),
            "momentum": self.momentum_input.value(),
            "affine": self.affine_input.isChecked(),
            "track_running_stats": (
                self.track_running_stats_input.isChecked()
            ),
        }

    def validate(
        self,
        previous_output_channels=None,
    ):
        try:
            self.get_typed_parameters(
                previous_output_channels
            )
        except ValueError as error:
            self.show_error(str(error))
            return False

        return True

    def get_typed_parameters(
        self,
        previous_output_channels=None,
    ):
        values = self.get_parameters()

        num_features = values["num_features"]

        if num_features in ("", "Auto-infer"):
            num_features = "auto"
        else:
            try:
                num_features = int(num_features)
            except ValueError as error:
                raise ValueError(
                    "num_features must be a positive integer "
                    "or set to Auto-infer"
                ) from error

            if num_features <= 0:
                raise ValueError(
                    "num_features must be a positive integer "
                    "or set to Auto-infer"
                )

        if previous_output_channels is not None:
            if (
                num_features != "auto"
                and num_features
                != previous_output_channels
            ):
                raise ValueError(
                    "num_features does not match the previous module's output channels: "
                    f"{num_features} != "
                    f"{previous_output_channels}"
                )

        return {
            "num_features": num_features,
            "eps": values["eps"],
            "momentum": values["momentum"],
            "affine": values["affine"],
            "track_running_stats": values[
                "track_running_stats"
            ],
        }

    def _update_auto_channel_label(self):
        previous = (
            self.previous_output_channels
        )

        if previous is None:
            self.auto_channel_label.setText(
                "Automatically match feature channels: unknown"
            )
        else:
            self.auto_channel_label.setText(
                f"Automatically match feature channels: {previous}"
            )