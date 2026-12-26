from PySide6.QtWidgets import (
    QCheckBox,
    QFormLayout,
    QLineEdit,
    QLabel,
)

from ui.module_parameter_dialog.base_dialog import (
    ModuleParameterDialog,
)

class LinearParameterDialog(ModuleParameterDialog):
    def __init__(
        self,
        parent=None,
        params=None,
        previous_output_channels=None,
    ):
        super().__init__(
            "Configure Linear Parameters",
            parent,
            params,
        )

        self.previous_output_channels = (
            previous_output_channels
        )

        self._build_fields()
        self._update_auto_channel_label()
        self._insert_fields_before_buttons()

    def _build_fields(self):
        in_features = self.params.get(
            "in_features",
            "auto",
        )

        if in_features == "auto":
            in_features = "Auto-infer"

        self.in_features_input = QLineEdit(
            str(in_features)
        )
        self.in_features_input.setPlaceholderText(
            "Auto-infer or positive integer"
        )

        self.out_features_input = QLineEdit(
            str(
                self.params.get(
                    "out_features",
                    self.parentWidget().studio.size.value() if hasattr(self.parentWidget(),"studio") else 3,
                )
            )
        )

        self.bias_checkbox = QCheckBox(
            "Use bias"
        )

        self.bias_checkbox.setChecked(
            self.params.get(
                "bias",
                True,
            )
        )

        self.form = QFormLayout()

        self.form.addRow(
            "in_features (input features)",
            self.in_features_input,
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
            "out_features (output features)",
            self.out_features_input,
        )

        self.form.addRow(
            "",
            self.bias_checkbox,
        )

    def _insert_fields_before_buttons(self):
        self.layout.insertLayout(
            1,
            self.form,
        )

    def _update_auto_channel_label(self):
        previous = (
            self.previous_output_channels
        )

        if previous is None:
            self.auto_channel_label.setText(
                "Automatically match input features: unknown"
            )
        else:
            self.auto_channel_label.setText(
                f"Automatically match input features: {previous}"
            )

    def get_parameters(self):
        return {
            "in_features": (
                self.in_features_input.text().strip()
            ),
            "out_features": (
                self.out_features_input.text().strip()
            ),
            "bias":
                self.bias_checkbox.isChecked(),
        }

    def get_typed_parameters(
        self,
        previous_output_channels=None,
    ):
        values = self.get_parameters()

        in_features = values[
            "in_features"
        ].strip()

        if in_features in (
            "",
            "Auto-infer",
            "auto",
        ):
            in_features = "auto"
        else:
            in_features = int(in_features)

            if in_features <= 0:
                raise ValueError(
                    "Input features must be a positive integer"
                )

        out_features = int(
            values["out_features"]
        )

        if out_features <= 0:
            raise ValueError(
                "Output features must be a positive integer"
            )

        return {
            "in_features": in_features,
            "out_features": out_features,
            "bias":
                self.bias_checkbox.isChecked(),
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