from PySide6.QtWidgets import (
    QComboBox,
    QFormLayout,
    QLabel,
    QLineEdit,
)

from ui.module_parameter_dialog.base_dialog import (
    ModuleParameterDialog,
)
from ui.module_parameter_dialog.lstm_validation import (
    AUTO_VALUES,
    validate_lstm_parameters,
)
from ui.module_parameter_dialog.extra_parameters_widget import (
    ExtraParametersWidget,
)
from ui.module_parameter_dialog.lstm_extra_parameters import (
    PARSERS,
    parse_extra_parameters,
)


class LSTMParameterDialog(ModuleParameterDialog):
    def __init__(
        self,
        parent=None,
        params=None,
        previous_output_channels=None,
    ):
        super().__init__(
            "Configure LSTM Parameters",
            parent,
            params,
        )

        self.previous_output_channels = (
            previous_output_channels
        )

        self._build_fields()
        self._update_auto_feature_label()
        self._insert_fields_before_buttons()

        self.extra_parameters = (
            ExtraParametersWidget(
                parameters=self.params.get(
                    "extra_params",
                    [],
                ),
                allowed_names=list(PARSERS.keys()),
                parent=self,
            )
        )

        self.layout.insertWidget(
            2,
            self.extra_parameters,
        )

        self.setMinimumWidth(520)

    def _build_fields(self):
        input_size = self.params.get(
            "input_size",
            "auto",
        )

        if input_size == "auto":
            input_size = "Auto-infer"

        self.input_size_input = QLineEdit(
            str(input_size)
        )
        self.input_size_input.setPlaceholderText(
            "Auto-infer or positive integer"
        )

        self.hidden_size_input = QLineEdit(
            str(
                self.params.get(
                    "hidden_size",
                    64,
                )
            )
        )

        self.num_layers_input = QLineEdit(
            str(
                self.params.get(
                    "num_layers",
                    1,
                )
            )
        )

        self.dropout_input = QLineEdit(
            str(
                self.params.get(
                    "dropout",
                    0.0,
                )
            )
        )

        self.bidirectional_input = QComboBox()
        self.bidirectional_input.setEditable(False)
        self.bidirectional_input.addItems(
            ["False", "True"]
        )
        self.bidirectional_input.setCurrentText(
            str(
                self.params.get(
                    "bidirectional",
                    False,
                )
            )
        )

        self.form = QFormLayout()

        self.form.addRow(
            "input_size (features per timestep)",
            self.input_size_input,
        )

        self.auto_feature_label = QLabel("")
        self.auto_feature_label.setStyleSheet(
            "color: #5A6473;"
        )

        self.form.addRow(
            "",
            self.auto_feature_label,
        )

        self.form.addRow(
            "hidden_size (hidden features)",
            self.hidden_size_input,
        )

        self.form.addRow(
            "num_layers (LSTM layers)",
            self.num_layers_input,
        )

        self.form.addRow(
            "dropout (between layers)",
            self.dropout_input,
        )

        self.form.addRow(
            "bidirectional",
            self.bidirectional_input,
        )

    def _insert_fields_before_buttons(self):
        self.layout.insertLayout(
            1,
            self.form,
        )

    def get_parameters(self):
        return {
            "input_size": (
                self.input_size_input.text().strip()
            ),
            "hidden_size": (
                self.hidden_size_input.text().strip()
            ),
            "num_layers": (
                self.num_layers_input.text().strip()
            ),
            "dropout": (
                self.dropout_input.text().strip()
            ),
            "bidirectional": (
                self.bidirectional_input.currentText()
            ),
        }

    def validate(
        self,
        previous_output_channels=None,
    ):
        if previous_output_channels is None:
            previous_output_channels = (
                self.previous_output_channels
            )
        if not validate_lstm_parameters(
            self,
            previous_output_channels,
        ):
            return False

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
        """Call validate() first, then read the converted parameters."""
        values = self.get_parameters()

        input_size = values[
            "input_size"
        ].strip()

        if input_size in AUTO_VALUES:
            input_size = "auto"
        else:
            input_size = int(input_size)

        parameters = {
            "input_size": input_size,
            "hidden_size": int(
                values["hidden_size"]
            ),
            "num_layers": int(
                values["num_layers"]
            ),
            "dropout": float(
                values["dropout"]
            ),
            "bidirectional": (
                values["bidirectional"]
                == "True"
            ),
        }

        parameters["extra_params"] = (
            parse_extra_parameters(
                self.extra_parameters.get_rows(),
                parameters,
                previous_output_channels,
            )
        )

        return parameters

    def _update_auto_feature_label(self):
        previous = (
            self.previous_output_channels
        )

        if previous is None:
            self.auto_feature_label.setText(
                "Automatically match input features: unknown"
            )
        else:
            self.auto_feature_label.setText(
                f"Automatically match input features: {previous}"
            )