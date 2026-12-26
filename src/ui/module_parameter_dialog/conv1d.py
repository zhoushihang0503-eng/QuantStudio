from PySide6.QtWidgets import (
    QComboBox,
    QFormLayout,
    QLabel,
    QLineEdit,
)

from ui.module_parameter_dialog.base_dialog import (
    ModuleParameterDialog,
)
from ui.module_parameter_dialog.conv1d_validation import (
    AUTO_VALUES,
    parse_padding,
    validate_conv1d_parameters,
)
from ui.module_parameter_dialog.extra_parameters_widget import (
    ExtraParametersWidget,
)
from ui.module_parameter_dialog.conv1d_extra_parameters import (
    PARSERS,
    parse_extra_parameters,
)

class Conv1dParameterDialog(ModuleParameterDialog):
    def __init__(
        self,
        parent=None,
        params=None,
        previous_output_channels=None,
    ):
        super().__init__(
            "Configure Conv1d Parameters",
            parent,
            params,
        )

        self.previous_output_channels = (
            previous_output_channels
        )

        self._build_fields()
        self._update_auto_channel_label()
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
        in_channels = self.params.get(
            "in_channels",
            "auto",
        )

        if in_channels == "auto":
            in_channels = "Auto-infer"

        self.in_channels_input = QLineEdit(
            str(in_channels)
        )
        self.in_channels_input.setPlaceholderText(
            "Auto-infer or positive integer"
        )

        self.out_channels_input = QLineEdit(
            str(
                self.params.get(
                    "out_channels",
                    32,
                )
            )
        )

        self.kernel_size_input = QLineEdit(
            str(
                self.params.get(
                    "kernel_size",
                    3,
                )
            )
        )

        self.stride_input = QLineEdit(
            str(
                self.params.get(
                    "stride",
                    1,
                )
            )
        )

        self.padding_input = QComboBox()
        self.padding_input.setEditable(True)
        self.padding_input.setInsertPolicy(
            QComboBox.InsertPolicy.NoInsert
        )

        self.padding_input.addItems(
            ["same", "valid", "0", "1", "2"]
        )

        self.padding_input.setCurrentText(
            str(
                self.params.get(
                    "padding",
                    "same",
                )
            )
        )

        self.padding_input.setToolTip(
            "Enter a non-negative integer, or select same / valid; "
            "same only supports stride=1"
        )

        self.form = QFormLayout()

        self.form.addRow(
            "in_channels (input channels)",
            self.in_channels_input,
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
            "out_channels (output channels)",
            self.out_channels_input,
        )

        self.form.addRow(
            "kernel_size (kernel size)",
            self.kernel_size_input,
        )

        self.form.addRow(
            "stride (stride)",
            self.stride_input,
        )

        self.form.addRow(
            "padding (padding)",
            self.padding_input,
        )

    def _insert_fields_before_buttons(self):
        self.layout.insertLayout(
            1,
            self.form,
        )

    def get_parameters(self):
        return {
            "in_channels": (
                self.in_channels_input.text().strip()
            ),
            "out_channels": (
                self.out_channels_input.text().strip()
            ),
            "kernel_size": (
                self.kernel_size_input.text().strip()
            ),
            "stride": (
                self.stride_input.text().strip()
            ),
            "padding": (
                self.padding_input.currentText()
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

        if not validate_conv1d_parameters(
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

        in_channels = values[
            "in_channels"
        ].strip()

        if in_channels in AUTO_VALUES:
            in_channels = "auto"
        else:
            in_channels = int(in_channels)

        parameters = {
            "in_channels": in_channels,
            "out_channels": int(
                values["out_channels"]
            ),
            "kernel_size": int(
                values["kernel_size"]
            ),
            "stride": int(
                values["stride"]
            ),
            "padding": parse_padding(
                values["padding"]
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

    def _update_auto_channel_label(self):
        previous = (
            self.previous_output_channels
        )

        if previous is None:
            self.auto_channel_label.setText(
                "Automatically match input channels: unknown"
            )
        else:
            self.auto_channel_label.setText(
                f"Automatically match input channels: {previous}"
            )