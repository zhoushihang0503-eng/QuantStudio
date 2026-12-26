from PySide6.QtWidgets import (
    QCheckBox,
    QDoubleSpinBox,
    QFormLayout,
    QLabel,
    QSpinBox,
)

from ui.module_parameter_dialog.base_dialog import (
    ModuleParameterDialog,
)

class MultiheadAttentionParameterDialog(
    ModuleParameterDialog
):
    def __init__(
        self,
        parent=None,
        params=None,
        previous_output_channels=None,
    ):
        super().__init__(
            "Configure MultiheadAttention Parameters",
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
        embed_dim = self.params.get(
            "embed_dim",
            "auto",
        )

        if embed_dim == "auto":
            embed_dim = "Auto-infer"

        self.embed_dim_input = QLabel(
            str(embed_dim)
        )

        self.num_heads_input = QSpinBox()
        self.num_heads_input.setRange(
            1,
            128,
        )
        self.num_heads_input.setValue(
            self.params.get(
                "num_heads",
                8,
            )
        )

        self.dropout_input = QDoubleSpinBox()
        self.dropout_input.setRange(
            0.0,
            1.0,
        )
        self.dropout_input.setSingleStep(
            0.05
        )
        self.dropout_input.setValue(
            self.params.get(
                "dropout",
                0.0,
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
            "embed_dim (embedding dimension)",
            self.embed_dim_input,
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
            "num_heads (number of attention heads)",
            self.num_heads_input,
        )

        self.form.addRow(
            "dropout",
            self.dropout_input,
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
                "Automatically match embed_dim: unknown"
            )
        else:
            self.auto_channel_label.setText(
                f"Automatically match embed_dim: {previous}"
            )

    def get_parameters(self):
        return {
            "embed_dim": (
                self.embed_dim_input.text()
            ),
            "num_heads":
                self.num_heads_input.value(),
            "dropout":
                self.dropout_input.value(),
            "bias":
                self.bias_checkbox.isChecked(),
        }

    def get_typed_parameters(
        self,
        previous_output_channels=None,
    ):
        values = self.get_parameters()

        embed_dim = values[
            "embed_dim"
        ].strip()

        if embed_dim in (
            "",
            "Auto-infer",
            "auto",
        ):
            embed_dim = "auto"
        else:
            embed_dim = int(embed_dim)

            if embed_dim <= 0:
                raise ValueError(
                    "embed_dim must be a positive integer"
                )

        num_heads = (
            self.num_heads_input.value()
        )

        if embed_dim != "auto":
            if embed_dim % num_heads != 0:
                raise ValueError(
                    "embed_dim must be divisible by num_heads"
                )

        dropout = (
            self.dropout_input.value()
        )

        return {
            "embed_dim": embed_dim,
            "num_heads": num_heads,
            "dropout": dropout,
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