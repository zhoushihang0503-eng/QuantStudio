from PySide6.QtWidgets import (
    QFormLayout,
    QSpinBox,
)

from ui.module_parameter_dialog.base_dialog import (
    ModuleParameterDialog,
)


class SoftmaxParameterDialog(ModuleParameterDialog):
    def __init__(
        self,
        parent=None,
        params=None,
        previous_output_channels=None,
    ):
        super().__init__(
            "Configure Softmax Parameters",
            parent,
            params,
        )

        self.previous_output_channels = (
            previous_output_channels
        )

        self._build_fields()
        self._insert_fields_before_buttons()

    def _build_fields(self):
        self.dim_spin = QSpinBox()
        self.dim_spin.setRange(-3, 2)

        value = self.params.get("dim", 0)

        try:
            value = int(value)
        except (TypeError, ValueError):
            value = 0

        self.dim_spin.setValue(max(-3, min(2, value)))

        self.dim_spin.setToolTip(
            "Axis of one sample, batch axis excluded.\n"
            "0 = first axis (channels / classes), "
            "-1 = last axis.\n"
            "For classification output use 0."
        )

        self.form = QFormLayout()
        self.form.addRow(
            "Normalization axis (dim, batch excluded)",
            self.dim_spin,
        )

    def _insert_fields_before_buttons(self):
        self.layout.insertLayout(1, self.form)

    def get_parameters(self):
        return {"dim": self.dim_spin.value()}

    def get_typed_parameters(
        self,
        previous_output_channels=None,
    ):
        return {"dim": self.dim_spin.value()}

    def validate(
        self,
        previous_output_channels=None,
    ):
        return True