from PySide6.QtWidgets import (
    QCheckBox,
    QFormLayout,
)

from ui.module_parameter_dialog.base_dialog import (
    ModuleParameterDialog,
)

class ReLUParameterDialog(ModuleParameterDialog):
    def __init__(
        self,
        parent=None,
        params=None,
        previous_output_channels=None,
    ):
        super().__init__(
            "Configure ReLU Parameters",
            parent,
            params,
        )

        self._build_fields()

        self.layout.insertLayout(
            1,
            self.form,
        )

        self.setMinimumWidth(420)

    def _build_fields(self):
        self.inplace_input = QCheckBox(
            "Enable in-place operation"
        )

        self.inplace_input.setChecked(
            self.params.get(
                "inplace",
                False,
            )
        )

        self.inplace_input.setToolTip(
            "When enabled, the operation is performed directly on the input tensor; "
            "disabled by default."
        )

        self.form = QFormLayout()

        self.form.addRow(
            "inplace",
            self.inplace_input,
        )

    def get_parameters(self):
        return {
            "inplace": (
                self.inplace_input.isChecked()
            ),
        }

    def validate(
        self,
        previous_output_channels=None,
    ):
        return True

    def get_typed_parameters(
        self,
        previous_output_channels=None,
    ):
        return self.get_parameters()