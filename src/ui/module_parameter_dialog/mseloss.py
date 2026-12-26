from PySide6.QtWidgets import (
    QComboBox,
    QFormLayout,
)

from ui.module_parameter_dialog.base_dialog import (
    ModuleParameterDialog,
)

class MSELossParameterDialog(ModuleParameterDialog):
    def __init__(
        self,
        parent=None,
        params=None,
        previous_output_channels=None,
    ):
        super().__init__(
            "Configure MSELoss Parameters",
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
        self.reduction_input = QComboBox(self)
        self.reduction_input.addItems(
            ["mean", "sum", "none"]
        )
        self.reduction_input.setCurrentText(
            self.params.get(
                "reduction",
                "mean",
            )
        )

        self.form = QFormLayout()

        self.form.addRow(
            "reduction",
            self.reduction_input,
        )

    def get_parameters(self):
        return {
            "reduction": (
                self.reduction_input.currentText()
            )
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