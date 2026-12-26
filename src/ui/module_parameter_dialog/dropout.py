from PySide6.QtWidgets import (
    QCheckBox,
    QDoubleSpinBox,
    QFormLayout,
)

from ui.module_parameter_dialog.base_dialog import (
    ModuleParameterDialog,
)

class DropoutParameterDialog(ModuleParameterDialog):
    def __init__(
        self,
        parent=None,
        params=None,
        previous_output_channels=None,
    ):
        super().__init__(
            "Configure Dropout Parameters",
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
        self.p_input = QDoubleSpinBox(self)
        self.p_input.setDecimals(6)
        self.p_input.setRange(0.0, 1.0)
        self.p_input.setSingleStep(0.01)
        self.p_input.setValue(
            float(
                self.params.get(
                    "p",
                    0.5,
                )
            )
        )
        self.p_input.setToolTip(
            "Probability of setting elements to zero during training; "
            "range is 0 to 1."
        )

        self.inplace_input = QCheckBox(
            "Enable in-place operation"
        )
        self.inplace_input.setChecked(
            self.params.get(
                "inplace",
                False,
            )
        )

        self.form = QFormLayout()

        self.form.addRow(
            "p (dropout probability)",
            self.p_input,
        )
        self.form.addRow(
            "inplace",
            self.inplace_input,
        )

    def get_parameters(self):
        return {
            "p": self.p_input.value(),
            "inplace": (
                self.inplace_input.isChecked()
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

        p = float(values["p"])

        if not 0.0 <= p <= 1.0:
            raise ValueError(
                "p must be between 0 and 1"
            )

        return {
            "p": p,
            "inplace": values["inplace"],
        }