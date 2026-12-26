from PySide6.QtWidgets import (
    QLabel,
    QVBoxLayout,
)

from ui.module_parameter_dialog.base_dialog import (
    ModuleParameterDialog,
)

class FlattenParameterDialog(
    ModuleParameterDialog
):
    def __init__(
        self,
        parent=None,
        params=None,
        previous_output_channels=None,
    ):
        super().__init__(
            "Flatten Parameters",
            parent,
            params,
        )

        self.previous_output_channels = (
            previous_output_channels
        )

        self._build_fields()
        self._insert_fields_before_buttons()

    def _build_fields(self):
        label = QLabel(
            "Flatten does not require configuration.\n\n"
            "It flattens sequence or image features into a feature vector."
        )

        self.form = QVBoxLayout()
        self.form.addWidget(label)

    def _insert_fields_before_buttons(self):
        self.layout.insertLayout(
            1,
            self.form,
        )

    def get_parameters(self):
        return {}

    def get_typed_parameters(
        self,
        previous_output_channels=None,
    ):
        return {}

    def validate(
        self,
        previous_output_channels=None,
    ):
        return True