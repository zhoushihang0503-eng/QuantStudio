from ui.module_parameter_dialog.base_dialog import (
    ModuleParameterDialog,
)

class OutputParameterDialog(ModuleParameterDialog):
    def __init__(
        self,
        parent=None,
        params=None,
        previous_output_channels=None,
    ):
        super().__init__(
            "Configure Output Layer",
            parent,
            params,
        )

        self.show_message(
            "The output layer passes through "
            "the result of the last module. "
            "No parameters are required."
        )

    def get_parameters(self):
        return {}

    def validate(
        self,
        previous_output_channels=None,
    ):
        return True

    def get_typed_parameters(
        self,
        previous_output_channels=None,
    ):
        return {}