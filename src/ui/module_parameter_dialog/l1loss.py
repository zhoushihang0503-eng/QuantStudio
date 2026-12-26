from ui.module_parameter_dialog.mseloss import (
    MSELossParameterDialog,
)

class L1LossParameterDialog(
    MSELossParameterDialog,
):
    def __init__(
        self,
        parent=None,
        params=None,
        previous_output_channels=None,
    ):
        super().__init__(
            parent,
            params,
        )

        self.setWindowTitle(
            "Configure L1Loss Parameters"
        )