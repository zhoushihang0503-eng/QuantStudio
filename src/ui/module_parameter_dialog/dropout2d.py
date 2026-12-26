from PySide6.QtWidgets import (
    QCheckBox,
    QDoubleSpinBox,
    QFormLayout,
)




from ui.module_parameter_dialog.base_dialog import (
    ModuleParameterDialog,
)




class Dropout2dParameterDialog(ModuleParameterDialog):
    def __init__(
        self,
        parent=None,
        params=None,
        previous_output_channels=None,
    ):
        super().__init__(
            "配置 Dropout2d 参数",
            parent,
            params,
        )



        self.previous_output_channels = (
            previous_output_channels
        )



        self._build_fields()
        self._insert_fields_before_buttons()



    def _build_fields(self):
        self.p_spin = QDoubleSpinBox()



        self.p_spin.setRange(0.0, 1.0)



        self.p_spin.setSingleStep(0.05)



        self.p_spin.setValue(
            self.params.get(
                "p",
                0.5,
            )
        )



        self.inplace_checkbox = QCheckBox(
            "原地操作"
        )



        self.inplace_checkbox.setChecked(
            self.params.get(
                "inplace",
                False,
            )
        )



        self.form = QFormLayout()



        self.form.addRow(
            "丢弃比例（p）",
            self.p_spin,
        )



        self.form.addRow(
            "",
            self.inplace_checkbox,
        )



    def _insert_fields_before_buttons(self):
        self.layout.insertLayout(
            1,
            self.form,
        )



    def get_parameters(self):
        return {
            "p": (
                self.p_spin.value()
            ),
            "inplace":
                self.inplace_checkbox.isChecked(),
        }



    def get_typed_parameters(
        self,
        previous_output_channels=None,
    ):
        return {
            "p": (
                self.p_spin.value()
            ),
            "inplace":
                self.inplace_checkbox.isChecked(),
        }



    def validate(
        self,
        previous_output_channels=None,
    ):
        return True