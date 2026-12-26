from PySide6.QtWidgets import (
    QCheckBox,
    QDoubleSpinBox,
    QLabel,
    QLineEdit,
    QVBoxLayout,
)

from ui.module_parameter_dialog.base_dialog import (
    ModuleParameterDialog,
)

class LayerNormParameterDialog(
    ModuleParameterDialog
):
    def __init__(
        self,
        parent=None,
        params=None,
        previous_output_channels=None,
    ):
        super().__init__(
            "LayerNorm Parameters",
            parent,
            params,
        )

        self.previous_output_channels = (
            previous_output_channels
        )

        self._build_fields()
        self._insert_fields_before_buttons()

    def _build_fields(self):
        self.normalized_shape_edit = QLineEdit(
            str(
                self.params.get(
                    "normalized_shape",
                    "auto",
                )
            )
        )

        self.eps_spin = QDoubleSpinBox()
        self.eps_spin.setDecimals(6)
        self.eps_spin.setMinimum(0.000001)
        self.eps_spin.setMaximum(1.0)
        self.eps_spin.setSingleStep(0.000001)
        self.eps_spin.setValue(
            float(
                self.params.get(
                    "eps",
                    1e-5,
                )
            )
        )

        self.affine_check = QCheckBox(
            "Learnable scale and offset"
        )

        self.affine_check.setChecked(
            bool(
                self.params.get(
                    "elementwise_affine",
                    True,
                )
            )
        )

        self.form = QVBoxLayout()

        self.form.addWidget(
            QLabel("Normalized dimension:")
        )
        self.form.addWidget(
            self.normalized_shape_edit
        )

        self.form.addWidget(
            QLabel("eps:")
        )
        self.form.addWidget(
            self.eps_spin
        )

        self.form.addWidget(
            self.affine_check
        )

    def _insert_fields_before_buttons(self):
        self.layout.insertLayout(
            1,
            self.form,
        )

    def get_parameters(self):
        return {
            "normalized_shape":
                self.normalized_shape_edit.text().strip(),
            "eps":
                self.eps_spin.value(),
            "elementwise_affine":
                self.affine_check.isChecked(),
        }

    def get_typed_parameters(
        self,
        previous_output_channels=None,
    ):
        normalized_shape = (
            self.normalized_shape_edit.text().strip()
        )

        if normalized_shape.lower() == "auto":
            normalized_shape = "auto"
        else:
            try:
                normalized_shape = int(
                    normalized_shape
                )
            except ValueError:
                raise ValueError(
                    "Normalized dimension must be auto or a positive integer"
                )

            if normalized_shape <= 0:
                raise ValueError(
                    "Normalized dimension must be a positive integer"
                )

        return {
            "normalized_shape":
                normalized_shape,
            "eps":
                float(self.eps_spin.value()),
            "elementwise_affine":
                self.affine_check.isChecked(),
        }

    def validate(
        self,
        previous_output_channels=None,
    ):
        normalized_shape = (
            self.normalized_shape_edit.text().strip()
        )

        if normalized_shape.lower() != "auto":
            try:
                value = int(normalized_shape)
            except ValueError:
                return False

            if value <= 0:
                return False

        return True