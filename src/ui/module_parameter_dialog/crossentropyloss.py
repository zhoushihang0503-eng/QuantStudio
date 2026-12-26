from PySide6.QtWidgets import (
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QLabel,
    QLineEdit,
    QSpinBox,
)

from ui.module_parameter_dialog.base_dialog import (
    ModuleParameterDialog,
)

class CrossEntropyLossParameterDialog(
    ModuleParameterDialog,
):
    def __init__(
        self,
        parent=None,
        params=None,
        previous_output_channels=None,
    ):
        super().__init__(
            "Configure CrossEntropyLoss Parameters",
            parent,
            params,
        )

        self.previous_output_channels = (
            previous_output_channels
        )

        self._build_fields()
        self._update_auto_channel_label()

        self.layout.insertLayout(
            1,
            self.form,
        )

        self.setMinimumWidth(460)

    def _build_fields(self):
        num_classes = self.params.get(
            "num_classes",
            "auto",
        )

        if num_classes == "auto":
            num_classes = "Auto-infer"

        self.num_classes_input = QLineEdit(
            str(num_classes)
        )
        self.num_classes_input.setPlaceholderText(
            "Auto-infer or positive integer"
        )
        self.num_classes_input.setToolTip(
            "Number of classes; Auto-infer "
            "matches the out_features of "
            "the last Linear layer."
        )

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

        self.label_smoothing_input = (
            QDoubleSpinBox(self)
        )
        self.label_smoothing_input.setDecimals(4)
        self.label_smoothing_input.setRange(
            0.0,
            0.5,
        )
        self.label_smoothing_input.setSingleStep(
            0.05
        )
        self.label_smoothing_input.setValue(
            float(
                self.params.get(
                    "label_smoothing",
                    0.0,
                )
            )
        )

        self.ignore_index_input = QSpinBox(self)
        self.ignore_index_input.setRange(
            -100,
            100000,
        )
        self.ignore_index_input.setValue(
            int(
                self.params.get(
                    "ignore_index",
                    -100,
                )
            )
        )

        self.form = QFormLayout()

        self.form.addRow(
            "num_classes (number of classes)",
            self.num_classes_input,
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
            "reduction",
            self.reduction_input,
        )
        self.form.addRow(
            "label_smoothing",
            self.label_smoothing_input,
        )
        self.form.addRow(
            "ignore_index",
            self.ignore_index_input,
        )

    def _update_auto_channel_label(self):
        previous = (
            self.previous_output_channels
        )

        if previous is None:
            self.auto_channel_label.setText(
                "Automatically match input "
                "channels: unknown"
            )
        else:
            self.auto_channel_label.setText(
                "Automatically match input "
                f"channels: {previous}"
            )

    def get_parameters(self):
        return {
            "num_classes": (
                self.num_classes_input.text()
                .strip()
            ),
            "reduction": (
                self.reduction_input.currentText()
            ),
            "label_smoothing": (
                self.label_smoothing_input.value()
            ),
            "ignore_index": (
                self.ignore_index_input.value()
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

        num_classes = values[
            "num_classes"
        ]

        if num_classes == "Auto-infer":
            num_classes = "auto"
        else:
            try:
                num_classes = int(num_classes)
            except ValueError:
                raise ValueError(
                    "num_classes must be "
                    "'Auto-infer' or a "
                    "positive integer"
                ) from None

            if num_classes <= 0:
                raise ValueError(
                    "num_classes must be a "
                    "positive integer"
                )

        channels = (
            previous_output_channels
            if previous_output_channels
            is not None
            else self.previous_output_channels
        )

        if (
            channels is not None
            and num_classes != "auto"
            and num_classes != channels
        ):
            raise ValueError(
                "num_classes must match the "
                "out_features of the last "
                f"Linear layer ({channels})"
            )

        if not 0.0 <= values[
            "label_smoothing"
        ] <= 0.5:
            raise ValueError(
                "label_smoothing must be "
                "between 0 and 0.5"
            )

        return {
            "num_classes": num_classes,
            "reduction": values["reduction"],
            "label_smoothing": values[
                "label_smoothing"
            ],
            "ignore_index": values[
                "ignore_index"
            ],
        }