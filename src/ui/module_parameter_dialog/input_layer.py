from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QLabel,
    QLineEdit,
    QVBoxLayout,
)

class InputLayerDialog(QDialog):
    def __init__(
        self,
        window,
        params,
        parent=None,
    ):
        super().__init__(parent)

        self.window = window
        from ui.sample_shape import detect
        self.detected=detect(window)
        existing=bool(params.get('output_format'))
        if not existing and self.detected:params=dict(self.detected)
        self.params = params

        self.setWindowTitle(
            "Input Layer Parameters"
        )

        layout = QVBoxLayout(self)

        self.message_label = QLabel("")
        self.message_label.setStyleSheet(
            "color: #B42318;"
        )
        self.message_label.setWordWrap(True)
        layout.addWidget(
            self.message_label
        )

        form = QFormLayout()

        self.output_format_input = (
            QComboBox()
        )

        self.output_format_input.addItems(
            [
                "sequence",
                "feature_vector",
                "image",
            ]
        )

        self.output_format_input.setCurrentText(
            params.get(
                "output_format",
                "sequence",
            )
        )

        form.addRow(
            "Output format (output_format)",
            self.output_format_input,
        )

        self.in_features_input = QLineEdit(
            str(
                params.get(
                    "in_features",
                    "",
                )
            )
        )

        self.in_features_input.setPlaceholderText(
            "e.g. 64"
        )

        form.addRow(
            "Input features (in_features)",
            self.in_features_input,
        )

        self.in_channels_input = QLineEdit(
            str(
                params.get(
                    "in_channels",
                    "",
                )
            )
        )

        self.in_channels_input.setPlaceholderText(
            "e.g. 3"
        )

        form.addRow(
            "Input channels (in_channels)",
            self.in_channels_input,
        )

        self.seq_len_input = QLineEdit(
            str(
                params.get(
                    "seq_len",
                    "",
                )
            )
        )

        self.seq_len_input.setPlaceholderText(
            "e.g. 100"
        )

        form.addRow(
            "Sequence length (seq_len)",
            self.seq_len_input,
        )

        self.height_input = QLineEdit(
            str(
                params.get(
                    "height",
                    "",
                )
            )
        )

        self.height_input.setPlaceholderText(
            "e.g. 28"
        )

        form.addRow(
            "Image height (height)",
            self.height_input,
        )

        self.width_input = QLineEdit(
            str(
                params.get(
                    "width",
                    "",
                )
            )
        )

        self.width_input.setPlaceholderText(
            "e.g. 28"
        )

        form.addRow(
            "Image width (width)",
            self.width_input,
        )

        self.form=form
        from PySide6.QtWidgets import QPushButton
        zh=window.studio.zh
        if zh:
            self.setWindowTitle('输入层参数')
            for name,text in [('output_format','输入格式'),('in_features','特征数量'),('in_channels','通道数'),('seq_len','序列长度'),('height','图像高度'),('width','图像宽度')]:
                form.labelForField(getattr(self,name+'_input')).setText(f'{text} ({name})')
        if self.detected:
            hint=('样本输入 · ' if zh else 'Sample Input · ')+str(self.detected['output_format'])+' · '+' × '.join(str(v) for k,v in self.detected.items() if k!='output_format')
            info=QLabel(hint)
            info.setStyleSheet('color:#215cc5;font-weight:600')
            layout.addWidget(info)
            reset=QPushButton('使用样本尺寸' if zh else 'Use sample dimensions')
            reset.setAutoDefault(False)
            reset.clicked.connect(self.use_sample)
            layout.addWidget(reset)
        else:
            self.message_label.setText('无法确定输入形状，请检查样本设置或手动填写。' if zh else 'Input shape unavailable. Check Sample Input or enter dimensions manually.')
        layout.addLayout(form)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok
            | QDialogButtonBox.StandardButton.Cancel
        )

        buttons.accepted.connect(
            self.accept
        )

        buttons.rejected.connect(
            self.reject
        )

        layout.addWidget(buttons)

        self.output_format_input.currentTextChanged.connect(
            self._update_field_visibility
        )

        self._update_field_visibility()

    def use_sample(self):
        self.output_format_input.setCurrentText(self.detected['output_format'])
        for key,value in self.detected.items():
            if key!='output_format':getattr(self,key+'_input').setText(str(value))

    def accept(self):
        if self.validate():super().accept()

    def _current_output_format(self):
        return (
            self.output_format_input
            .currentText()
        )

    def _update_field_visibility(self):
        output_format = (
            self._current_output_format()
        )

        self.in_features_input.setVisible(
            output_format
            == "feature_vector"
        )

        self.in_channels_input.setVisible(
            output_format
            in (
                "sequence",
                "image",
            )
        )

        self.seq_len_input.setVisible(
            output_format == "sequence"
        )

        self.height_input.setVisible(
            output_format == "image"
        )

        self.width_input.setVisible(
            output_format == "image"
        )

        for key in ('in_features','in_channels','seq_len','height','width'):
            field=getattr(self,key+'_input')
            self.form.setRowVisible(field,not field.isHidden())

    def show_error(self, message):
        self.message_label.setText(
            message
        )

    def get_parameters(self):
        return {
            "output_format": (
                self._current_output_format()
            ),
            "in_features": (
                self.in_features_input.text()
            ),
            "in_channels": (
                self.in_channels_input.text()
            ),
            "seq_len": (
                self.seq_len_input.text()
            ),
            "height": (
                self.height_input.text()
            ),
            "width": (
                self.width_input.text()
            ),
        }

    def get_typed_parameters(self):
        output_format = (
            self._current_output_format()
        )

        result = {
            "output_format": output_format,
        }

        if output_format == "feature_vector":
            result["in_features"] = int(
                self.in_features_input.text()
            )

        if output_format == "sequence":
            result["in_channels"] = int(
                self.in_channels_input.text()
            )

            result["seq_len"] = int(
                self.seq_len_input.text()
            )

        if output_format == "image":
            result["in_channels"] = int(
                self.in_channels_input.text()
            )

            result["height"] = int(
                self.height_input.text()
            )

            result["width"] = int(
                self.width_input.text()
            )

        return result

    def validate(
        self,
        previous_output_channels=None,
    ):
        output_format = (
            self._current_output_format()
        )

        try:
            if output_format == "feature_vector":
                in_features = int(
                    self.in_features_input.text()
                )

                if in_features <= 0:
                    raise ValueError

            if output_format == "sequence":
                in_channels = int(
                    self.in_channels_input.text()
                )

                seq_len = int(
                    self.seq_len_input.text()
                )

                if in_channels <= 0:
                    raise ValueError

                if seq_len <= 0:
                    raise ValueError

            if output_format == "image":
                in_channels = int(
                    self.in_channels_input.text()
                )

                height = int(
                    self.height_input.text()
                )

                width = int(
                    self.width_input.text()
                )

                if in_channels <= 0:
                    raise ValueError

                if height <= 0:
                    raise ValueError

                if width <= 0:
                    raise ValueError

        except ValueError:
            self.show_error(
                "输入尺寸必须为正整数。" if self.window.studio.zh else "Dimensions must be positive integers."
            )

            return False

        return True