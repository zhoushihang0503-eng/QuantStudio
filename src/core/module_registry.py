from importlib import import_module


MODULE_REGISTRY = {
    "Input": {
        "display_name": "Input",
        "category": "input",
        "status": "implemented",
        "is_torch_module": False,
        "shape_display": "dynamic",
        "parameter_schema": {
            "output_format": {
                "type": "enum",
                "choices": [
                    "sequence",
                    "feature_vector",
                    "image",
                ],
                "default": "sequence",
            },
            "in_features": {
                "type": "positive_int",
            },
            "in_channels": {
                "type": "positive_int",
            },
            "seq_len": {
                "type": "positive_int",
            },
            "height": {
                "type": "positive_int",
            },
            "width": {
                "type": "positive_int",
            },
        },
        "capabilities": {
            "parameter_dialog": (
                "ui.module_parameter_dialog.input_layer:"
                "InputLayerDialog"
            ),
            "parameter_editor": (
                "ui.module_parameter_editor.input_layer:"
                "edit"
            ),
            "parameter_summary": (
                "ui.module_parameter_summary:"
                "get_input_summary"
            ),
            "shape_inference": (
                "core.shape_inference.input_layer:"
                "infer_input_output"
            ),
            "canvas_schematic": (
                "ui.canvas_schematics.input_layer:"
                "draw"
            ),
            "parameter_card": True,
        },
    },

    "Linear": {
        "display_name": "Linear",
        "category": "core",
        "status": "implemented",
        "is_torch_module": True,
        "shape_display": "feature_vector",
        "parameter_schema": {
            "in_features": {
                "type": "int",
                "default": "auto",
            },
            "out_features": {
                "type": "int",
                "default": 3,
            },
            "bias": {
                "type": "bool",
                "default": True,
            },
        },
        "capabilities": {
            "parameter_dialog":
                "ui.module_parameter_dialog.linear:LinearParameterDialog",
            "parameter_editor":
                "ui.module_parameter_editor.linear:edit",
            "parameter_summary":
                "ui.module_parameter_summary.linear:get_linear_summary",
            "shape_inference":
                "core.shape_inference.linear:infer_linear_output",
            "canvas_schematic":
                "ui.canvas_schematics.linear:draw",
            "torch_builder":
                "core.torch_builders.linear:build_linear",
            "parameter_card": True,
        },
    },

    "Flatten": {
        "display_name": "Flatten",
        "category": "core",
        "status": "implemented",
        "is_torch_module": True,
        "shape_display": "feature_vector",
        "parameter_schema": {},
        "capabilities": {
            "parameter_dialog":
                "ui.module_parameter_dialog.flatten:FlattenParameterDialog",
            "parameter_editor":
                "ui.module_parameter_editor.flatten:edit",
            "parameter_summary":
                "ui.module_parameter_summary.flatten:get_flatten_summary",
            "shape_inference":
                "core.shape_inference.flatten:infer_flatten_output",
            "canvas_schematic":
                "ui.canvas_schematics.flatten:draw",
            "torch_builder":
                "core.torch_builders.flatten:build_flatten",
            "parameter_card": True,
        },
    },

    "Conv1d": {
        "display_name": "Conv1d",
        "category": "core",
        "status": "implemented",
        "is_torch_module": True,
        "shape_display": "sequence",
        "capabilities": {
            "parameter_dialog": (
                "ui.module_parameter_dialog.conv1d:"
                "Conv1dParameterDialog"
            ),
            "parameter_editor": (
                "ui.module_parameter_editor.conv1d:"
                "edit"
            ),
            "parameter_summary": (
                "ui.module_parameter_summary:"
                "get_conv1d_summary"
            ),
            "shape_inference": (
                "core.shape_inference.conv1d:"
                "infer_conv1d_output"
            ),
            "canvas_schematic": (
                "ui.canvas_schematics.conv1d:"
                "draw"
            ),
            "torch_builder": (
                "core.torch_builders.conv1d:"
                "build_conv1d"
            ),
            "parameter_card": True,
        },
        "parameter_schema": {
            "in_channels": {
                "type": "int_or_auto",
                "default": "auto",
                "auto": True,
            },
            "out_channels": {
                "type": "positive_int",
                "default": 32,
            },
            "kernel_size": {
                "type": "positive_int",
                "default": 3,
            },
            "stride": {
                "type": "positive_int",
                "default": 1,
            },
            "padding": {
                "type": "padding",
                "default": "same",
            },
            "dilation": {
                "type": "positive_int",
                "default": 1,
            },
            "groups": {
                "type": "positive_int",
                "default": 1,
            },
            "bias": {
                "type": "bool",
                "default": True,
            },
            "padding_mode": {
                "type": "enum",
                "choices": [
                    "zeros",
                    "reflect",
                    "replicate",
                    "circular",
                ],
                "default": "zeros",
            },
        },
    },

    "Conv2d": {
        "display_name": "Conv2d",
        "category": "core",
        "status": "implemented",
        "is_torch_module": True,
        "shape_display": "image",
        "parameter_schema": {
            "in_channels": {
                "type": "int_or_auto",
                "default": "auto",
                "auto": True,
            },
            "out_channels": {
                "type": "positive_int",
                "default": 32,
            },
            "kernel_size": {
                "type": "kernel_size_2d",
                "default": 3,
            },
            "stride": {
                "type": "stride_2d",
                "default": 1,
            },
            "padding": {
                "type": "padding_2d",
                "default": "same",
            },
            "dilation": {
                "type": "dilation_2d",
                "default": 1,
            },
            "groups": {
                "type": "positive_int",
                "default": 1,
            },
            "bias": {
                "type": "bool",
                "default": True,
            },
            "padding_mode": {
                "type": "enum",
                "choices": [
                    "zeros",
                    "reflect",
                    "replicate",
                    "circular",
                ],
                "default": "zeros",
            },
        },
        "capabilities": {
            "parameter_dialog": (
                "ui.module_parameter_dialog.conv2d:"
                "Conv2dParameterDialog"
            ),
            "parameter_editor": (
                "ui.module_parameter_editor.conv2d:"
                "edit"
            ),
            "parameter_summary": (
                "ui.module_parameter_summary.conv2d:"
                "get_conv2d_summary"
            ),
            "shape_inference": (
                "core.shape_inference.conv2d:"
                "infer_conv2d_output"
            ),
            "canvas_schematic": (
                "ui.canvas_schematics.conv2d:"
                "draw"
            ),
            "torch_builder": (
                "core.torch_builders.conv2d:"
                "build_conv2d"
            ),
            "parameter_card": True,
        },
    },

    "LSTM": {
        "display_name": "LSTM",
        "category": "core",
        "status": "implemented",
        "is_torch_module": True,
        "shape_display": "sequence",
        "parameter_schema": {
            "input_size": {
                "type": "auto_positive_int",
                "default": "auto",
            },
            "hidden_size": {
                "type": "positive_int",
                "default": 64,
            },
            "num_layers": {
                "type": "positive_int",
                "default": 1,
            },
            "dropout": {
                "type": "float_0_1",
                "default": 0.0,
            },
            "bidirectional": {
                "type": "bool",
                "default": False,
            },
        },
        "capabilities": {
            "parameter_dialog": (
                "ui.module_parameter_dialog.lstm:"
                "LSTMParameterDialog"
            ),
            "parameter_editor": (
                "ui.module_parameter_editor.lstm:"
                "edit"
            ),
            "parameter_summary": (
                "ui.module_parameter_summary.lstm:"
                "get_lstm_summary"
            ),
            "shape_inference": (
                "core.shape_inference.lstm:"
                "infer_lstm_output"
            ),
            "canvas_schematic": (
                "ui.canvas_schematics.lstm:"
                "draw"
            ),
            "validation": (
                "ui.module_parameter_dialog.lstm_validation:"
                "validate_lstm_parameters"
            ),
            "torch_builder": (
                "core.torch_builders.lstm:"
                "build_lstm"
            ),
            "parameter_card": True,
        },
    },

    "ReLU": {
        "display_name": "ReLU",
        "category": "activation",
        "status": "implemented",
        "is_torch_module": True,
        "shape_display": "dynamic",
        "capabilities": {
            "parameter_dialog": (
                "ui.module_parameter_dialog.relu:"
                "ReLUParameterDialog"
            ),
            "parameter_editor": (
                "ui.module_parameter_editor.relu:"
                "edit"
            ),
            "parameter_summary": (
                "ui.module_parameter_summary:"
                "get_relu_summary"
            ),
            "shape_inference": (
                "core.shape_inference.propagation:"
                "infer_shape_preserving_output"
            ),
            "canvas_schematic": (
                "ui.canvas_schematics.activation:"
                "draw"
            ),
            "canvas_schematic_with_name": True,
            "torch_builder": (
                "core.torch_builders.relu:"
                "build_relu"
            ),
            "parameter_card": True,
        },
    },

    "Sigmoid": {
        "display_name": "Sigmoid",
        "category": "activation",
        "status": "implemented",
        "is_torch_module": True,
        "shape_display": "same",
        "parameter_schema": {},
        "capabilities": {
            "parameter_dialog":
                "ui.module_parameter_dialog.sigmoid:SigmoidParameterDialog",
            "parameter_editor":
                "ui.module_parameter_editor.sigmoid:edit",
            "parameter_summary":
                "ui.module_parameter_summary.sigmoid:get_sigmoid_summary",
            "shape_inference":
                "core.shape_inference.sigmoid:infer_sigmoid_output",
            "canvas_schematic":
                "ui.canvas_schematics.sigmoid:draw",
            "torch_builder":
                "core.torch_builders.sigmoid:build_sigmoid",
            "parameter_card": True,
        },
    },

    "BatchNorm1d": {
        "display_name": "BatchNorm1d",
        "category": "normalization",
        "status": "implemented",
        "is_torch_module": True,
        "shape_display": "sequence",
        "capabilities": {
            "parameter_dialog": (
                "ui.module_parameter_dialog.batchnorm1d:"
                "BatchNorm1dParameterDialog"
            ),
            "parameter_editor": (
                "ui.module_parameter_editor.batchnorm1d:"
                "edit"
            ),
            "parameter_summary": (
                "ui.module_parameter_summary:"
                "get_batchnorm1d_summary"
            ),
            "shape_inference": (
                "core.shape_inference.batchnorm1d:"
                "infer_batchnorm1d_output"
            ),
            "canvas_schematic": (
                "ui.canvas_schematics.normalization:"
                "draw"
            ),
            "torch_builder": (
                "core.torch_builders.batchnorm1d:"
                "build_batchnorm1d"
            ),
            "parameter_card": True,
        },
    },

    "BatchNorm2d": {
        "display_name": "BatchNorm2d",
        "category": "normalization",
        "status": "implemented",
        "is_torch_module": True,
        "shape_display": "image",
        "parameter_schema": {
            "num_features": {
                "type": "int_or_auto",
                "default": "auto",
                "auto": True,
            },
            "eps": {
                "type": "float",
                "default": 1e-5,
            },
            "momentum": {
                "type": "float",
                "default": 0.1,
            },
            "affine": {
                "type": "bool",
                "default": True,
            },
            "track_running_stats": {
                "type": "bool",
                "default": True,
            },
        },
        "capabilities": {
            "parameter_dialog": (
                "ui.module_parameter_dialog.batchnorm2d:"
                "BatchNorm2dParameterDialog"
            ),
            "parameter_editor": (
                "ui.module_parameter_editor.batchnorm2d:"
                "edit"
            ),
            "parameter_summary": (
                "ui.module_parameter_summary.batchnorm2d:"
                "get_batchnorm2d_summary"
            ),
            "shape_inference": (
                "core.shape_inference.batchnorm2d:"
                "infer_batchnorm2d_output"
            ),
            "canvas_schematic": (
                "ui.canvas_schematics.batchnorm2d:"
                "draw"
            ),
            "torch_builder": (
                "core.torch_builders.batchnorm2d:"
                "build_batchnorm2d"
            ),
            "parameter_card": True,
        },
    },

    "LayerNorm": {
        "display_name": "LayerNorm",
        "category": "normalization",
        "status": "implemented",
        "is_torch_module": True,
        "shape_display": "same",
        "parameter_schema": {
            "normalized_shape": {
                "type": "auto_or_positive_int",
                "default": "auto",
                "label": "归一化维度",
            },
            "eps": {
                "type": "positive_float",
                "default": 1e-5,
                "label": "eps",
            },
            "elementwise_affine": {
                "type": "bool",
                "default": True,
                "label": "可学习缩放与偏移",
            },
        },
        "capabilities": {
            "parameter_dialog":
                "ui.module_parameter_dialog.layer_norm:LayerNormParameterDialog",
            "parameter_editor":
                "ui.module_parameter_editor.layer_norm:edit",
            "parameter_summary":
                "ui.module_parameter_summary.layer_norm:get_layer_norm_summary",
            "shape_inference":
                "core.shape_inference.layer_norm:infer_layer_norm_output",
            "canvas_schematic":
                "ui.canvas_schematics.layer_norm:draw",
            "torch_builder":
                "core.torch_builders.layer_norm:build_layer_norm",
            "parameter_card": True,
        },
    },

    "Dropout": {
        "display_name": "Dropout",
        "category": "regularization",
        "status": "implemented",
        "is_torch_module": True,
        "shape_display": "dynamic",
        "capabilities": {
            "parameter_dialog": (
                "ui.module_parameter_dialog.dropout:"
                "DropoutParameterDialog"
            ),
            "parameter_editor": (
                "ui.module_parameter_editor.dropout:"
                "edit"
            ),
            "parameter_summary": (
                "ui.module_parameter_summary:"
                "get_dropout_summary"
            ),
            "shape_inference": (
                "core.shape_inference.propagation:"
                "infer_shape_preserving_output"
            ),
            "canvas_schematic": (
                "ui.canvas_schematics.dropout:"
                "draw"
            ),
            "torch_builder": (
                "core.torch_builders.dropout:"
                "build_dropout"
            ),
            "parameter_card": True,
        },
    },

    "Dropout2d": {
        "display_name": "Dropout2d",
        "category": "regularization",
        "status": "implemented",
        "is_torch_module": True,
        "shape_display": "auto",
        "parameter_schema": {
            "p": {
                "type": "float",
                "default": 0.5,
            },
            "inplace": {
                "type": "bool",
                "default": False,
            },
        },
        "capabilities": {
            "parameter_dialog":
                "ui.module_parameter_dialog.dropout2d:Dropout2dParameterDialog",
            "parameter_editor":
                "ui.module_parameter_editor.dropout2d:edit",
            "parameter_summary":
                "ui.module_parameter_summary.dropout2d:get_dropout2d_summary",
            "shape_inference":
                "core.shape_inference.dropout2d:infer_dropout2d_output",
            "canvas_schematic":
                "ui.canvas_schematics.dropout2d:draw",
            "torch_builder":
                "core.torch_builders.dropout2d:build_dropout2d",
            "parameter_card": True,
        },
    },

    "MaxPool1d": {
        "display_name": "MaxPool1d",
        "category": "pooling",
        "status": "implemented",
        "is_torch_module": True,
        "shape_display": "sequence",
        "parameter_schema": {
            "kernel_size": {
                "type": "positive_int",
                "default": 2,
            },
            "stride": {
                "type": "stride_1d",
                "default": None,
            },
            "padding": {
                "type": "padding_1d",
                "default": 0,
            },
            "dilation": {
                "type": "positive_int",
                "default": 1,
            },
            "return_indices": {
                "type": "bool",
                "default": False,
            },
            "ceil_mode": {
                "type": "bool",
                "default": False,
            },
        },
        "capabilities": {
            "parameter_dialog": (
                "ui.module_parameter_dialog.maxpool1d:"
                "MaxPool1dParameterDialog"
            ),
            "parameter_editor": (
                "ui.module_parameter_editor.maxpool1d:"
                "edit"
            ),
            "parameter_summary": (
                "ui.module_parameter_summary.maxpool1d:"
                "get_maxpool1d_summary"
            ),
            "shape_inference": (
                "core.shape_inference.maxpool1d:"
                "infer_maxpool1d_output"
            ),
            "canvas_schematic": (
                "ui.canvas_schematics.maxpool1d:"
                "draw"
            ),
            "torch_builder": (
                "core.torch_builders.maxpool1d:"
                "build_maxpool1d"
            ),
            "parameter_card": True,
        },
    },

    "MaxPool2d": {
        "display_name": "MaxPool2d",
        "category": "pooling",
        "status": "implemented",
        "is_torch_module": True,
        "shape_display": "image",
        "parameter_schema": {
            "kernel_size": {
                "type": "kernel_size_2d",
                "default": 2,
            },
            "stride": {
                "type": "stride_2d",
                "default": None,
            },
            "padding": {
                "type": "padding_2d",
                "default": 0,
            },
            "dilation": {
                "type": "dilation_2d",
                "default": 1,
            },
            "return_indices": {
                "type": "bool",
                "default": False,
            },
            "ceil_mode": {
                "type": "bool",
                "default": False,
            },
        },
        "capabilities": {
            "parameter_dialog": (
                "ui.module_parameter_dialog.maxpool2d:"
                "MaxPool2dParameterDialog"
            ),
            "parameter_editor": (
                "ui.module_parameter_editor.maxpool2d:"
                "edit"
            ),
            "parameter_summary": (
                "ui.module_parameter_summary.maxpool2d:"
                "get_maxpool2d_summary"
            ),
            "shape_inference": (
                "core.shape_inference.maxpool2d:"
                "infer_maxpool2d_output"
            ),
            "canvas_schematic": (
                "ui.canvas_schematics.maxpool2d:"
                "draw"
            ),
            "torch_builder": (
                "core.torch_builders.maxpool2d:"
                "build_maxpool2d"
            ),
            "parameter_card": True,
        },
    },

    "AdaptiveAvgPool1d": {
        "display_name": "AdaptiveAvgPool1d",
        "category": "pooling",
        "status": "implemented",
        "is_torch_module": True,
        "shape_display": "sequence",
        "parameter_schema": {
            "output_size": {
                "type": "positive_int",
                "default": 1,
            },
        },
        "capabilities": {
            "parameter_dialog": (
                "ui.module_parameter_dialog.adaptiveavgpool1d:"
                "AdaptiveAvgPool1dParameterDialog"
            ),
            "parameter_editor": (
                "ui.module_parameter_editor.adaptiveavgpool1d:"
                "edit"
            ),
            "parameter_summary": (
                "ui.module_parameter_summary.adaptiveavgpool1d:"
                "get_adaptiveavgpool1d_summary"
            ),
            "shape_inference": (
                "core.shape_inference.adaptiveavgpool1d:"
                "infer_adaptiveavgpool1d_output"
            ),
            "canvas_schematic": (
                "ui.canvas_schematics.adaptiveavgpool1d:"
                "draw"
            ),
            "torch_builder": (
                "core.torch_builders.adaptiveavgpool1d:"
                "build_adaptiveavgpool1d"
            ),
            "parameter_card": True,
        },
    },

    "AdaptiveAvgPool2d": {
        "display_name": "AdaptiveAvgPool2d",
        "category": "pooling",
        "status": "implemented",
        "is_torch_module": True,
        "shape_display": "image",
        "parameter_schema": {
            "output_size": {
                "type": "output_size_2d",
                "default": 1,
            },
        },
        "capabilities": {
            "parameter_dialog": (
                "ui.module_parameter_dialog.adaptiveavgpool2d:"
                "AdaptiveAvgPool2dParameterDialog"
            ),
            "parameter_editor": (
                "ui.module_parameter_editor.adaptiveavgpool2d:"
                "edit"
            ),
            "parameter_summary": (
                "ui.module_parameter_summary.adaptiveavgpool2d:"
                "get_adaptiveavgpool2d_summary"
            ),
            "shape_inference": (
                "core.shape_inference.adaptiveavgpool2d:"
                "infer_adaptiveavgpool2d_output"
            ),
            "canvas_schematic": (
                "ui.canvas_schematics.adaptiveavgpool2d:"
                "draw"
            ),
            "torch_builder": (
                "core.torch_builders.adaptiveavgpool2d:"
                "build_adaptiveavgpool2d"
            ),
            "parameter_card": True,
        },
    },

    "Softmax": {
        "display_name": "Softmax",
        "category": "activation",
        "status": "implemented",
        "is_torch_module": True,
        "shape_display": "feature_vector",
        "parameter_schema": {
            "dim": {
                "type": "int",
                "default": 0,
            },
        },
        "capabilities": {
            "parameter_dialog":
                "ui.module_parameter_dialog.softmax:SoftmaxParameterDialog",
            "parameter_editor":
                "ui.module_parameter_editor.softmax:edit",
            "parameter_summary":
                "ui.module_parameter_summary.softmax:get_softmax_summary",
            "shape_inference":
                "core.shape_inference.softmax:infer_softmax_output",
            "canvas_schematic":
                "ui.canvas_schematics.softmax:draw",
            "torch_builder":
                "core.torch_builders.softmax:build_softmax",
            "parameter_card": True,
        },
    },

    "MultiheadAttention": {
        "display_name": "MultiheadAttention",
        "category": "attention",
        "status": "implemented",
        "is_torch_module": True,
        "shape_display": "sequence",
        "parameter_schema": {
            "embed_dim": {
                "type": "int",
                "default": "auto",
            },
            "num_heads": {
                "type": "int",
                "default": 8,
            },
            "dropout": {
                "type": "float",
                "default": 0.0,
            },
            "bias": {
                "type": "bool",
                "default": True,
            },
        },
        "capabilities": {
            "parameter_dialog":
                "ui.module_parameter_dialog.multiheadattention:MultiheadAttentionParameterDialog",
            "parameter_editor":
                "ui.module_parameter_editor.multiheadattention:edit",
            "parameter_summary":
                "ui.module_parameter_summary.multiheadattention:get_multiheadattention_summary",
            "shape_inference":
                "core.shape_inference.multiheadattention:infer_multiheadattention_output",
            "canvas_schematic":
                "ui.canvas_schematics.multiheadattention:draw",
            "torch_builder":
                "core.torch_builders.multiheadattention:build_multiheadattention",
            "parameter_card": True,
        },
    },

    "Output": {
        "display_name": "Output",
        "category": "output",
        "status": "implemented",
        "is_torch_module": False,
        "shape_display": "dynamic",
        "parameter_schema": {},
        "capabilities": {
            "parameter_dialog": (
                "ui.module_parameter_dialog.output:"
                "OutputParameterDialog"
            ),
            "parameter_editor": (
                "ui.module_parameter_editor.output:"
                "edit"
            ),
            "parameter_summary": (
                "ui.module_parameter_summary.output:"
                "get_output_summary"
            ),
            "shape_inference": (
                "core.shape_inference.propagation:"
                "infer_shape_preserving_output"
            ),
            "canvas_schematic": (
                "ui.canvas_schematics.output:"
                "draw"
            ),
            "parameter_card": True,
        },
    },

    "CrossEntropyLoss": {
        "display_name": "CrossEntropyLoss",
        "category": "loss",
        "status": "implemented",
        "is_torch_module": True,
        "shape_display": "feature_vector",
        "parameter_schema": {
            "num_classes": {
                "type": "positive_int_or_auto",
            },
            "reduction": {
                "type": "enum",
                "choices": ["mean", "sum", "none"],
                "default": "mean",
            },
            "label_smoothing": {
                "type": "float",
                "default": 0.0,
            },
            "ignore_index": {
                "type": "int",
                "default": -100,
            },
        },
        "capabilities": {
            "parameter_dialog": (
                "ui.module_parameter_dialog.crossentropyloss:"
                "CrossEntropyLossParameterDialog"
            ),
            "parameter_editor": (
                "ui.module_parameter_editor.crossentropyloss:"
                "edit"
            ),
            "parameter_summary": (
                "ui.module_parameter_summary.crossentropyloss:"
                "get_crossentropyloss_summary"
            ),
            "shape_inference": (
                "core.shape_inference.crossentropyloss:"
                "infer_crossentropyloss_output"
            ),
            "canvas_schematic": (
                "ui.canvas_schematics.crossentropyloss:"
                "draw"
            ),
            "torch_builder": (
                "core.torch_builders.crossentropyloss:"
                "build_crossentropyloss"
            ),
            "parameter_card": True,
        },
    },

    "MSELoss": {
        "display_name": "MSELoss",
        "category": "loss",
        "status": "implemented",
        "is_torch_module": True,
        "shape_display": "feature_vector",
        "parameter_schema": {
            "reduction": {
                "type": "enum",
                "choices": ["mean", "sum", "none"],
                "default": "mean",
            },
        },
        "capabilities": {
            "parameter_dialog": (
                "ui.module_parameter_dialog.mseloss:"
                "MSELossParameterDialog"
            ),
            "parameter_editor": (
                "ui.module_parameter_editor.mseloss:"
                "edit"
            ),
            "parameter_summary": (
                "ui.module_parameter_summary.mseloss:"
                "get_mseloss_summary"
            ),
            "shape_inference": (
                "core.shape_inference.mseloss:"
                "infer_mseloss_output"
            ),
            "canvas_schematic": (
                "ui.canvas_schematics.mseloss:"
                "draw"
            ),
            "torch_builder": (
                "core.torch_builders.mseloss:"
                "build_mseloss"
            ),
            "parameter_card": True,
        },
    },

    "L1Loss": {
        "display_name": "L1Loss",
        "category": "loss",
        "status": "implemented",
        "is_torch_module": True,
        "shape_display": "feature_vector",
        "parameter_schema": {
            "reduction": {
                "type": "enum",
                "choices": ["mean", "sum", "none"],
                "default": "mean",
            },
        },
        "capabilities": {
            "parameter_dialog": (
                "ui.module_parameter_dialog.l1loss:"
                "L1LossParameterDialog"
            ),
            "parameter_editor": (
                "ui.module_parameter_editor.l1loss:"
                "edit"
            ),
            "parameter_summary": (
                "ui.module_parameter_summary.l1loss:"
                "get_l1loss_summary"
            ),
            "shape_inference": (
                "core.shape_inference.l1loss:"
                "infer_l1loss_output"
            ),
            "canvas_schematic": (
                "ui.canvas_schematics.l1loss:"
                "draw"
            ),
            "torch_builder": (
                "core.torch_builders.l1loss:"
                "build_l1loss"
            ),
            "parameter_card": True,
        },
    },

}


from core.defaults import EXTRA
for name,(category,defaults) in EXTRA.items():
    MODULE_REGISTRY[name] = dict(display_name=name, category=category, status='implemented',
        is_torch_module=True,
        params={k:dict(default=v) for k,v in defaults.items()},
        capabilities=dict(parameter_editor='ui.extensions:edit',
                          parameter_summary='core.extensions:summary',
                          shape_inference='core.extensions:infer',
                          torch_builder='core.extensions:build',
                          canvas_schematic='ui.diagram:draw',
                          canvas_schematic_with_name=True,parameter_card=True))


def get_module_definition(module_type):
    definition = MODULE_REGISTRY.get(module_type)

    if definition is None:
        raise ValueError(
            f"未注册的模块类型：{module_type}"
        )

    return definition


def is_module_implemented(module_type):
    return (
        get_module_definition(module_type)["status"]
        == "implemented"
    )


def is_torch_module(module_type):
    return (
        get_module_definition(module_type).get(
            "is_torch_module",
            False,
        )
    )


def list_module_types(category=None):
    return [
        module_type
        for module_type, definition
        in MODULE_REGISTRY.items()
        if category is None
        or definition["category"] == category
    ]


def get_module_capability(
    module_type,
    capability,
):
    definition = get_module_definition(module_type)

    if not is_module_implemented(module_type):
        raise ValueError(
            f"模块 {module_type} 尚未实现，"
            f"无法使用 {capability}"
        )

    path = definition["capabilities"].get(capability)

    if path is None:
        raise ValueError(
            f"模块 {module_type} 未注册 {capability}"
        )

    module_path, attribute_name = path.split(":")

    module = import_module(module_path)

    return getattr(module, attribute_name)


def get_module_type_by_display_name(display_name):
    for module_type, definition in MODULE_REGISTRY.items():
        if definition["display_name"] == display_name:
            return module_type

    raise ValueError(
        f"未注册的模块显示名：{display_name}"
    )


def has_module_capability(
    module_type,
    capability,
):
    definition = get_module_definition(module_type)

    capabilities = definition.get(
        "capabilities",
        {},
    )

    return capability in capabilities


def get_module_types_with_capability(
    capability,
):
    module_types = []

    for module_type, definition in MODULE_REGISTRY.items():
        capabilities = definition.get(
            "capabilities",
            {},
        )

        if capability in capabilities:
            module_types.append(
                module_type
            )

    return module_types