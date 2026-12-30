# QuantStudio

A desktop GUI for visually designing, training and running PyTorch neural networks. Build a model by assembling layers on a canvas, train it with live charts, and run inference, all without writing training code.

This is a learning project. Feedback, corrections and pull requests are welcome. Most of the code was written with AI assistance.

## Download

[Download QuantStudio v0.2.2 for Windows x64](https://github.com/zhoushihang0503-eng/QuantStudio/releases/download/v0.2.2/QuantStudio-win64-v0.2.2.zip) · [Release notes and checksum](https://github.com/zhoushihang0503-eng/QuantStudio/releases/tag/v0.2.2)

Extract the **entire ZIP**. Run `Start.bat` directly or use `Install.bat` to install a copy for your Windows account. Keep `QuantStudioV0.2.2.exe` and `_internal` together. The CPU build includes Python, PyTorch and Qt. You do not need a separate Python installation.

## What's new in v0.2.2

### Preview color images before training

Open **Sample Input → Built-in dataset** and choose MNIST, Fashion-MNIST, CIFAR-10 or CIFAR-100. Preview thumbnails alongside class IDs, names and pixel values. For offline use, select CIFAR-10 and click **Import CIFAR-10 binary archive…** to load the [official CIFAR-10 binary archive](https://www.cs.toronto.edu/~kriz/cifar.html) without extracting it.

![CIFAR-10 sample preview with RGB thumbnails, class names and the train, validation and test split](docs/v0.2.2/cifar10-preview.png)

Existing NumPy workflows still work. For a split NPZ archive, use `x_train`, `y_train`, `x_test` and `y_test`. An optional Unicode array named `class_names` maps zero-based IDs to labels.

### Compare class saliency across models

For image classifiers such as MLPs and CNNs, inspect the average input gradient for each class. Switch between the signed RGB mean and individual red, green or blue channels. Select one class and choose **Overlay image…** to compare a reference image with the class map. The overlay shows an average across samples. It does not explain an individual prediction.

![A CIFAR-10 cat next to the average gradient for the cat class overlaid on the same image](docs/v0.2.2/class-overlay.png)

### Fixes

- Single-image inference now preserves RGB for color models and uses grayscale for single-channel models. PNG, JPEG and BMP inputs follow the training preprocessing settings.
- Color saliency maps keep their original spatial layout. Recognized CIFAR-10 runs can display class names in place of numeric labels.

## What's new in v0.2.1

The application window calls this version **QuantStudio V2.1**. The GitHub release is **v0.2.1**.

### Design a model around your data

Select an input array in **Sample Input** to see its shape and data type. The Input layer reads the sample dimensions, and layers in automatic mode follow changes upstream. Manual dimensions are preserved. Zoom, fit the canvas, undo edits, and inspect tensor shapes between layers. **Output** marks the end of inference. The loss is used during training.

![An LSTM on the zoomable canvas with five input channels, twenty time steps and four outputs](docs/v0.2.1/lstm-canvas.png)

### Build and evaluate time series

Choose **Sample Input → NumPy Array → Build time windows from CSV**. Select a date column, numeric features, a target, a lookback and future offsets. For example, a 20-row lookback and offsets of 5 and 10 can produce four targets for returns and realized volatility. The builder removes windows whose targets cross a split boundary. It fits scaling on the training fold and restores original units for evaluation.

Review each output separately or compare up to four at once. The plots below show a short test run on [public AAPL data](https://github.com/plotly/datasets/blob/master/finance-charts-apple.csv). Blue shows observed values and green shows predictions. This example illustrates the evaluation view and makes no claim of trading performance.

![Four evaluation charts with dates, actual values, predictions, MAE and RMSE](docs/v0.2.1/evaluation.png)

### Training and fixes

- Compare training and validation loss, inspect batch times and gradients, and review validation errors by output. Export a forward-only model or a CSV of predictions and per-output metrics.
- Single-variable forecasting now retains the target axis. Single-step results plot the full test series, and multi-output grids display distinct targets. New time-series and multi-output diagnostics include the full test split.
- Short epochs now show batch data. Classification logs and confusion matrices follow the selected interface language.
- Custom NPZ keys take precedence over suggested names. Reconnect original data for evaluation after a restart without embedding local file paths in a shared project.
- Classifiers check the output width against class IDs before training. Explicit output activations and compatible losses avoid duplicate activation.

## Features

- **Visual model design**: pick layers from a module library, arrange them on a canvas, and edit their parameters in a dialog or the properties panel. Output shapes are inferred automatically and shape errors are highlighted.
- **Selected layers**: Linear, Conv1d, Conv2d, LSTM, GRU, RNN, TransformerEncoderLayer, MultiheadAttention, BatchNorm1d/2d, LayerNorm, Dropout/Dropout2d, MaxPool1d/2d, AdaptiveAvgPool1d/2d, Flatten, ReLU, Sigmoid, Softmax.
- **Losses**: CrossEntropyLoss, MSELoss, L1Loss, BCEWithLogitsLoss.
- **11 task types** include multiclass classification, regression, binary classification, multilabel classification, multi-output regression, forecasting, reconstruction, denoising, anomaly detection, sequence labeling and segmentation.
- **Training**: configurable parameters, live loss and metric charts, best-weight saving, checkpoint resume, and result pages (including regression diagnostics).
- **Inference**: load a trained model, feed new inputs, and export the results.
- **Projects**: save and load a whole workflow.
- **Languages**: English (default) and Chinese, switchable at runtime.

## Interface overview

The main window is organised as a workflow of tabs:

1. **Task Definition** — choose a task, loss and starting model.
2. **Sample Input** — select a data source, preview samples and check the split.
3. **Inputs & Labels** — review the input and target fields.
4. **Model Design** — arrange layers on the canvas and inspect their properties.
5. **Training Parameters** — configure the optimizer, scheduler, epochs and batch size.
6. **Training & Results** — follow progress and inspect the trained model.
7. **Inference** — reproduce evaluation or predict on new data.

A log panel at the bottom shows progress and errors, and a toolbar switches the language.

## Requirements

- Windows 10/11 (developed and tested on Windows)
- Python 3.12
- Install the packages below for source use.

## Run from source

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install "PySide6>=6.7,<7" "torch>=2.6,<3" "torchvision>=0.21" "numpy>=1.26,<3" "pandas>=2.2" "pyarrow>=16" "Pillow>=10" "pyqtgraph>=0.13"
python src/main.py
```

## Project layout

```text
src/
  core/        model building, shape inference, workflow rules
  training/    trainer, data adapters, training steps
  inference/   prediction and export
  i18n/        translations (English / Chinese)
  ui/          windows, pages, canvas, dialogs
  main.py      entry point
```

## License

Unlicense (public domain). See [LICENSE](LICENSE).

## Source tree

Browse the [current source tree](src/) for the files in v0.2.2.

<details>
<summary>Original annotated source tree (v0.1.0)</summary>


```text
src/
├── main.py  # Starts the desktop app and sets up logging for packaged builds.
├── core/  # Workflow rules, model building, and training plans.
│   ├── __init__.py  # Marks this folder as a Python package.
│   ├── check_workflow_sequence.py  # Checks whether workflow modules are in a valid order.
│   ├── get_allowed_next_modules.py  # Finds which modules can be added next.
│   ├── loss_wrappers.py  # Uses logits for cross-entropy and aligns regression target shapes.
│   ├── model_builder.py  # Builds and checks the PyTorch model and its loss function.
│   ├── module_registry.py  # Lists modules and links them to their builders and UI tools.
│   ├── paths.py  # Finds run and dataset cache folders and creates run folders.
│   ├── training_plan.py  # Builds, validates, saves, and loads training plans.
│   ├── workflow.py  # Stores the ordered modules and edits their settings.
│   ├── shape_inference/  # Predicts tensor shapes through the workflow.
│   │   ├── __init__.py  # Marks this folder as a Python package.
│   │   ├── adaptiveavgpool1d.py  # Infers the output shape for 1D adaptive average pooling.
│   │   ├── adaptiveavgpool2d.py  # Infers the output shape for 2D adaptive average pooling.
│   │   ├── batchnorm1d.py  # Checks the feature count and keeps the input shape.
│   │   ├── batchnorm2d.py  # Checks the channel count and keeps the input shape.
│   │   ├── conv1d.py  # Infers the output shape for 1D convolution.
│   │   ├── conv2d.py  # Infers the output shape for 2D convolution.
│   │   ├── crossentropyloss.py  # Checks the classifier output and returns a single loss value shape.
│   │   ├── dropout2d.py  # Requires an input shape and keeps it unchanged.
│   │   ├── flatten.py  # Calculates the length of the flattened vector.
│   │   ├── input_layer.py  # Gets the starting shape from the input settings.
│   │   ├── l1loss.py  # Returns the shape of the mean absolute error loss.
│   │   ├── layer_norm.py  # Infers the output shape for layer normalization.
│   │   ├── linear.py  # Infers the output shape for a fully connected layer.
│   │   ├── lstm.py  # Infers the output shape for an LSTM layer.
│   │   ├── maxpool1d.py  # Infers the output shape for 1D max pooling.
│   │   ├── maxpool2d.py  # Infers the output shape for 2D max pooling.
│   │   ├── mseloss.py  # Returns the shape of the mean squared error loss.
│   │   ├── multiheadattention.py  # Infers the output shape for multi-head attention.
│   │   ├── propagation.py  # Passes shapes through the workflow and reports errors.
│   │   ├── sigmoid.py  # Keeps the input shape after sigmoid.
│   │   ├── softmax.py  # Checks the softmax dimension and keeps the input shape.
│   │   └── tensor_shape.py  # Stores tensor dimensions such as channels, length, height, and width.
│   └── torch_builders/  # Turns workflow modules into PyTorch layers and losses.
│       ├── __init__.py  # Marks this folder as a Python package.
│       ├── adaptiveavgpool1d.py  # Builds the PyTorch module for 1D adaptive average pooling.
│       ├── adaptiveavgpool2d.py  # Builds the PyTorch module for 2D adaptive average pooling.
│       ├── batchnorm1d.py  # Builds the PyTorch module for 1D batch normalization.
│       ├── batchnorm2d.py  # Builds the PyTorch module for 2D batch normalization.
│       ├── common.py  # Reads required and optional builder settings.
│       ├── conv1d.py  # Builds the PyTorch module for 1D convolution.
│       ├── conv2d.py  # Builds the PyTorch module for 2D convolution.
│       ├── crossentropyloss.py  # Builds the PyTorch module for cross-entropy loss.
│       ├── dropout.py  # Builds the PyTorch module for dropout.
│       ├── dropout2d.py  # Builds the PyTorch module for channel-wise dropout.
│       ├── flatten.py  # Builds the PyTorch module for flattening.
│       ├── l1loss.py  # Builds the PyTorch module for mean absolute error loss.
│       ├── layer_norm.py  # Builds the PyTorch module for layer normalization.
│       ├── linear.py  # Builds the PyTorch module for a fully connected layer.
│       ├── lstm.py  # Builds the PyTorch module for an LSTM layer.
│       ├── maxpool1d.py  # Builds the PyTorch module for 1D max pooling.
│       ├── maxpool2d.py  # Builds the PyTorch module for 2D max pooling.
│       ├── mseloss.py  # Builds the PyTorch module for mean squared error loss.
│       ├── multiheadattention.py  # Builds the PyTorch module for multi-head attention.
│       ├── output.py  # Creates an identity layer for the output marker.
│       ├── relu.py  # Builds the PyTorch module for ReLU.
│       ├── sigmoid.py  # Builds the PyTorch module for sigmoid.
│       └── softmax.py  # Builds the PyTorch module for softmax.
├── i18n/  # Language switching and English translations.
│   ├── __init__.py  # Marks this folder as a Python package.
│   ├── language_manager.py  # Loads the English Qt translation and switches languages.
│   ├── quantstudio_en.qm  # Compiled English translation used by the app.
│   ├── quantstudio_en.ts  # Editable English translation catalog.
│   └── translate.py  # Translates UI text and fills in placeholders.
├── inference/  # Loads trained models and runs predictions.
│   ├── __init__.py  # Marks this folder as a Python package.
│   ├── export.py  # Exports evaluation and prediction tables to CSV.
│   ├── inputs.py  # Loads NumPy files and images and prepares them for prediction.
│   └── predictor.py  # Restores trained models, runs predictions, and evaluates data.
├── training/  # Loads data, trains models, and records results.
│   ├── __init__.py  # Marks this folder as a Python package.
│   ├── artifacts.py  # Reads and writes saved run files such as plans, logs, and weights.
│   ├── evaluation.py  # Calculates classification and regression metrics.
│   ├── history.py  # Reads earlier metrics and recovers epoch history from logs.
│   ├── trainer.py  # Runs the full training process.
│   ├── worker.py  # Runs training in a Qt background thread.
│   ├── data/  # Dataset loading and splitting.
│   │   ├── __init__.py  # Marks this folder as a Python package.
│   │   ├── base.py  # Defines dataset bundles and splits data into train, validation, and test sets.
│   │   ├── builtin_adapter.py  # Loads supported built-in datasets through torchvision.
│   │   └── numpy_adapter.py  # Loads features and labels from NumPy files.
│   └── steps/  # Individual steps called by the trainer.
│       ├── __init__.py  # Marks the package and documents how the trainer uses it.
│       ├── apply_class_weight.py  # Applies class weights to the classification loss.
│       ├── apply_resume.py  # Restores model and optional optimizer state for resumed training.
│       ├── atomic_torch_save.py  # Saves PyTorch files through a temporary file before replacing the target.
│       ├── build_loaders.py  # Sets up loaders for the train, validation, and test sets.
│       ├── build_model_and_loss.py  # Creates the model and loss for the training run.
│       ├── build_summary.py  # Builds the final training summary.
│       ├── class_saliency.py  # Uses input gradients to show what matters to each class.
│       ├── configure_loop.py  # Sets the epoch limit, early stopping, and confusion matrix tracking.
│       ├── constants.py  # Defines shared limits and result filenames.
│       ├── context.py  # Holds settings and state shared by training steps.
│       ├── create_context.py  # Sets up the shared training state from the plan.
│       ├── errors.py  # Defines the training cancellation exception.
│       ├── evaluate_test_split.py  # Evaluates the model on the test set and collects diagnostics.
│       ├── find_softmax_tracker.py  # Finds the layer that keeps the logits before softmax.
│       ├── finish_epoch.py  # Reports epoch progress, saves a checkpoint, and checks for early stopping.
│       ├── load_data.py  # Loads the dataset and records its metadata.
│       ├── make_loader.py  # Converts arrays into batches for PyTorch.
│       ├── make_optimizer.py  # Creates the optimizer chosen in the training settings.
│       ├── make_scheduler.py  # Creates the learning-rate scheduler.
│       ├── mean_probability_matrix.py  # Averages predicted class probabilities by true class.
│       ├── prepare_optimizer.py  # Sets up the optimizer and scheduler and restores resume history.
│       ├── regression_diagnostics.py  # Collects prediction errors, feature importance, and layer activation data.
│       ├── regression_extra.py  # Calculates extra regression metrics from targets and predictions.
│       ├── resolve_class_names.py  # Reads class names from the dataset metadata when available.
│       ├── resolve_num_classes.py  # Finds the number of classes in the dataset.
│       ├── restore_best_weights.py  # Restores the best model weights when configured.
│       ├── run_epoch.py  # Runs one pass over a dataset in training or evaluation mode.
│       ├── run_epochs.py  # Loops over epochs and handles cancellation.
│       ├── run_train_phase.py  # Runs the training pass and records its metrics.
│       ├── run_validation_phase.py  # Runs the validation pass and records its metrics.
│       ├── save_best_weights.py  # Saves the best model weights.
│       ├── save_last_checkpoint.py  # Saves the latest model, optimizer, and epoch for resuming.
│       ├── save_results.py  # Saves metrics and classification or regression diagnostics.
│       ├── scalar_part.py  # Leaves large diagnostic data out of the metrics summary.
│       ├── set_seed.py  # Sets random seeds for repeatable runs.
│       ├── track_best.py  # Tracks the best loss and saves improved weights.
│       ├── train_one_epoch.py  # Runs training and validation for one epoch.
│       ├── update_metrics_json.py  # Updates saved metrics after each completed epoch.
│       └── write_json.py  # Writes JSON result files.
└── ui/  # Desktop interface and its event handlers.
    ├── __init__.py  # Marks this folder as a Python package.
    ├── auto_retranslate.py  # Updates mapped widget text when the language changes.
    ├── build_inference_page.py  # Builds the page for loading models, evaluating data, and predicting.
    ├── build_input_definition_page.py  # Builds controls for input shapes and label settings.
    ├── build_language_toolbar.py  # Builds the language selector.
    ├── build_log_panel.py  # Builds the log panel and updates its translated text.
    ├── build_model_design_page.py  # Builds the model design page with its module list and canvas.
    ├── build_module_library.py  # Holds a placeholder for building the module library.
    ├── build_project_menu.py  # Builds the menu for opening and saving projects.
    ├── build_properties_panel.py  # Builds the workflow properties panel.
    ├── build_sample_input_page.py  # Builds controls for choosing data sources and split settings.
    ├── build_training_charts.py  # Draws training progress charts for batch and epoch metrics.
    ├── build_training_params_page.py  # Builds controls for training settings.
    ├── build_training_result_page.py  # Builds the training page with progress, results, and run controls.
    ├── build_training_results.py  # Displays charts and model views after training.
    ├── build_workflow_tabs.py  # Creates the main workflow tabs.
    ├── canvas_context_menu.py  # Handles inserting, replacing, and removing modules on the canvas.
    ├── canvas_items.py  # Defines an interactive module block on the canvas.
    ├── clear_workflow.py  # Clears the workflow and refreshes the UI.
    ├── close_guard.py  # Handles closing the app while training or inference is active.
    ├── collect_workflow_plan.py  # Collects UI settings and validates the training plan.
    ├── main_window.py  # Assembles the main window and connects its controls.
    ├── module_selection_dialog.py  # Presents available modules when editing the workflow.
    ├── on_language_changed.py  # Applies the chosen language and refreshes the UI text.
    ├── on_module_item_clicked.py  # Handles clicks in the module list.
    ├── on_module_selected.py  # Opens settings for the chosen module and adds it to the workflow.
    ├── project_io.py  # Saves and restores project settings and links to training runs.
    ├── regression_result_items.py  # Draws regression plots from saved diagnostics.
    ├── resume_dialog.py  # Lets users select a checkpoint and configure resumed training.
    ├── retranslate_all.py  # Provides an older way to refresh translated window text.
    ├── retranslate_input_definition_page.py  # Refreshes translated text on the input definition page.
    ├── retranslate_log_panel.py  # Refreshes the log panel title and startup message.
    ├── retranslate_main_window.py  # Refreshes translated text across the main window.
    ├── retranslate_model_design_page.py  # Refreshes translated text on the model design page.
    ├── retranslate_properties_panel.py  # Refreshes the translated properties panel text.
    ├── retranslate_sample_input_page.py  # Refreshes translated text on the sample input page.
    ├── retranslate_workflow_tabs.py  # Refreshes translated workflow tab labels.
    ├── save_current_param.py  # Saves the selected module's settings from the properties panel.
    ├── save_run_dialog.py  # Lets users choose a destination and move a finished training run.
    ├── save_training_images.py  # Saves training charts and result plots as PNG files.
    ├── start_training.py  # Connects start, stop, and resume controls to the training worker.
    ├── update_model_canvas.py  # Rebuilds the canvas from the current workflow.
    ├── update_module_item_states.py  # Enables or disables module choices based on workflow rules.
    ├── update_workflow_summary.py  # Refreshes the workflow summary shown in the UI.
    ├── canvas_block/  # Helpers for individual canvas blocks.
    │   ├── __init__.py  # Marks this folder as a Python package.
    │   ├── canvas_block_geometry.py  # Defines block bounds and port positions.
    │   ├── canvas_block_menu.py  # Opens the block's context menu.
    │   └── canvas_block_painter.py  # Draws a block, its diagram, labels, and ports.
    ├── canvas_schematics/  # Small diagrams drawn inside canvas blocks.
    │   ├── __init__.py  # Marks this folder as a Python package.
    │   ├── activation.py  # Draws a general activation diagram.
    │   ├── adaptiveavgpool1d.py  # Draws a diagram for 1D adaptive average pooling.
    │   ├── adaptiveavgpool2d.py  # Draws a diagram for 2D adaptive average pooling.
    │   ├── batchnorm2d.py  # Draws a diagram for 2D batch normalization.
    │   ├── conv1d.py  # Draws a diagram for 1D convolution.
    │   ├── conv2d.py  # Draws a diagram for 2D convolution.
    │   ├── crossentropyloss.py  # Draws a diagram for cross-entropy loss.
    │   ├── dropout.py  # Draws a diagram for dropout.
    │   ├── dropout2d.py  # Draws a diagram for channel-wise dropout.
    │   ├── flatten.py  # Draws a diagram for flattening.
    │   ├── global_avg_pool_1d.py  # Draws a 1D global average pooling diagram.
    │   ├── global_avg_pool_2d.py  # Draws a 2D global average pooling diagram.
    │   ├── input_layer.py  # Draws a diagram for the input layer.
    │   ├── l1loss.py  # Draws a diagram for mean absolute error loss.
    │   ├── layer_norm.py  # Draws a diagram for layer normalization.
    │   ├── linear.py  # Draws a diagram for a fully connected layer.
    │   ├── lstm.py  # Draws a diagram for an LSTM layer.
    │   ├── max_pool_1d.py  # Draws the older 1D max pooling diagram.
    │   ├── max_pool_2d.py  # Draws the older 2D max pooling diagram.
    │   ├── maxpool1d.py  # Draws a diagram for 1D max pooling.
    │   ├── maxpool2d.py  # Draws a diagram for 2D max pooling.
    │   ├── mseloss.py  # Draws a diagram for mean squared error loss.
    │   ├── multiheadattention.py  # Draws a diagram for multi-head attention.
    │   ├── normalization.py  # Draws a general normalization diagram.
    │   ├── output.py  # Draws a diagram for the output marker.
    │   ├── self_attention.py  # Draws a self-attention diagram.
    │   ├── sigmoid.py  # Draws a diagram for sigmoid.
    │   └── softmax.py  # Draws a diagram for softmax.
    ├── canvas_update/  # Helpers for refreshing the workflow canvas.
    │   ├── __init__.py  # Marks this folder as a Python package.
    │   ├── collect_output_shapes.py  # Collects the inferred output shape of each module.
    │   ├── constants.py  # Defines shared canvas layout and error settings.
    │   ├── create_module_blocks.py  # Creates blocks for the workflow modules.
    │   ├── draw_connection.py  # Draws a line between two module ports.
    │   ├── draw_connections.py  # Draws connections across the workflow and marks invalid links.
    │   ├── fit_scene.py  # Sets the scene bounds to fit its contents.
    │   ├── format_shape.py  # Formats tensor dimensions for canvas labels.
    │   ├── layout_module_blocks.py  # Positions module blocks in order.
    │   ├── merge_shape_error_states.py  # Combines shape errors with existing canvas error states.
    │   ├── prepare_scene.py  # Clears the canvas before redrawing it.
    │   └── update_parameter_card.py  # Refreshes the parameter card for the selected block.
    ├── module_parameter_card/  # Parameter details shown on the canvas.
    │   ├── __init__.py  # Creates a parameter card when the module supports it.
    │   └── card_item.py  # Draws a module's parameter card on the canvas.
    ├── module_parameter_dialog/  # Dialogs for setting module parameters.
    │   ├── __init__.py  # Looks up the dialog for a module type.
    │   ├── adaptiveavgpool1d.py  # Shows the settings dialog for 1D adaptive average pooling.
    │   ├── adaptiveavgpool2d.py  # Shows the settings dialog for 2D adaptive average pooling.
    │   ├── base_dialog.py  # Shares layout and validation behavior across parameter dialogs.
    │   ├── batchnorm1d.py  # Shows the settings dialog for 1D batch normalization.
    │   ├── batchnorm2d.py  # Shows the settings dialog for 2D batch normalization.
    │   ├── conv1d.py  # Shows the settings dialog for 1D convolution.
    │   ├── conv1d_extra_parameters.py  # Defines and reads extra 1D convolution settings.
    │   ├── conv1d_validation.py  # Checks settings for 1D convolution.
    │   ├── conv2d.py  # Shows the settings dialog for 2D convolution.
    │   ├── conv2d_extra_parameters.py  # Defines and reads extra 2D convolution settings.
    │   ├── conv2d_validation.py  # Checks settings for 2D convolution.
    │   ├── crossentropyloss.py  # Shows the settings dialog for cross-entropy loss.
    │   ├── dropout.py  # Shows the settings dialog for dropout.
    │   ├── dropout2d.py  # Shows the settings dialog for channel-wise dropout.
    │   ├── extra_parameters_widget.py  # Provides controls for adding or removing optional settings.
    │   ├── flatten.py  # Shows the settings dialog for flattening.
    │   ├── input_layer.py  # Shows the settings dialog for the input layer.
    │   ├── l1loss.py  # Shows the settings dialog for mean absolute error loss.
    │   ├── layer_norm.py  # Shows the settings dialog for layer normalization.
    │   ├── linear.py  # Shows the settings dialog for a fully connected layer.
    │   ├── lstm.py  # Shows the settings dialog for an LSTM layer.
    │   ├── lstm_extra_parameters.py  # Defines and reads extra LSTM settings.
    │   ├── lstm_validation.py  # Checks settings for LSTM layers.
    │   ├── maxpool1d.py  # Shows the settings dialog for 1D max pooling.
    │   ├── maxpool2d.py  # Shows the settings dialog for 2D max pooling.
    │   ├── mseloss.py  # Shows the settings dialog for mean squared error loss.
    │   ├── multiheadattention.py  # Shows the settings dialog for multi-head attention.
    │   ├── output.py  # Shows the output marker dialog.
    │   ├── relu.py  # Shows the settings dialog for ReLU.
    │   ├── sigmoid.py  # Shows the settings dialog for sigmoid.
    │   ├── softmax.py  # Shows the settings dialog for softmax.
    │   └── validators.py  # Parses positive integer settings.
    ├── module_parameter_editor/  # Opens dialogs and applies changes to existing modules.
    │   ├── __init__.py  # Finds and runs the editor for a module.
    │   ├── adaptiveavgpool1d.py  # Opens the editor for 1D adaptive average pooling and applies changes.
    │   ├── adaptiveavgpool2d.py  # Opens the editor for 2D adaptive average pooling and applies changes.
    │   ├── batchnorm1d.py  # Opens the editor for 1D batch normalization and applies changes.
    │   ├── batchnorm2d.py  # Opens the editor for 2D batch normalization and applies changes.
    │   ├── conv1d.py  # Opens the editor for 1D convolution and applies changes.
    │   ├── conv2d.py  # Opens the editor for 2D convolution and applies changes.
    │   ├── crossentropyloss.py  # Opens the editor for cross-entropy loss and applies changes.
    │   ├── dropout.py  # Opens the editor for dropout and applies changes.
    │   ├── dropout2d.py  # Opens the editor for channel-wise dropout and applies changes.
    │   ├── flatten.py  # Opens the editor for flattening and applies changes.
    │   ├── input_layer.py  # Opens the editor for the input layer and applies changes.
    │   ├── l1loss.py  # Opens the editor for mean absolute error loss and applies changes.
    │   ├── layer_norm.py  # Opens the editor for layer normalization and applies changes.
    │   ├── linear.py  # Opens the editor for a fully connected layer and applies changes.
    │   ├── lstm.py  # Opens the editor for an LSTM layer and applies changes.
    │   ├── maxpool1d.py  # Opens the editor for 1D max pooling and applies changes.
    │   ├── maxpool2d.py  # Opens the editor for 2D max pooling and applies changes.
    │   ├── mseloss.py  # Opens the editor for mean squared error loss and applies changes.
    │   ├── multiheadattention.py  # Opens the editor for multi-head attention and applies changes.
    │   ├── output.py  # Opens the editor for the output marker and applies changes.
    │   ├── relu.py  # Opens the editor for ReLU and applies changes.
    │   ├── sigmoid.py  # Opens the editor for sigmoid and applies changes.
    │   └── softmax.py  # Opens the editor for softmax and applies changes.
    ├── module_parameter_summary/  # Short descriptions of module settings.
    │   ├── __init__.py  # Picks a summary formatter for the module.
    │   ├── adaptiveavgpool1d.py  # Summarizes the settings for 1D adaptive average pooling.
    │   ├── adaptiveavgpool2d.py  # Summarizes the settings for 2D adaptive average pooling.
    │   ├── batchnorm1d.py  # Summarizes the settings for 1D batch normalization.
    │   ├── batchnorm2d.py  # Summarizes the settings for 2D batch normalization.
    │   ├── conv1d.py  # Summarizes the settings for 1D convolution.
    │   ├── conv2d.py  # Summarizes the settings for 2D convolution.
    │   ├── crossentropyloss.py  # Summarizes the settings for cross-entropy loss.
    │   ├── dropout.py  # Summarizes the settings for dropout.
    │   ├── dropout2d.py  # Summarizes the settings for channel-wise dropout.
    │   ├── flatten.py  # Summarizes the settings for flattening.
    │   ├── generic.py  # Formats the stored value as a short summary.
    │   ├── input_layer.py  # Summarizes the settings for the input layer.
    │   ├── l1loss.py  # Summarizes the settings for mean absolute error loss.
    │   ├── layer_norm.py  # Summarizes the settings for layer normalization.
    │   ├── linear.py  # Summarizes the settings for a fully connected layer.
    │   ├── lstm.py  # Summarizes the settings for an LSTM layer.
    │   ├── maxpool1d.py  # Summarizes the settings for 1D max pooling.
    │   ├── maxpool2d.py  # Summarizes the settings for 2D max pooling.
    │   ├── mseloss.py  # Summarizes the settings for mean squared error loss.
    │   ├── multiheadattention.py  # Summarizes the settings for multi-head attention.
    │   ├── output.py  # Provides the output marker label.
    │   ├── relu.py  # Summarizes the settings for ReLU.
    │   ├── sigmoid.py  # Summarizes the settings for sigmoid.
    │   └── softmax.py  # Summarizes the settings for softmax.
    ├── pages/  # Page package placeholder.
    │   └── __init__.py  # Marks this folder as a Python package.
    └── widgets/  # Widget package placeholder.
        └── __init__.py  # Marks this folder as a Python package.
```

</details>
