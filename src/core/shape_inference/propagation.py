from dataclasses import dataclass, replace

from core.module_registry import (
    get_module_capability,
    get_module_definition,
    get_module_type_by_display_name,
    has_module_capability,
    is_module_implemented,
)
from core.shape_inference.tensor_shape import (
    TensorShape,
)

@dataclass
class ModuleShapeInfo:
    module_type: str
    input_shape: TensorShape | None
    output_shape: TensorShape | None

def _positive_integer(value, name):
    if type(value) is not int or value <= 0:
        raise ValueError(
            f"{name} must be a positive integer"
        )

    return value

def infer_shape_preserving_output(
    module,
    input_shape,
):
    if input_shape is None:
        raise ValueError(
            "Input shape is required"
        )

    return replace(input_shape)

def propagate_workflow(workflow, last_index=None):
    """Propagate shapes layer by layer, returning the input/output shape of each module without modifying module parameters."""
    modules = workflow.modules

    if last_index is None:
        if not modules:
            return []

        last_index = len(modules) - 1

    if last_index < 0 or last_index >= len(modules):
        raise IndexError(
            "Module index out of range"
        )

    results = []
    shape = None

    for module_index in range(last_index + 1):
        module = modules[module_index]

        module_type = (
            get_module_type_by_display_name(
                module.name
            )
        )
        definition = get_module_definition(
            module_type
        )

        if (
            definition["category"] == "input"
            and module_index != 0
        ):
            raise ValueError(
                "The input layer can only be "
                "at the start of the workflow"
            )

        input_shape = shape

        try:
            shape = _infer_module_output(
                module,
                module_type,
                input_shape,
            )
        except ValueError as error:
            raise ValueError(
                f"Module {module_index + 1} "
                f"({module.name}): {error}"
            ) from error

        results.append(
            ModuleShapeInfo(
                module_type=module_type,
                input_shape=input_shape,
                output_shape=shape,
            )
        )

    return results

def get_output_shape(window, index):
    """Return the output shape of the specified module without modifying module parameters."""
    return propagate_workflow(
        window.workflow,
        index,
    )[-1].output_shape

def _infer_module_output(
    module,
    module_type,
    input_shape,
):
    if not is_module_implemented(
        module_type
    ):
        raise ValueError(
            "This module is not yet "
            "implemented and cannot "
            "perform shape inference"
        )

    if not has_module_capability(
        module_type,
        "shape_inference",
    ):
        raise ValueError(
            "This module is not yet "
            "connected to shape inference"
        )

    inference_function = get_module_capability(
        module_type,
        "shape_inference",
    )

    return inference_function(
        module,
        input_shape,
    )