from core.module_registry import (
    MODULE_REGISTRY,
    get_module_definition,
    get_module_type_by_display_name,
)

CATEGORY_NEXT = {
    "input": {
        "core",
        "activation",
        "normalization",
        "regularization",
        "pooling",
        "attention",
        "output",
    },
    "core": {
        "core",
        "activation",
        "normalization",
        "regularization",
        "pooling",
        "attention",
        "output",
    },
    "activation": {
        "core",
        "normalization",
        "regularization",
        "pooling",
        "attention",
        "output",
    },
    "normalization": {
        "core",
        "activation",
        "regularization",
        "pooling",
        "attention",
        "output",
    },
    "regularization": {
        "core",
        "activation",
        "normalization",
        "pooling",
        "attention",
        "output",
    },
    "pooling": {
        "core",
        "activation",
        "normalization",
        "regularization",
        "attention",
        "output",
    },
    "attention": {
        "core",
        "activation",
        "normalization",
        "regularization",
        "attention",
        "output",
    },
    "output": {
        "loss",
    },
    "loss": set(),
}

def get_allowed_next_modules(window):
    workflow_modules = window.workflow.modules

    if not workflow_modules:
        return {
            definition["display_name"]
            for definition in MODULE_REGISTRY.values()
            if definition["category"] == "input"
        }

    last_name = workflow_modules[-1].name

    try:
        last_module_type = (
            get_module_type_by_display_name(
                last_name
            )
        )
    except ValueError:
        return set()

    last_definition = get_module_definition(
        last_module_type
    )

    last_category = last_definition["category"]

    next_categories = CATEGORY_NEXT.get(
        last_category,
        set(),
    )

    return {
        definition["display_name"]
        for definition in MODULE_REGISTRY.values()
        if definition["category"] in next_categories
    }