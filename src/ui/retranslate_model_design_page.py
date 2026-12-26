from ui.build_model_design_page import (
    _add_registry_modules,
)

def retranslate_model_design_page(window):
    window.module_tree.clear()

    _add_registry_modules(
        window.module_tree
    )