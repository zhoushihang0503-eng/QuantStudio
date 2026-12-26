from datetime import datetime



from PySide6.QtWidgets import QDialog


from core.shape_inference.propagation import (
    get_output_shape,
)


from core.module_registry import (
    get_module_capability,
    get_module_type_by_display_name,
    has_module_capability,
    is_module_implemented,
)
from ui.module_parameter_dialog import (
    get_parameter_dialog,
)
from ui.update_model_canvas import (
    update_model_canvas,
)



def on_module_selected(window, name):
    module_type = (
        get_module_type_by_display_name(name)
    )


    if not is_module_implemented(
        module_type
    ):
        message = (
            f"{name} 尚未实现，"
            "暂不能添加到工作流"
        )


        window.statusBar().showMessage(
            message
        )
        window.log_view.appendPlainText(
            message
        )


        return


    module = window.workflow.add_module(
        name
    )


    dialog_class = None


    if has_module_capability(
        module_type,
        "parameter_dialog",
    ):
        dialog_class = get_module_capability(
            module_type,
            "parameter_dialog",
        )


    from core.defaults import EXTRA
    if name in EXTRA:
        from ui.extensions import edit
        if not edit(window,module):
            window.workflow.modules.pop()
            return
    if dialog_class is not None:
        accepted = _open_parameter_dialog(
            window,
            module,
            dialog_class,
        )


        if not accepted:
            window.workflow.remove_module(
                len(
                    window.workflow.modules
                )
                - 1
            )


            update_model_canvas(window)


            from ui.events import show
            show(window,"cancel",name)
            return
    window.selected_module_index=len(window.workflow.modules)-1
    update_model_canvas(window)
    from ui.events import show
    show(window,"selected",name,len(window.workflow.modules))


def _open_parameter_dialog(
    window,
    module,
    dialog_class,
):
    previous_output_channels = (
        _get_previous_output_channels(window)
    )


    dialog = dialog_class(
        window,
        module.params,
        previous_output_channels,
    )


    while True:
        if dialog.exec() != (
            QDialog.DialogCode.Accepted
        ):
            return False


        if not dialog.validate(
            previous_output_channels
        ):
            continue


        _save_dialog_parameters(
            window,
            module,
            dialog,
        )


        return True



def _save_dialog_parameters(
    window,
    module,
    dialog,
):
    module.params.update(
        dialog.get_typed_parameters()
    )
    if module.name=='Input':
        module.follow_sample=bool(dialog.detected and module.params==dialog.detected)



def _get_previous_output_channels(window):
    index = (
        len(window.workflow.modules) - 1
    )


    if index <= 0:
        return None


    try:
        previous_shape = get_output_shape(
            window,
            index - 1,
        )
    except (
        ValueError,
        IndexError,
    ) as error:
        message = (
            "获取上一模块输出通道失败："
            f"{error}"
        )


        window.statusBar().showMessage(
            message
        )
        window.log_view.appendPlainText(
            message
        )


        return None


    return previous_shape.channels