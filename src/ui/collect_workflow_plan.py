"""汇总三个页面的参数与画布工作流，组装并校验训练计划。

返回 (plan, errors)：errors 非空时 plan 为 None。
"""
import inspect

from core.training_plan import assemble_plan, validate_plan, workflow_to_dict
from ui.build_sample_input_page import collect_data_source_params
from ui.build_input_definition_page import collect_input_definition_params
from ui.build_training_params_page import collect_training_params


def collect_workflow_plan(window):
    data_source = collect_data_source_params(window)
    input_definition = collect_input_definition_params(window)
    training = collect_training_params(window)
    workflow_dict = workflow_to_dict(window.workflow)

    available = {
        "data_source": data_source,
        "input_definition": input_definition,
        "training": training,
        "workflow": workflow_dict,
    }

    params = inspect.signature(assemble_plan).parameters
    missing = [
        name for name, p in params.items()
        if p.default is inspect.Parameter.empty
        and p.kind in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY)
        and name not in available
    ]
    if missing:
        raise TypeError(
            "assemble_plan 需要的参数名与 collect_workflow_plan 不匹配: "
            + ", ".join(missing)
        )
    kwargs = {k: v for k, v in available.items() if k in params}
    plan = assemble_plan(**kwargs)

    window.studio.extend(plan)
    errors = validate_plan(plan)
    errors = list(errors) if errors else []
    if errors:
        return None, errors
    return plan, []