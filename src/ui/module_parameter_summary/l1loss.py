from ui.module_parameter_summary.mseloss import (
    get_mseloss_summary,
)

def get_l1loss_summary(module, **kwargs):
    return get_mseloss_summary(module)