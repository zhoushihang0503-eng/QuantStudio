from dataclasses import dataclass, field


@dataclass
class WorkflowModule:
    name: str
    params: dict = field(default_factory=dict)


class Workflow:
    def __init__(self):
        self.modules = []

    def add_module(self, name):
        module = WorkflowModule(name=name)
        self.modules.append(module)
        return module

    def insert_module(self, index: int, name: str) -> WorkflowModule:
        """在指定索引位置插入模块。"""
        if index < 0:
            index = 0

        if index > len(self.modules):
            index = len(self.modules)

        module = WorkflowModule(name=name)
        self.modules.insert(index, module)
        return module

    def replace_module(self, index: int, name: str) -> WorkflowModule:
        """替换指定索引位置的模块。"""
        if index < 0 or index >= len(self.modules):
            raise IndexError("模块索引超出范围")

        module = WorkflowModule(name=name)
        self.modules[index] = module
        return module

    def remove_module(self, index: int) -> None:
        """删除指定索引位置的模块。"""
        if index < 0 or index >= len(self.modules):
            raise IndexError("模块索引超出范围")

        del self.modules[index]

    def clear(self):
        self.modules.clear()

    def get_last_module(self):
        if not self.modules:
            return None
        return self.modules[-1]

    def save_param(self, value):
        current = self.get_last_module()

        if current is None:
            raise ValueError("工作流为空，无法保存参数")

        current.params["value"] = value
        return current

    def summary(self):
        if not self.modules:
            return "工作流：空"

        items = []
        for index, module in enumerate(self.modules, start=1):
            value = module.params.get("value")
            if value in (None, ""):
                items.append(f"{index}. {module.name}")
            else:
                items.append(f"{index}. {module.name}（{value}）")

        return "\n".join(items)