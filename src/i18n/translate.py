from PySide6.QtCore import QCoreApplication


def T(text, *args):
    """翻译图表等非控件文字；有参数时按 {} 占位符填入。"""
    result = QCoreApplication.translate("MainWindow", text)
    return result.format(*args) if args else result