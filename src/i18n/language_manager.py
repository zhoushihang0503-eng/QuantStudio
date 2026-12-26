import sys
from pathlib import Path


from PySide6.QtCore import QTranslator
from PySide6.QtWidgets import QApplication


def _translation_dir():
    if getattr(sys, "frozen", False):
        base = Path(getattr(sys, "_MEIPASS", Path(sys.executable).parent))
        return base / "i18n"
    return Path(__file__).parent


class LanguageManager:
    def __init__(self):
        self.translator = QTranslator()
        self.current_language = "zh_CN"

    def apply_language(self, language):
        app = QApplication.instance()
        if app is None:
            return

        app.removeTranslator(self.translator)

        if language == "en":
            translation_file = _translation_dir() / "quantstudio_en.qm"
            if translation_file.exists():
                self.translator.load(str(translation_file))
                app.installTranslator(self.translator)

        self.current_language = language