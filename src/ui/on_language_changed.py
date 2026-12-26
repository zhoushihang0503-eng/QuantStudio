from ui.build_log_panel import retranslate_log_panel

def on_language_changed(
    window,
    index,
):
    language = (
        window.language_selector.itemData(
            index
        )
    )

    window.language_manager.apply_language(
        language
    )

    window.retranslateUi()
    retranslate_log_panel(window)