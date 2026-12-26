def update_workflow_summary(window):
    window.workflow_summary.setText(
        window.workflow.summary()
    )