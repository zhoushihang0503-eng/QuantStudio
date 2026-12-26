from PySide6.QtWidgets import QMessageBox
from PySide6.QtCore import QTimer

def guard_close_event(window,event):
    from ui.binding import Job
    if any(j.isRunning() for j in window.findChildren(Job)):
        event.ignore()
        window.closing=True
        QTimer.singleShot(100,window.close)
        return
    if getattr(window,"preparing",False):window.preparing=False
    for key in ('inference_worker','training_worker','preview_worker'):
        worker=getattr(window,key,None)
        if worker and worker.isRunning():
            event.ignore()
            if getattr(window,'closing',False):return
            question='Stop after the current operation and close?' if not window.studio.zh else '结束当前操作后关闭窗口？'
            if QMessageBox.question(window,'QuantStudio',question)!=QMessageBox.Yes:return
            window.closing=True
            if hasattr(worker,'cancel'):worker.cancel()
            worker.requestInterruption()
            def poll():
                if worker.isRunning():QTimer.singleShot(100,poll)
                else:
                    window.closing=False
                    window.close()
            poll()
            return
    if getattr(window.studio,'dirty',False):
        message='Discard unsaved model changes?' if not window.studio.zh else '放弃未保存的模型修改？'
        if QMessageBox.question(window,'QuantStudio',message,QMessageBox.Yes|QMessageBox.No,QMessageBox.No)!=QMessageBox.Yes:
            event.ignore()
            return
    event.accept()