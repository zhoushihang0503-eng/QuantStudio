"""训练启动入口：汇总计划 → 保存 → 后台线程训练 → 日志与状态栏反馈。



日志内容：每轮训练/验证 loss 与指标、验证集混淆矩阵（分类任务）或
MAE/R²（回归任务）；训练结束后输出测试集结果。
入口：start_training（新训练）、resume_training（从已有运行的权重继续）、
stop_training（中止并保存上一轮完整训练后的结果）。
"""
import traceback
from datetime import datetime
from functools import wraps



from PySide6.QtGui import QFontDatabase



from i18n.translate import T
from training.artifacts import create_run, save_run_plan
from training.evaluation import format_confusion_matrix
from training.worker import TrainingWorker
from ui.build_training_result_page import set_result_available, show_process_view
from ui.collect_workflow_plan import collect_workflow_plan



METRIC_ORDER = ("loss", "acc", "mae", "mse", "rmse", "r2")




from ui.events import clean,show


def start_training(window):
    if _is_training(window) or getattr(window,"preparing",False):return
    window.log_dock.show()
    try:
        _start_training(window)
    except Exception as exc:
        show(window,"invalid",clean(window,exc))
        if str(exc).startswith("Model Design"):window.studio.focus_error(str(exc))


def resume_training(window):
    """继续训练按钮：选择已有运行 → 设置选项 → 用其权重与训练参数继续训练。"""
    try:
        _resume_training(window)
    except Exception:
        _restore_button(window)
        _log(window, T("启动继续训练时出现异常："))
        _log_block(window, traceback.format_exc().rstrip())
        window.statusBar().showMessage(T("启动继续训练失败，详见日志面板"))




def _start_training(window):
    if _is_training(window) or getattr(window,"preparing",False):
        window.statusBar().showMessage(T("已有训练正在进行，请等待完成"))
        return



    from training.preflight import validate
    from ui.save_run_dialog import location
    from core.paths import get_runs_root
    plan,errors=collect_workflow_plan(window)
    if errors:raise ValueError(" ".join(errors))
    output=plan["training"].get("output_dir")
    if output:location(get_runs_root(),output)
    window.preparing=True
    window.studio.notice.clear()
    show(window,"preparing")
    def done(fingerprint,error):
        window.preparing=False
        if error:
            show(window,"invalid",clean(window,error))
            if str(error).startswith(('Model Design','Input expects','Scalar regression','Add a trainable')):
                window.studio.focus_error(str(error))
                return
            window.workflow_tabs.setCurrentIndex(1)
            window.studio.notice.setText(clean(window,error))
            window.numpy_x_key_input.setFocus()
            return
        try:
            current=collect_workflow_plan(window)[0]
            if not current or any(current[k]!=plan[k] for k in ("data_source","training","workflow","task","loss","grad_interval","flush_denormal","live_batches")):
                show(window,"invalid","Settings changed. Run again.")
                return
            plan["data_fingerprint"]=fingerprint
            _launch_training(window,plan)
        except Exception as exc:show(window,"invalid",clean(window,exc))
    window.studio.jobs.launch("check",lambda:validate(plan),done)


def _resume_training(window):
    if _is_training(window) or getattr(window,"preparing",False):
        window.statusBar().showMessage(T("已有训练正在进行，请等待完成"))
        return



    from ui.resume_dialog import ask_resume_options
    options = ask_resume_options(window)
    if options is None:
        return
    _launch_training(window, options["plan"], resume=options)




def _launch_training(window, plan, resume=None):
    """新训练与继续训练共用：建 run 目录、保存计划、启动后台线程。"""
    # output_dir = str((plan.get("training") or {}).get("output_dir") or "").strip()
    # run_dir = create_run(plan.get("name") or None, output_dir or None)
    run_dir = create_run(plan.get("name") or None)
    window.active_output=plan["training"].get("output_dir","")
    window.last_run_dir = str(run_dir)
    save_run_plan(run_dir, plan)
    _log(window, T("训练计划已保存：{}", run_dir))
    if resume:
        for line in resume["note"]:
            _log(window, line)



    total_epochs = plan["training"]["epochs"]
    window._training_total_epochs = total_epochs
    module_count = len(plan["workflow"]["modules"])
    start_text = (T("继续训练：共 {} 个模块，epochs={}，batch_size={}")
                  if resume else T("开始训练：共 {} 个模块，epochs={}，batch_size={}"))
    _log(window, start_text.format(
        module_count, total_epochs, plan["training"]["batch_size"]))



    _chart_call(window, "reset")
    
    if resume:
        loaded = _chart_call(window, "show_run", resume["parent_run_dir"])
        if loaded:
            _log(window, T("  已载入来源运行的训练轨迹：{} 轮", loaded))
        else:
            _log(window, T("  来源运行没有可读取的逐轮记录，训练过程图只显示本次新训练的轮次"))


    _results_call(window, "clear")
    show_process_view(window)
    set_result_available(window, False)



    window.training_worker = TrainingWorker(plan, run_dir)
    window.training_worker.epoch_finished.connect(
        lambda epoch, m: _on_epoch(window, epoch, m)
    )
    window.training_worker.finished_ok.connect(
        lambda summary: _on_finished(window, summary)
    )
    window.training_worker.failed.connect(
        lambda message: _on_failed(window, message)
    )
    window.last_speed=''
    window.training_worker.batch_progress.connect(
        lambda data: _on_batch(window, data)
    )



    window.train_button.setEnabled(False)
    window.train_button.setText(T("训练中…"))
    _set_resume_button(window, False)
    _set_stop_button(window, True)
    window.statusBar().showMessage(T("训练进行中"))
    window.workflow_tabs.setCurrentWidget(window.training_result_page)
    window.studio.launch.setEnabled(False)
    window.results_train_button.setEnabled(False)
    window.training_worker.finished.connect(lambda:window.studio.launch.setEnabled(True))
    window.training_worker.finished.connect(lambda:window.results_train_button.setEnabled(True))
    window.training_worker.start()




def _is_training(window):
    worker = getattr(window, "training_worker", None)
    return worker is not None and worker.isRunning()




def stop_training(window):
    """中止按钮：通知 worker 停止；trainer 会在当前 batch 结束后保存已完成轮次的结果。"""
    worker = getattr(window, "training_worker", None)
    if worker is None or not worker.isRunning():
        return
    worker.cancel()
    _set_stop_button(window, False, T("中止中…"))
    window.statusBar().showMessage(T("正在中止训练…"))
    window.training_status_label.setText(T("正在中止，保存已完成轮次的结果…"))
    _log(window, T("收到中止请求：当前批次结束后停止，并保存上一轮完整训练后的结果"))




def _guard(func):
    """槽函数内的异常写入日志面板，并恢复按钮，避免静默失败。"""
    @wraps(func)
    def wrapper(window, *args, **kwargs):
        try:
            return func(window, *args, **kwargs)
        except Exception:
            _restore_button(window)
            _log(window, T("界面处理 {} 时出现异常：", func.__name__))
            _log_block(window, traceback.format_exc().rstrip())
    return wrapper




def _on_batch(window, data):
    """批内进度：只刷新图表和状态文字，不写日志。"""
    import time
    window.batch_lag=1000*(time.monotonic()-data.get('sent',time.monotonic()))
    if window.batch_lag>350 and data['batch']!=data['n_batches']:return
    _chart_call(window, "update_batch", data)
    total = getattr(window, "_training_total_epochs", None)
    try:
        window.training_status_label.setText(
            T("训练中：epoch {}/{} · batch {}/{}",
              data['epoch'], total, data['batch'], data['n_batches'])+'  '+getattr(window,'last_speed',''))
    except Exception:
        pass




@_guard
def _on_epoch(window, epoch, metrics):
    total = getattr(window, "_training_total_epochs", None)
    head = f"epoch {epoch}/{total}" if total else f"epoch {epoch}"



    parts = []
    train_text = _format_group(metrics, "train")
    val_text = _format_group(metrics, "val")
    if train_text:
        parts.append(f"train {train_text}")
    if val_text:
        parts.append(f"val {val_text}")
    if not parts:
        parts.append(_format_plain(metrics))
    if isinstance(metrics.get("lr"), (int, float)):
        parts.append(f"lr={metrics['lr']:.2e}")



    if 'batch_ms' in metrics:
        if hasattr(window,'batch_lag'):
            parts.append(f"UI {window.batch_lag:.0f} ms")
        parts.append('Batch {batch_ms:.2f} ms · P95 {batch_p95_ms:.2f} ms · {samples_s:.0f}/s · Optimizer {optimizer_ms:.2f} ms · Adam subnormal {exp_avg_subnormal}'.format(**metrics))
        window.last_speed='{batch_ms:.2f} ms/batch  ·  {samples_s:.0f}/s'.format(**metrics)
    _log(window, head + " | " + " | ".join(parts))



    confusion = metrics.get("val_confusion")
    if confusion is not None:
        _log_block(
            window,
            T("  验证集混淆矩阵：") + "\n"
            + _indent(format_confusion_matrix(
                confusion, metrics.get("class_names"), zh=window.studio.zh))
        )



    _chart_call(window, "update_epoch", epoch, metrics)
    window.training_status_label.setText(head)



def _relocate_run(window, summary):
    """训练结束：弹窗确认保存位置，把时间戳运行目录移动到所选目录下；取消或失败保持原位。"""
    try:
        from core.paths import get_known_roots, get_runs_root
        from ui.save_run_dialog import ask_and_move_run
        field = getattr(window, "output_dir_input", None)
        default_dir = getattr(window,"active_output","")
        if not default_dir:
            roots = get_known_roots()
            default_dir = str(roots[0]) if roots else str(get_runs_root())
        new_dir, message = ask_and_move_run(window, summary["run_dir"], default_dir)
        summary["run_dir"] = str(new_dir)
        window.last_run_dir = str(new_dir)
        _log(window, message)
    except Exception:
        _log(window, T("选择保存位置时出错，运行目录保留在默认位置："))
        _log_block(window, traceback.format_exc().rstrip())



@_guard
def _on_finished(window, summary):
    _restore_button(window)
    if not getattr(window,"closing",False): _relocate_run(window, summary)
    best_val = summary.get("best_val")
    aborted = summary.get("aborted")
    title = (T("训练已中止（已保存上一轮完整训练后的结果）")
             if aborted else T("训练完成"))
    start = summary.get("start_epoch") or 0
    count_text = T("共 {} 轮", summary['epochs_run'])
    
    if start:
        count_text += T("（本次继续训练 {} 轮）", summary['epochs_run'] - start)
    line = T("{}：{}，最佳轮次 {}", title, count_text, summary['best_epoch'])
    if best_val is not None:
        line += T("，最佳验证损失 {}", f"{best_val:.4f}")
    _log(window, line)



    test = summary.get("test")
    if test:
        text = _format_group(test, "")
        if test.get("per_output"):
            text+=(" · 模型尺度，原单位见结果页" if window.studio.zh else " · model scale, see results for per-output units")
        _log(window, T("测试集结果：{}", text) if text else T("测试集结果："))
        if test.get("confusion") is not None:
            _log_block(
                window,
                T("  测试集混淆矩阵：") + "\n"
                + _indent(format_confusion_matrix(
                    test["confusion"],
                    test.get("class_names") or summary.get("class_names"), zh=window.studio.zh))
            )
    elif "test" in summary:
        _log(window, T("测试集：本次划分没有测试集，未评估"))



    _chart_call(window, "finish", summary)
    if getattr(window,"closing",False):return
    _results_call(window, "set_run", summary["run_dir"])
    set_result_available(window, True)
    _save_report_images(window, summary["run_dir"])
    _select_inference_run(window, summary["run_dir"])
    
    window.training_status_label.setText(
        T("训练已中止，可点击“训练结果”查看") if aborted
        else T("训练完成，可点击“训练结果”查看"))
    if summary.get('stopped_early'):
        fmt='提前停止于第 {} 轮 · 最佳轮次 {}' if window.studio.zh else 'Early stop at epoch {} · Best epoch {}'
        window.training_status_label.setText(fmt.format(summary['epochs_run'],summary['best_epoch']))
    _log(window, T("产物目录：{}", summary['run_dir']))
    window.statusBar().showMessage(T("训练已中止") if aborted else T("训练完成"))




@_guard
def _on_failed(window, message):
    _restore_button(window)
    if message=="cancelled":show(window,"stopped")
    else:show(window,"failed",clean(window,message))


def _format_group(data, prefix):
    """prefix='train'/'val' 时读取 train_loss 等键；空串时读取无前缀键。"""
    items = []
    for name in METRIC_ORDER:
        key = f"{prefix}_{name}" if prefix else name
        value = data.get(key)
        if isinstance(value, (int, float)):
            items.append(f"{name}={value:.4f}")
    return " ".join(items)




def _format_plain(metrics):
    items = []
    for key, value in metrics.items():
        if key in ("epoch", "val_confusion", "class_names"):
            continue
        if isinstance(value, float):
            items.append(f"{key}={value:.4f}")
        elif isinstance(value, (int, str)):
            items.append(f"{key}={value}")
    return " ".join(items)




def _indent(text, prefix="  "):
    return "\n".join(prefix + line for line in text.split("\n"))




def _restore_button(window):
    window.train_button.setEnabled(True)
    window.train_button.setText(T("开始训练"))
    _set_resume_button(window, True)
    _set_stop_button(window, False)




def _set_stop_button(window, enabled, text=None):
    button = getattr(window, "stop_training_button", None)
    if button is not None:
        button.setEnabled(enabled)
        button.setText(text or T("中止训练"))




def _set_resume_button(window, enabled):
    button = getattr(window, "resume_training_button", None)
    if button is not None:
        button.setEnabled(enabled)




def _widget_call(window, attr, method, *args):
    """调用图表/结果视图接口；出错只写日志，不影响训练本身。"""
    widget = getattr(window, attr, None)
    if widget is None:
        return None
    try:
        return getattr(widget, method)(*args)
    except Exception:
        _log(window, T("{}.{} 出错：", attr, method))
        _log_block(window, traceback.format_exc().rstrip())
        return None




def _chart_call(window, method, *args):
    return _widget_call(window, "training_charts", method, *args)




def _results_call(window, method, *args):
    return _widget_call(window, "training_results", method, *args)


def _save_report_images(window, run_dir):
    """训练结束后把训练过程图和结果图保存到 <run_dir>/reports/；失败不影响训练结果。"""
    try:
        from ui.save_training_images import save_training_images
        save_training_images(window, run_dir)
    except Exception as exc:
        print(f"保存训练图片失败：{exc}")


def _select_inference_run(window, run_dir):
    """训练结束后让推理页刷新并选中这次运行；失败不影响训练结果。"""
    try:
        from ui.build_inference_page import select_run
        select_run(window, run_dir)
    except Exception as exc:
        print(f"刷新推理页失败：{exc}")
        
def _ensure_monospace(window):
    if getattr(window, "_log_font_set", False):
        return
    window.log_view.setFont(
        QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont)
    )
    window._log_font_set = True




def _log(window, text):
    from core.privacy import sanitize
    text=sanitize(text)
    _ensure_monospace(window)
    window.log_view.appendPlainText(
        f"[{datetime.now().strftime('%H:%M:%S')}] {text}"
    )




def _log_block(window, text):
    from core.privacy import sanitize
    text=sanitize(text)
    _ensure_monospace(window)
    window.log_view.appendPlainText(text)