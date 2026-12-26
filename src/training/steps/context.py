"""训练过程共享的上下文：run_training 创建一个，各步骤函数读写它。"""
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional


@dataclass
class TrainContext:
    # 调用方传入
    plan: dict
    run_dir: Path
    progress_cb: Optional[Callable] = None
    cancel_check: Optional[Callable] = None
    batch_cb: Optional[Callable] = None

    # 计划解析
    training: dict = field(default_factory=dict)
    ext: dict = field(default_factory=dict)
    resume: dict = field(default_factory=dict)

    # 数据与模型
    bundle: Any = None
    model: Any = None
    loss_fn: Any = None
    is_cls: bool = False
    task_type: Optional[str] = None
    num_classes: Optional[int] = None
    class_names: Optional[list] = None
    batch_size: int = 16

    # 优化与数据加载
    optimizer: Any = None
    scheduler: Any = None
    train_loader: Any = None
    val_loader: Any = None

    # 续训
    start_epoch: int = 0
    resumed_from: Optional[dict] = None
    prior_epochs: list = field(default_factory=list)
    prior_confusion: list = field(default_factory=list)

    # 训练循环状态
    epochs: int = 10
    patience: Optional[int] = None
    restore_best: bool = True
    keep_per_epoch: bool = False
    best_val: float = float("inf")
    best_state: Optional[dict] = None
    last_state: Optional[dict] = None
    best_epoch: int = 0
    best_val_confusion: Optional[list] = None
    epochs_since_best: int = 0
    epoch_records: list = field(default_factory=list)
    confusion_per_epoch: list = field(default_factory=list)
    completed: int = 0
    aborted: bool = False

    # 结果
    test_result: Optional[dict] = None
    metrics: Optional[dict] = None