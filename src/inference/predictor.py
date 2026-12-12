"""推理后端：从运行目录重建模型、载入权重，做预测与数据划分复现评估（不依赖 Qt）。

重建方式与训练完全一致：workflow_from_dict + build_model（取模型，丢弃 loss_fn），
保证权重键与结构对得上。输入 X 必须已是模型输入布局（与 DataBundle 的 X 相同，
如 MNIST image 为 (N,1,28,28)、feature_vector 为 (N,784)），float32。
"""
import random
from pathlib import Path

import numpy as np
import torch

from core import paths
from core.model_builder import build_model
from core.training_plan import get_typed_training, workflow_from_dict
from core.loss_wrappers import PROBABILITIES
from training import artifacts
from training.data.base import load_bundle
from training.evaluation import confusion_matrix, regression_metrics

WEIGHTS_BEST = "best"
WEIGHTS_LAST = "last"
SPLITS = ("train", "val", "test")


class InferenceError(Exception):
    """推理准备或执行失败（缺文件、权重与结构不匹配等），消息可直接展示给用户。"""


class Predictor:
    def __init__(self, run_dir, weights=WEIGHTS_BEST):
        if weights not in (WEIGHTS_BEST, WEIGHTS_LAST):
            raise ValueError(f"weights 必须是 {WEIGHTS_BEST!r} 或 {WEIGHTS_LAST!r}")
        self.run_dir = Path(run_dir)
        self.weights = weights

        try:
            self.plan = artifacts.load_run_plan(self.run_dir)
        except Exception as exc:
            raise InferenceError(f"无法读取 plan.json：{exc}") from exc
        self.data_meta = artifacts.load_data_meta(self.run_dir) or {}
        self.metrics = artifacts.load_metrics(self.run_dir) or {}
        self.normalization = self.data_meta.get("normalization") or {}

        try:
            self.model, loss_fn = build_model(
                workflow_from_dict(self.plan["workflow"]))
        except Exception as exc:
            raise InferenceError(f"模型重建失败：{exc}") from exc

        self.outputs_are_probs = (
            getattr(self.model, "output_kind", None) == PROBABILITIES)
        
        self.is_cls = isinstance(loss_fn, torch.nn.CrossEntropyLoss)
        self.task = "cls" if self.is_cls else "reg"
        self.loss_name = type(loss_fn).__name__
        self.num_classes = (int(self.data_meta.get("num_classes") or 0) or None
                            if self.is_cls else None)
        names = self.data_meta.get("class_names") or None
        self.class_names = (
            [str(n) for n in names]
            if names and self.num_classes and len(names) == self.num_classes
            else None)

        self.trained_epoch = self._load_weights()
        self.model.eval()

    # ---------- 权重 ----------
    def _load_weights(self):
        if self.weights == WEIGHTS_LAST:
            path = self.run_dir / paths.LAST_CHECKPOINT_FILE
        else:
            path = self.run_dir / paths.BEST_WEIGHTS_FILE
        if not path.is_file():
            raise InferenceError(f"找不到权重文件：{path}")
        try:
            if self.weights == WEIGHTS_LAST:
                checkpoint = artifacts.load_last_checkpoint(self.run_dir)
                self.model.load_state_dict(checkpoint["model_state_dict"])
                return checkpoint.get("epoch")
            artifacts.load_best_weights(self.run_dir, self.model)
            return self.metrics.get("best_epoch")
        except RuntimeError as exc:
            raise InferenceError(
                f"权重与模型结构不匹配（运行目录的 workflow 与权重不是同一次训练？）：{exc}"
            ) from exc

    # ---------- 信息 ----------
    def summary(self):
        return {
            "run_dir": str(self.run_dir),
            "weights": self.weights,
            "trained_epoch": self.trained_epoch,
            "task": self.task,
            "loss": self.loss_name,
            "num_classes": self.num_classes,
            "class_names": self.class_names,
            "x_shape": self.data_meta.get("x_shape"),
            "output_kind": ("probabilities" if self.outputs_are_probs else "logits"),
            "params": sum(p.numel() for p in self.model.parameters()),
        }

    # ---------- 预测 ----------
    def predict(self, X, batch_size=256):
        """X 须带批维、已是模型输入布局。分类返回 logits/probs/pred，回归返回 pred。"""
        X = np.ascontiguousarray(np.asarray(X), dtype=np.float32)
        outputs = []

        try:
            with torch.no_grad():
                for start in range(0, len(X), int(batch_size)):
                    batch = torch.from_numpy(X[start:start + int(batch_size)])
                    outputs.append(self.model(batch).cpu().numpy())
        except RuntimeError as exc:
            raise InferenceError(f"输入形状与模型不匹配：{exc}") from exc
        
        out = (np.concatenate(outputs) if outputs
               else np.zeros((0,), dtype=np.float32))
        
        if not self.is_cls:
            return {"pred": out}
        if self.outputs_are_probs:
            probs = out
            logits = np.log(np.clip(out, 1e-12, None))
        else:
            logits = out
            shifted = out - out.max(axis=-1, keepdims=True)
            exp = np.exp(shifted)
            probs = exp / exp.sum(axis=-1, keepdims=True)
            
        return {"logits": logits, "probs": probs, "pred": probs.argmax(axis=-1)}

    # ---------- 划分复现评估 ----------
    def evaluate_split(self, split="test", batch_size=256):
        """按 plan 里的数据声明复现划分，评估指定折；该折为空返回 None。"""
        if split not in SPLITS:
            raise ValueError(f"split 必须是 {SPLITS}")
        seed = get_typed_training(self.plan).get("seed")
        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
        bundle = load_bundle(self.plan["data_source"])
        X = getattr(bundle, f"{split}_X")
        y = getattr(bundle, f"{split}_y")
        if X is None or len(X) == 0:
            return None

        result = self.predict(X, batch_size)
        if self.is_cls:
            y_true = np.asarray(y).reshape(len(y)).astype(np.int64)
            y_pred = result["pred"]
            n_cls = self.num_classes or int(max(y_true.max(), y_pred.max())) + 1
            return {
                "split": split, "n": int(len(y_true)), "task": "cls",
                "acc": float((y_pred == y_true).mean()),
                "confusion": confusion_matrix(y_true, y_pred, n_cls).tolist(),
                "class_names": self.class_names,
                "y_true": y_true, "y_pred": y_pred, "probs": result["probs"],
            }
        y_true = np.asarray(y, dtype=np.float32).reshape(-1)
        y_pred = result["pred"].reshape(-1)
        if y_true.size != y_pred.size:
            raise InferenceError(
                f"输出元素数 {y_pred.size} 与标签元素数 {y_true.size} 不一致")
        report = {"split": split, "n": int(y_true.size), "task": "reg",
                  "y_true": y_true, "y_pred": y_pred}
        report.update(regression_metrics(y_true, y_pred))
        return report