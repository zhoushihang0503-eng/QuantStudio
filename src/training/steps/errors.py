class TrainingCancelled(Exception):
    """用户取消训练（且没有任何完整轮次可保存）。"""