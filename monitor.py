"""训练进度汇报：统一记录并输出训练指标。

各训练脚本调用 Monitor 定期汇报 loss / 准确率 / 自对弈表现分。
满足"训练时所有数据隔一段时间汇报出来"的需求。

用法:
    from monitor import Monitor
    mon = Monitor(log_file="out/train.log", interval=50)
    mon.log_step(step=100, {"loss": 3.2, "acc": 0.51, "lr": 1e-4})
    mon.summary()
"""

import json
import os
import time
from collections import deque


class Monitor:
    def __init__(self, log_file=None, interval: int = 50):
        self.interval = interval
        self.history = {}
        self.buffer = {}
        self.start = time.time()
        self.log_file = log_file
        if log_file:
            os.makedirs(os.path.dirname(log_file) or ".", exist_ok=True)

    def log_step(self, step: int, metrics: dict):
        for k, v in metrics.items():
            self.history.setdefault(k, []).append(v)
            self.buffer.setdefault(k, 0.0)
            self.buffer[k] += v
        if step % self.interval == 0:
            self._flush(step, prefix="")

    def log_game(self, step: int, metrics: dict):
        """对弈/评估阶段汇报（如表现分、名次）。"""
        self._flush(step, metrics, prefix="[对弈]")

    def _flush(self, step, extra=None, prefix=""):
        line = f"[{time.time()-self.start:7.0f}s] {prefix} step {step}"
        for k, v in (extra or {}).items():
            line += f"  {k} {v:.3f}" if isinstance(v, float) else f"  {k} {v}"
        for k in list(self.buffer):
            avg = self.buffer[k] / self.interval
            line += f"  {k} {avg:.4f}"
            self.buffer[k] = 0.0
        print(line)
        if self.log_file:
            with open(self.log_file, "a", encoding="utf-8") as f:
                f.write(line + "\n")

    def summary(self):
        s = {k: (sum(v) / len(v)) for k, v in self.history.items() if v}
        print("\n=== 训练汇总 ===")
        for k, v in s.items():
            print(f"  {k}: 平均 {v:.4f}, 最后 {self.history[k][-1]:.4f}")
        if self.log_file:
            with open(self.log_file, "a", encoding="utf-8") as f:
                f.write(f"\nSUMMARY {json.dumps(s, ensure_ascii=False)}\n")
        return s
