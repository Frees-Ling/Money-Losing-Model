"""训练会话管理：统一输出目录（每次单独文件夹）+ CSV 记录 + 实时面板 + 自动报告。

每次训练运行会创建独立目录:
    out/reports/<训练名>_<时间戳>/
        ├── train_log.csv       # 全部指标（逐 step）
        ├── summary.md          # 汇总表格
        ├── full_table.md       # 明细表格
        └── curve_*.png         # 各指标曲线图

用法:
    from viz.session import TrainingSession
    sess = TrainingSession("监督训练")
    for step in range(total):
        sess.log(step=step, epoch=0, metrics={"loss": l, "acc": a, "lr": lr})
    sess.finish()   # 停止面板 + 生成报告
"""

import csv
import os
import time


def make_dir(name: str, base="out/reports"):
    """创建带时间戳的独立输出目录。"""
    ts = time.strftime("%Y%m%d_%H%M%S")
    d = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                     base, f"{name}_{ts}")
    os.makedirs(d, exist_ok=True)
    return d


class TrainingSession:
    def __init__(self, name: str, total_steps: int, metrics_keys: list = None,
                 base="out/reports", offset: int = 0):
        self.name = name
        self.out_dir = make_dir(name, base)
        self.csv_path = os.path.join(self.out_dir, "train_log.csv")
        self.resource_path = os.path.join(self.out_dir, "resource.csv")
        self.metrics_keys = metrics_keys or []
        self.start_time = time.time()
        self._live = None
        self._total = total_steps
        self._offset = offset          # 断点续训的初始步数（进度条用相对步数）
        self._res_every = 10
        self._last_live_ts = 0.0       # 实时面板节流（避免每 batch 都重建面板拖慢训练）
        self._LIVE_MIN_INTERVAL = 0.25  # 面板最多 4 次/秒
        # CSV 头 + 常驻句柄（每步 open/close 文件在 Windows 上开销大，影响训练速度）
        self._fieldnames = ["step"] + (["epoch"] if metrics_keys else []) + metrics_keys
        self._csv_fh = open(self.csv_path, "w", newline="", encoding="utf-8")
        csv.DictWriter(self._csv_fh, fieldnames=self._fieldnames).writeheader()
        self._res_fh = open(self.resource_path, "w", newline="", encoding="utf-8")
        csv.DictWriter(self._res_fh, fieldnames=["step", "gpu_util", "gpu_mem",
                                                 "cpu", "memory"]).writeheader()

    @property
    def live(self):
        if self._live is None:
            from viz.live import LiveMonitor
            self._live = LiveMonitor(total_steps=self._total, title=self.name)
            self._live.start()
        return self._live

    def log(self, step, metrics: dict, epoch=None):
        row = {"step": step}
        if epoch is not None and "epoch" in self._fieldnames:
            row["epoch"] = epoch
        # 只写声明过的指标列，多余 key 忽略（防止 key 不一致导致训练崩掉）
        for k, v in metrics.items():
            if k in self._fieldnames:
                row[k] = v
        # 常驻句柄写 CSV（避免每步 open/close 拖慢训练）
        csv.DictWriter(self._csv_fh, fieldnames=self._fieldnames).writerow(row)
        self._csv_fh.flush()
        # 实时面板节流：只刷新到 4 次/秒，避免每 batch 重建面板（含资源采样）拖垮 GPU 利用率
        now = time.time()
        if now - self._last_live_ts >= self._LIVE_MIN_INTERVAL:
            self._last_live_ts = now
            # 进度条用相对步数（offset 后从 0 开始），避免断点续训显示 100%
            self.live.update(step=step - self._offset, epoch=epoch, metrics=metrics)
        # 定期采样资源写入 resource.csv
        if step % self._res_every == 0:
            self._log_resource(step)

    def _log_resource(self, step):
        import psutil
        from viz.live import gpu_info
        g = gpu_info()
        g_util = g[2] if g else 0.0
        g_mem = g[0] if g else 0.0
        cpu = psutil.cpu_percent(interval=None)
        mem = psutil.virtual_memory().percent
        csv.DictWriter(self._res_fh, fieldnames=["step", "gpu_util", "gpu_mem",
                                                 "cpu", "memory"]).writerow(
            {"step": step, "gpu_util": round(g_util, 1), "gpu_mem": round(g_mem, 1),
             "cpu": round(cpu, 1), "memory": round(mem, 1)})
        self._res_fh.flush()

    def line(self, text):
        self.live.log_line(text)

    def finish(self, title=None, model_path=None, actions_npz=None):
        """停止面板并生成全面图表报告。"""
        # 关闭常驻 CSV 句柄
        try:
            self._csv_fh.close()
        except Exception:
            pass
        try:
            self._res_fh.close()
        except Exception:
            pass
        if self._live:
            self._live.stop()
        from viz.report import generate_all
        generate_all(self.out_dir, title=title or f"{self.name} 训练分析",
                     train_csv=self.csv_path, resource_csv=self.resource_path,
                     actions_npz=actions_npz, model_path=model_path)
        print(f"\n📁 报告输出目录: {self.out_dir}")
        return self.out_dir
