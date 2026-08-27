"""训练过程实时可视化面板（rich 实现，彩色区分）。

功能:
    - 训练进度条（epoch / step / 总进度）
    - 实时指标（loss / acc / lr 等，不同颜色）
    - 资源使用（GPU 显存 / GPU 利用率 / CPU / 内存，实时采样）
    - 区分颜色显示：指标按类型着色，资源按占用程度着色

用法:
    from viz.live import LiveMonitor
    live = LiveMonitor(total_steps=1000, title="监督训练")
    live.start()
    for step in range(1000):
        live.update(step=step, epoch=1, metrics={"loss": ..., "acc": ..., "lr": ...})
    live.stop()
"""

import os
import subprocess
import sys
import time

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

import psutil

METRIC_COLORS = {
    "loss": "red",
    "acc": "green",
    "lr": "blue",
    "reward": "magenta",
}


# nvidia-smi 子进程在 Windows 上每次 0.3~3 秒（卡住时等满 timeout），
# 若每 batch 都调用会拖死训练（GPU 空等）。必须按时间节流缓存。
_GPU_QUERY_EVERY = 2.0
_gpu_cache = {"ts": 0.0, "util": 0.0}


def gpu_info():
    """返回 (显存使用MB, 显存总量MB, GPU利用率%)。无 GPU 返回 None。
    显存用 torch 直接读（极快，不 spawn 进程）；利用率经 nvidia-smi，
    但每 _GPU_QUERY_EVERY 秒最多查询一次。"""
    try:
        import torch
        if not torch.cuda.is_available():
            return None
        alloc = torch.cuda.memory_allocated() / 1024 / 1024
        total = torch.cuda.get_device_properties(0).total_memory / 1024 / 1024
        now = time.time()
        if now - _gpu_cache["ts"] >= _GPU_QUERY_EVERY:
            util = _gpu_cache["util"]
            try:
                out = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu",
                                      "--format=csv,noheader,nounits"],
                                     capture_output=True, text=True, timeout=2,
                                     creationflags=0x08000000 if os.name == "nt" else 0)
                if out.stdout.strip():
                    util = float(out.stdout.strip().split()[0])
            except Exception:
                pass  # 查询失败沿用上次缓存值，绝不让监控拖慢训练
            _gpu_cache.update(ts=now, util=util)
        return (alloc, total, _gpu_cache["util"])
    except Exception:
        return None


class LiveMonitor:
    def __init__(self, total_steps: int, title: str = "训练", metrics_keys: list = None):
        from rich.console import Console
        from rich.live import Live
        from rich.progress import (BarColumn, Progress, SpinnerColumn, TextColumn,
                                   TimeElapsedColumn, TimeRemainingColumn)

        self.total = total_steps
        self.title = title
        self._live = None
        self._bar = None
        self.metrics_keys = metrics_keys or []
        self.start_time = time.time()

        self._progress = Progress(
            SpinnerColumn(),
            TextColumn("[bold cyan]{task.description}[/]"),
            BarColumn(bar_width=30),
            TextColumn("[progress.percentage]{task.percentage:>3.0f}%"),
            "·",
            TimeElapsedColumn(),
            "<",
            TimeRemainingColumn(),
        )
        self._task = self._progress.add_task(title, total=total_steps)

    def start(self):
        from rich.live import Live
        from rich.table import Table
        from rich.console import Console
        self._console = Console()
        self._live = Live(self._build_panel(), console=self._console, refresh_per_second=4)
        self._live.start()

    def _build_panel(self, step=0, metrics=None, extra=""):
        from rich.panel import Panel
        from rich.table import Table
        from rich.text import Text

        metrics = metrics or {}
        # ① 指标行（每个指标带独立颜色，用 │ 分隔，清晰可读）
        metric_parts = []
        for k, v in metrics.items():
            color = METRIC_COLORS.get(k, "white")
            # lr 用科学计数（:.4f 会把 1e-5 显示成 0.0000，误导）
            fmt = f"{v:.1e}" if k == "lr" else f"{v:.4f}"
            metric_parts.append(f"[bold {color}]{k}[/]=[ {color}]{fmt}[/]")
        metric_line = Text("    ".join(metric_parts) if metric_parts else "")

        # ② 资源行（GPU/显存/CPU/内存，按占用程度变色）
        res_parts = []
        g = gpu_info()
        if g:
            alloc, total, util = g
            g_color = "green" if util < 50 else ("yellow" if util < 80 else "red")
            m_color = "green" if alloc / total < 0.6 else ("yellow" if alloc / total < 0.85 else "red")
            res_parts.append(f"[{g_color}]GPU {util:.0f}%[/]")
            res_parts.append(f"[{m_color}]显存 {alloc:.0f}MB[/]")
        cpu = psutil.cpu_percent(interval=None)
        c_color = "green" if cpu < 50 else ("yellow" if cpu < 80 else "red")
        mem = psutil.virtual_memory()
        mm = mem.percent
        mm_color = "green" if mm < 60 else ("yellow" if mm < 85 else "red")
        res_parts.append(f"[{c_color}]CPU {cpu:.0f}%[/]")
        res_parts.append(f"[{mm_color}]内存 {mm:.0f}%[/]")
        res_line = Text("    ".join(res_parts))

        # ③ 布局：进度条 / 时间 / 指标 / 资源（四行，清晰不混乱）
        table = Table.grid(expand=True)
        table.add_row(self._progress)
        table.add_row(Text(f"⏱ 已运行 {time.time()-self.start_time:.0f}s   步 {step}/{self.total}"))
        if metric_parts:
            table.add_row(metric_line)
        table.add_row(res_line)
        return Panel(table, title=f"[bold cyan]{self.title}[/]", border_style="cyan")

    def update(self, step, epoch=None, metrics=None):
        desc = f"epoch {epoch+1}" if epoch is not None else self.title
        self._progress.update(self._task, completed=step, description=desc)
        panel = self._build_panel(step, metrics)
        if self._live:
            self._live.update(panel)
            # 定期把指标写入 CSV（由外部调用方负责）

    def log_line(self, text):
        if self._live:
            self._live.console.print(text)

    def stop(self):
        if self._live:
            self._live.stop()
