"""统一日志系统：详细打印 + 日志文件，方便回溯追踪。

功能:
    - 控制台 + 日志文件双输出
    - 时间戳 / 级别 / 阶段分类
    - 训练、对弈、评估各阶段详细记录
    - 日志文件按时间命名，持久化保存

用法:
    from logger import get_logger
    log = get_logger("train_supervised", "out/logs")
    log.info("开始训练", phase="监督")
    log.metric({"loss": 0.5, "acc": 0.8})   # 指标记录
"""

import logging
import os
import sys
import time


def get_logger(name: str = "mahjong", log_dir: str = "out/logs"):
    """获取（或创建）一个带文件输出的 logger。"""
    logger = logging.getLogger(name)
    if logger.handlers:   # 已初始化
        return logger

    logger.setLevel(logging.DEBUG)
    fmt = logging.Formatter("%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
                            "%Y-%m-%d %H:%M:%S")

    # 控制台
    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(logging.INFO)
    ch.setFormatter(fmt)
    logger.addHandler(ch)

    # 文件
    try:
        ts = time.strftime("%Y%m%d_%H%M%S")
        os.makedirs(log_dir, exist_ok=True)
        fh = logging.FileHandler(os.path.join(log_dir, f"{name}_{ts}.log"),
                                 encoding="utf-8")
        fh.setLevel(logging.DEBUG)
        fh.setFormatter(fmt)
        logger.addHandler(fh)
        logger.info(f"日志文件已创建: {os.path.join(log_dir, name+'_'+ts+'.log')}")
    except Exception as e:
        logger.warning(f"无法创建日志文件: {e}")

    return logger


def log_metric(logger, step, metrics: dict, phase: str = ""):
    """记录指标（折行友好，便于回溯）。"""
    # lr 用科学计数（:.4f 会把 1e-5 显示成 0.0000，误导）
    parts = "  ".join(
        f"{k}={v:.1e}" if k == "lr" and isinstance(v, float)
        else (f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}")
        for k, v in metrics.items())
    tag = f"[{phase}] " if phase else ""
    logger.info(f"{tag}step={step} {parts}")


def log_phase(logger, phase: str, msg: str):
    """阶段标记，便于日志检索。"""
    logger.info(f"===== [{phase}] {msg} =====")
