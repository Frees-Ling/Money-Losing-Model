"""训练安全守护：防止模型污染。

背景:
    此前训练因两类问题被污染:
    ① 重复启动多个 autopilot 实例竞争写同一模型文件 → 权重错乱
    ② REINFORCE 无稳定性保护 → 权重爆炸 → 下批监督灾难性恢复

本模块提供三层防护:
    1. 单实例锁    — 防止重复启动训练进程（竞争写文件的根源）
    2. 模型健康检查 — 加载/产出时验证权重无 NaN/Inf/极端值
    3. loss 异常检测 — 监督初始 loss 过大即报警（污染链传播的早期信号）

用法:
    from train.safety import (acquire_single_instance, release_single_instance,
                              check_model_health, check_state_health,
                              is_loss_healthy)
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# 正常监督初始 loss ~0.5~2；>10 几乎可断定 base 模型已污染（此前污染链初始 loss 1e4+）
LOSS_WARN_THRESHOLD = 10.0


def acquire_single_instance(lock_file, name="autopilot"):
    """获取单实例锁。返回 (ok, msg)。

    双重检测：
        ① 扫描同名校训练进程（cmdline 含 name 且非自身）
        ② 锁文件 + PID 存活检查（异常残留的死锁自动接管）
    任一处发现活实例 → 拒绝，防止两个训练竞争写模型。
    """
    import psutil
    me = os.getpid()
    # 精确匹配脚本文件名（如 autopilot.py），防止 run.py --step autopilot
    # 这类父进程（cmdline 含 '--step autopilot' 但不含 'autopilot.py'）被误报
    marker = name if ".py" in name else f"{name}.py"

    def _is_ancestor(pid, of):
        """pid 是否为 of 的祖先进程（父进程链向上，防环限 100 跳）。"""
        cur, seen = of, set()
        for _ in range(100):
            try:
                pp = psutil.Process(cur).ppid()
            except Exception:
                return False
            if pp == pid:
                return True
            if pp in (0, 1) or pp == cur or pp in seen:
                return False
            seen.add(pp)
            cur = pp
        return False

    for p in psutil.process_iter(["pid", "cmdline", "name"]):
        try:
            if p.info["pid"] == me:
                continue
            cl = " ".join(p.info["cmdline"] or [])
            n = (p.info["name"] or "").lower()
            if not n.startswith("python"):
                continue
            # marker 作为独立脚本路径（token）命中，而非任意子串：
            #   "python.exe train/autopilot.py"      → 命中
            #   "-c '代码里写着 autopilot.py 字符串'"  → 不命中（夹在字符串中间）
            toks = cl.split()
            if not (marker in toks or any(t.endswith(marker) for t in toks)):
                continue
            if "safety" in cl or "psutil" in cl:
                continue
            # 🛡 Windows venv 关键修复：.venv\Scripts\python.exe 是"重定向启动器"，
            # 运行脚本时同时出现两个进程（启动器 + 真实解释器），cmdline 除解释器
            # 路径外完全相同、pid 不同。启动器是 me 的祖先，会被误判为"已有实例"。
            # 是祖先 → 属于当前这一个实例（启动器进程），跳过不误报。
            if _is_ancestor(p.info["pid"], me):
                continue
            return False, (f"检测到已有 {name} 实例在跑 (PID {p.info['pid']}): "
                           f"{cl[:110]}，拒绝启动")
        except Exception:
            pass
    if os.path.exists(lock_file):
        try:
            pid = int(open(lock_file, encoding="utf-8").read().strip())
            if psutil.pid_exists(pid):
                return False, f"锁文件 {lock_file} 存在且 PID {pid} 存活，拒绝启动"
        except Exception:
            pass   # 锁文件损坏 → 视为可接管
    try:
        with open(lock_file, "w", encoding="utf-8") as f:
            f.write(str(me))
    except Exception as e:
        return False, f"写锁文件失败: {e}"
    return True, f"获得单实例锁 (PID {me})"


def release_single_instance(lock_file):
    """释放单实例锁（正常退出时）。"""
    try:
        if os.path.exists(lock_file):
            os.remove(lock_file)
    except Exception:
        pass


def check_state_health(state, group):
    """检查一组权重健康。返回 (ok, 问题描述)。检测 NaN/Inf/极端值。"""
    try:
        import torch
        for k, v in state.items():
            if v.numel() == 0:
                continue
            if not torch.isfinite(v).all():
                return False, f"{group}.{k} 含 NaN/Inf（模型损坏）"
            mx = v.abs().max().item()
            if mx > 1e6:
                return False, f"{group}.{k} 权重爆炸（max={mx:.1e}）"
        return True, f"{group} 健康"
    except Exception as e:
        return False, f"{group} 检查失败: {e}"


def check_model_health(model_file):
    """检查模型文件健康（mortal + current_dqn 全部权重）。返回 (ok, msg)。"""
    try:
        import torch
        st = torch.load(model_file, map_location="cpu")
    except Exception as e:
        return False, f"模型加载失败: {e}"
    for group in ("mortal", "current_dqn"):
        if group in st:
            ok, msg = check_state_health(st[group], group)
            if not ok:
                return False, msg
    return True, "模型健康（无 NaN/Inf/极端值）"


def is_loss_healthy(loss):
    """初始 loss 是否合理（防污染链传播）。返回 (ok, loss值)。"""
    loss = float(loss)
    return loss < LOSS_WARN_THRESHOLD, loss
