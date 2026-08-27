"""一键自动化训练入口：更新数据 → 采集样本 → 训练 → 评估 → 归档。

每次运行自动:
    ① 更新数据: 抓取最新天凤牌谱（增量，跳过已有）
    ② 自动采集: 把新牌谱转换成训练样本，合并到数据集
    ③ 循环训练: 监督学习 → 自对弈强化（用最新数据）
    ④ 自动评估: 自对弈对比 + 计分验证
    ⑤ 自动归档: 最佳模型 + 完整报告 + 日志 → 独立文件夹

用法:
    python run.py                  # 一键全流程（推荐）
    python run.py --sup_epochs 5 --rl_games 100 --rl_epochs 2
    python run.py --step update    # 只更新数据（抓牌谱+采集）
    python run.py --step train     # 只用现有数据训练
    python run.py --step eval      # 只评估最新模型

产物结构（每次运行自动归档）:
    out/model_history/<阶段>_<表现分>_<时间戳>/     # 每次更好模型
    out/research/<模型>_<时间戳>/                   # 研究级报告
    out/logs/                                      # 详细日志
"""

import argparse
import glob
import os
import subprocess
import sys
import time

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

BASE = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable
DEFAULT_MODEL = os.path.join(os.path.dirname(BASE), "MahjongCopilot",
                             "models", "mortal_582500.pth")
LOGS = os.path.join(BASE, "out", "logs")
SAMPLES = os.path.join(BASE, "data", "samples")


def run(cmd, tag="", retries=2):
    """执行命令，失败自动重试（意外错误中断时恢复）。"""
    try:
        from rich.console import Console
        from rich.panel import Panel
        Console().print(Panel(f"[bold yellow]{cmd}[/]", title=f"[bold cyan]{tag}[/]",
                              border_style="cyan"))
    except Exception:
        print(f"\n{'='*70}\n[{tag}] $ {cmd}\n{'='*70}")
    env = dict(os.environ)
    env["PYTHONUNBUFFERED"] = "1"
    for attempt in range(retries + 1):
        r = subprocess.run(cmd, shell=True, check=False, env=env)
        if r.returncode == 0:
            return True
        if attempt < retries:
            print(f"⚠ [{tag}] 意外失败(第{attempt+1}次)，{3}秒后自动重试...", flush=True)
            time.sleep(3)
        else:
            print(f"❌ [{tag}] 重试 {retries} 次仍失败，跳过", flush=True)
    return False


def latest_model(prefix):
    """从 out/ 或 model_history 找最新模型。"""
    pats = [os.path.join(BASE, "out", f"{prefix}*.pth")]
    for base in ["out", os.path.join("out", "model_history")]:
        pats.append(os.path.join(BASE, base, "**", "*.pth"))
    files = []
    for p in pats:
        files += glob.glob(p, recursive=True)
    return max(files, key=os.path.getmtime) if files else None


def step_update(args):
    """① 抓新牌谱 + ② 增量采集样本（产出本周期数据，用完即归档）。"""
    _t0 = time.time()
    print("\n" + "=" * 60)
    print("步骤① 更新牌谱数据（增量下载最近 7 天）")
    print("=" * 60)
    run(f'{PY} tools/fetch_tenhou.py --days 7 --limit {args.fetch_limit}',
        tag="抓取牌谱")
    print(f"⏱ 抓取牌谱耗时: {time.time()-_t0:.0f}s")

    print("\n" + "=" * 60)
    print("步骤② 增量采集样本（新牌谱 → 本周期训练数据）")
    print("=" * 60)
    _t1 = time.time()
    # 本周期数据文件（带时间戳，训练完归档）
    cycle_ts = time.strftime("%Y%m%d_%H%M%S")
    cycle_npz = os.path.join(SAMPLES, f"cycle_{cycle_ts}.npz")
    run(f'{PY} tools/collect_mp.py --limit {args.collect_limit} '
        f'--workers {args.workers} --per_game_limit {args.per_game} '
        f'--out {cycle_npz}',
        tag="增量采集")
    # 记录本周期数据引用（单个 npz 或 @parts.txt 多文件列表）
    cycle_ref = None
    if os.path.exists(cycle_npz):
        cycle_ref = cycle_npz
    elif os.path.exists(cycle_npz + ".parts.txt"):
        cycle_ref = "@" + cycle_npz + ".parts.txt"
    if cycle_ref:
        with open(os.path.join(SAMPLES, "current_cycle.txt"), "w", encoding="utf-8") as f:
            f.write(cycle_ref)
        print(f"✅ 本周期数据: {cycle_ref}")
    else:
        # 无新牌谱，沿用最近未归档数据或已有样本
        existing = sorted(glob.glob(os.path.join(SAMPLES, "tenhou*.npz")))
        if existing:
            with open(os.path.join(SAMPLES, "current_cycle.txt"), "w", encoding="utf-8") as f:
                f.write(existing[-1])
            print(f"ℹ 无新牌谱，沿用: {existing[-1]}")

    # 数据可视化（实时掌握：样本统计 + 分布图）
    data_for_stat = os.path.join(SAMPLES, "current_cycle.txt")
    if os.path.exists(data_for_stat):
        d = open(data_for_stat, encoding="utf-8").read().strip()
        if d and os.path.exists(d):
            print("\n" + "=" * 60)
            print("数据统计与可视化（样本分布）")
            print("=" * 60)
            run(f'{PY} tools/data_stats.py --data "{d}"', tag="数据统计")
    print(f"⏱ 数据更新+采集耗时: {time.time()-_t0:.0f}s")


def _data_exists(data: str) -> bool:
    """数据引用是否有效（支持 @parts.txt 多文件列表）。"""
    if data.startswith("@"):
        return os.path.exists(data[1:])
    return os.path.exists(data)


def get_unused_data():
    """获取未用过的数据（current_cycle.txt 记录的最新未归档批次）。"""
    marker = os.path.join(SAMPLES, "current_cycle.txt")
    if os.path.exists(marker):
        data = open(marker, encoding="utf-8").read().strip()
        if data and _data_exists(data):
            return data
    # 回退：找未归档的 cycle/tenhou npz
    parts = sorted(glob.glob(os.path.join(SAMPLES, "cycle_*.npz")) +
                   glob.glob(os.path.join(SAMPLES, "tenhou*.npz")))
    return parts[-1] if parts else None


def archive_used_data():
    """训练完归档已用数据（移入 data/archive/，标记已用，防止重复训练）。"""
    marker = os.path.join(SAMPLES, "current_cycle.txt")
    if not os.path.exists(marker):
        return
    data = open(marker, encoding="utf-8").read().strip()
    if not data or not _data_exists(data):
        return
    arc_dir = os.path.join(BASE, "data", "archive", time.strftime("%Y%m%d_%H%M%S"))
    os.makedirs(arc_dir, exist_ok=True)
    moved = []
    if data.startswith("@"):
        # 多文件：移动 parts.txt + 所有 part npz
        parts_txt = data[1:]
        files = [parts_txt] + [l.strip() for l in open(parts_txt, encoding="utf-8")
                               if l.strip()]
        for f in files:
            if os.path.exists(f):
                dst = os.path.join(arc_dir, os.path.basename(f))
                os.replace(f, dst)
                moved.append(dst)
    elif os.path.exists(data):
        dst = os.path.join(arc_dir, os.path.basename(data))
        os.replace(data, dst)   # 移动（标记已用，不再用于训练）
        moved.append(dst)
    if moved:
        os.remove(marker)   # 清空标记，下次 update 采新数据
        print(f"📦 已用数据已归档（{len(moved)} 个文件，不再用于训练）→ {arc_dir}")
    else:
        print("⚠ 无可归档数据（可能已归档）")


def step_autopilot(args):
    """③ 混合循环训练（监督↔自对弈交替 → 样本尽后纯自对弈，后台并行下载）。"""
    run(f'{PY} train/autopilot.py --device {args.device} --base {args.base} '
        f'--champion {args.base} --sup_epochs {args.sup_epochs} '
        f'--rl_games {args.rl_games} --rl_epochs {args.rl_epochs} '
        f'--eval_games {args.eval_games} --patience {args.patience} '
        f'--download {args.download} --max_batches {args.max_batches} '
        f'--collect_limit {args.collect_limit} --opp_pool {args.opp_pool}',
        tag="混合循环训练")


def step_train(args):
    """③ 循环训练（监督 → 自对弈强化，只用未用过的数据）。"""
    _t0 = time.time()
    data = get_unused_data()
    if not data:
        print("⚠ 无未用数据，先运行 --step update 采集新数据")
        return
    print("\n" + "=" * 60)
    print(f"步骤③ 循环训练（数据: {data}，未用过的数据）")
    print("=" * 60)
    run(f'{PY} train/train_loop.py --data "{data}" --base {args.base} '
        f'--champion {args.base} --max_rounds {args.max_rounds} '
        f'--sup_epochs {args.sup_epochs} --rl_games {args.rl_games} '
        f'--rl_epochs {args.rl_epochs} --eval_games {args.eval_games} '
        f'--patience {args.patience} --device {args.device}',
        tag="循环训练（自动评估+归档）")
    print(f"⏱ 训练耗时: {time.time()-_t0:.0f}s")
    # 训练完：本周期数据归档（不再使用）
    archive_used_data()


def step_eval(args):
    """④ 评估最新模型 + 计分验证 + 研究级报告。"""
    _t0 = time.time()
    model = latest_model("")
    if not model:
        print("❌ 无模型可评估")
        return
    print(f"评估模型: {model}")
    run(f'{PY} eval/export_model.py --model "{model}" --champion {args.base} '
        f'--eval_games {args.eval_games} --device {args.device}',
        tag="模型导出+评估报告")
    run(f'{PY} eval/research_report.py --model "{model}" '
        f'--data {os.path.join(SAMPLES, "tenhou_full.npz")} '
        f'--champion {args.base} --eval_games {args.eval_games} --device {args.device}',
        tag="研究级报告")
    run(f'{PY} eval/score_verify.py --limit 500', tag="计分验证")
    print(f"⏱ 评估耗时: {time.time()-_t0:.0f}s")


def main():
    ap = argparse.ArgumentParser(description="一键自动化训练（更新数据→采集→训练→评估→归档）")
    ap.add_argument("--step", default="all",
                    choices=["all", "update", "train", "eval", "autopilot"])
    ap.add_argument("--device", default="cuda")
    # 数据
    ap.add_argument("--fetch_limit", type=int, default=3500)
    ap.add_argument("--collect_limit", type=int, default=5000)
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--per_game", type=int, default=100)
    # 训练
    ap.add_argument("--base", default=DEFAULT_MODEL)
    ap.add_argument("--max_rounds", type=int, default=3)
    ap.add_argument("--sup_epochs", type=int, default=5)
    ap.add_argument("--rl_games", type=int, default=100)
    ap.add_argument("--rl_epochs", type=int, default=1)
    ap.add_argument("--eval_games", type=int, default=10)
    ap.add_argument("--patience", type=int, default=2)
    # 混合循环训练（--step autopilot）
    ap.add_argument("--download", type=int, default=100000,
                    help="后台储备下载牌谱局数（0=不下载）")
    ap.add_argument("--max_batches", type=int, default=0,
                    help="交替循环最多样本批数（0=不限；验证用）")
    ap.add_argument("--opp_pool", type=int, default=3,
                    help="自对弈对手池大小（champion + 最近 N-1 个历史模型）")
    args = ap.parse_args()

    os.makedirs(LOGS, exist_ok=True)
    if args.device == "cuda":
        import torch
        if not torch.cuda.is_available():
            args.device = "cpu"

    t0 = time.time()
    if args.step in ("all", "update"):
        step_update(args)
    if args.step in ("all", "train"):
        step_train(args)
    if args.step == "autopilot":
        step_autopilot(args)
    if args.step in ("all", "eval"):
        step_eval(args)

    print(f"\n🎉 全部完成！耗时 {time.time()-t0:.0f}s")
    print("  归档: out/model_history/（每次更好模型）")
    print("  报告: out/research/  out/reports/")
    print("  日志: out/logs/")


if __name__ == "__main__":
    main()
