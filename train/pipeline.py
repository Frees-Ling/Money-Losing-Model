"""完整训练流水线：样本监督训练 → 自对弈强化训练（博弈训练）→ 评估。

用户期望的流程:
    阶段1 监督训练: 用天凤牌谱样本，学习高手决策 → 模型A
    阶段2 自对弈博弈: 用模型A继续强化训练（自己打牌，真实计分反馈）→ 模型B
    阶段3 评估: 对比模型B vs 原始模型的表现分

用法:
    python train/pipeline.py --data data/samples/tenhou_part1.npz \
        --sup_epochs 3 --rl_games 100 --rl_epochs 2 --device cuda

流程:
    [监督训练] → [强化学习自对弈] → [自对弈评估] → [全面图表报告]
"""

import argparse
import glob
import os
import subprocess
import sys

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PY = sys.executable
DEFAULT_BASE = os.path.join(os.path.dirname(BASE), "MahjongCopilot",
                            "models", "mortal_582500.pth")


def run(cmd, tag=""):
    print(f"\n{'='*70}\n[{tag}] $ {cmd}\n{'='*70}")
    env = dict(os.environ)
    env["PYTHONUNBUFFERED"] = "1"   # 禁用子进程输出缓冲，实时可见
    subprocess.run(cmd, shell=True, check=False, env=env)


def latest_checkpoint(prefix, suffix=".pth"):
    """从 out/ 下找最新 checkpoint。"""
    files = glob.glob(os.path.join(BASE, "out", f"{prefix}*{suffix}"))
    if not files:
        return None
    return max(files, key=os.path.getmtime)


def pipeline(args):
    out_dir = os.path.join(BASE, "out")

    # ---------- 阶段1：监督训练 ----------
    sup_out = os.path.join(out_dir, "pipeline_sup")
    run(f'{PY} train/train_supervised.py --data {args.data} --epochs {args.sup_epochs} '
        f'--batch_size 64 --device {args.device} --name "监督训练" '
        f'--save_every 99999 --out {sup_out}', tag="阶段1 监督训练")
    model_sup = latest_checkpoint("pipeline_sup")
    if not model_sup:
        print("❌ 监督训练未产出模型")
        return
    print(f"✅ 阶段1 完成: {model_sup}")

    # ---------- 阶段2：自对弈强化训练 ----------
    rl_out = os.path.join(out_dir, "pipeline_rl")
    run(f'{PY} train/train_rl.py --base "{model_sup}" --opponent {args.opponent} '
        f'--games {args.rl_games} --epochs {args.rl_epochs} '
        f'--device {args.device} --out {rl_out}', tag="阶段2 自对弈强化训练")
    model_rl = latest_checkpoint("pipeline_rl")
    if not model_rl:
        print("⚠ 强化训练未产出模型，用监督模型评估")
        model_rl = model_sup
    print(f"✅ 阶段2 完成: {model_rl}")

    # ---------- 阶段3：评估对比 ----------
    run(f'{PY} eval/selfplay_eval.py --challenger "{model_rl}" --champion {args.opponent} '
        f'--games {args.eval_games} --device {args.device}', tag="阶段3 自对弈评估")

    print("\n🎉 流水线完成！")
    print(f"  监督模型: {model_sup}")
    print(f"  强化模型: {model_rl}")
    print("  完整图表报告在 out/reports/ 最新文件夹")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="监督样本 npz（可逗号分隔多个）")
    ap.add_argument("--sup_epochs", type=int, default=5)
    ap.add_argument("--rl_games", type=int, default=100, help="自对弈对局数")
    ap.add_argument("--rl_epochs", type=int, default=1)
    ap.add_argument("--eval_games", type=int, default=20)
    ap.add_argument("--opponent", default=DEFAULT_BASE, help="强化训练的对手（默认原模型）")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    if args.device == "cuda":
        import torch
        if not torch.cuda.is_available():
            args.device = "cpu"
    pipeline(args)


if __name__ == "__main__":
    main()
