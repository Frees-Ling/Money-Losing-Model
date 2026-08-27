"""MahjongTraining 一键训练入口：数据 → 监督训练 → 自对弈评估 → RL。

用法:
    # 完整流程（数据已备时从训练开始）
    python main.py --stage all

    # 分阶段
    python main.py --stage fetch       # 只抓牌谱
    python main.py --stage collect     # 只采集样本
    python main.py --stage train       # 只监督训练
    python main.py --stage eval        # 只自对弈评估
    python main.py --stage rl          # 只 RL 训练

每阶段都会输出进度汇报（loss / 准确率 / 自对弈名次）。
"""

import argparse
import os
import subprocess
import sys

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

BASE = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable
DEFAULT_MODEL = os.path.join(os.path.dirname(BASE), "MahjongCopilot", "models", "mortal_582500.pth")


def run(cmd):
    print(f"\n{'='*70}\n$ {cmd}\n{'='*70}")
    subprocess.run(cmd, shell=True, check=False)


def stage_fetch(hours=12, limit=400):
    run(f'{PY} tools/fetch_tenhou.py --hours {hours} --limit {limit}')


def stage_collect(device="cuda", limit=400, out="data/samples/tenhou.npz"):
    run(f'{PY} tools/collect.py --limit {limit} --device {device} --out {out}')


def stage_train(data="data/samples/tenhou.npz", base=DEFAULT_MODEL,
                epochs=5, device="cuda", out="out/mortal_sup"):
    run(f'{PY} train/train_supervised.py --data {data} --base {base} '
        f'--epochs {epochs} --device {device} --out {out}')


def stage_eval(challenger=None, champion=DEFAULT_MODEL, games=20, device="cuda"):
    challenger = challenger or "out/mortal_sup_*.pth"
    run(f'{PY} eval/selfplay_eval.py --challenger "{challenger}" '
        f'--champion {champion} --games {games} --device {device}')


def stage_rl(base=None, opponent=DEFAULT_MODEL, games=50, epochs=1,
             device="cuda", out="out/mortal_rl"):
    base = base or DEFAULT_MODEL
    run(f'{PY} train/train_rl.py --base {base} --opponent {opponent} '
        f'--games {games} --epochs {epochs} --device {device} --out {out}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all", choices=["all", "fetch", "collect",
                                                       "train", "eval", "rl"])
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--epochs", type=int, default=5)
    args = ap.parse_args()

    device = args.device
    if device == "cuda":
        import torch
        if not torch.cuda.is_available():
            device = "cpu"
            print("CUDA 不可用，回退 CPU")

    if args.stage in ("all", "fetch"):
        stage_fetch()
    if args.stage in ("all", "collect"):
        stage_collect(device=device)
    if args.stage in ("all", "train"):
        stage_train(device=device, epochs=args.epochs)
    if args.stage in ("all", "eval"):
        stage_eval(device=device)
    if args.stage in ("all", "rl"):
        stage_rl(device=device)

    print("\n🎉 流程结束。检查 out/ 目录下的模型，用 eval/selfplay_eval.py 对比牌力。")


if __name__ == "__main__":
    main()
