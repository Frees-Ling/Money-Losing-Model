"""测模型在天凤牌谱样本上的 top1 准确率 = 人类风格匹配度。

与 mortal 基线（77.4%）对比：acc 越高 = 决策越像天凤凤凰卓人类玩家。
结合 compare_vs_mortal.py 的自对弈名次，综合判断"人类风格 + 牌力"。

用法:
    python eval/tenhou_acc.py --model <模型.pth> --data data/samples/_chunks/chunk_0_p0.npz
"""

import argparse
import os
import sys

import numpy as np
import torch

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", default=os.path.join(BASE, "data", "samples",
                                                   "_chunks", "chunk_0_p0.npz"))
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    from tools.mortal_model import Brain, DQN
    st = torch.load(args.model, map_location="cpu")
    cfg = st["config"]
    dev = args.device if args.device != "cuda" or torch.cuda.is_available() else "cpu"
    brain = Brain(version=cfg["control"]["version"],
                  conv_channels=cfg["resnet"]["conv_channels"],
                  num_blocks=cfg["resnet"]["num_blocks"]).to(dev).eval()
    dqn = DQN(version=cfg["control"]["version"]).to(dev).eval()
    brain.load_state_dict(st["mortal"])
    dqn.load_state_dict(st["current_dqn"])

    d = np.load(args.data, mmap_mode="r")
    n = int(len(d["action"]))
    B = 1024
    total = correct = 0
    with torch.no_grad():
        for i in range(0, n, B):
            obs = torch.tensor(np.array(d["obs"][i:i + B], dtype=np.float32)).to(dev)
            mask = torch.tensor(np.array(d["mask"][i:i + B], dtype=bool)).to(dev)
            action = torch.tensor(np.array(d["action"][i:i + B], dtype=np.int64)).to(dev)
            q = dqn(brain(obs), mask)
            logits = q.masked_fill(~mask, -1e9)
            correct += int((logits.argmax(1) == action).sum().item())
            total += B
    print(f"天凤样本 top1 acc: {correct * 100 / max(1, total):.1f}%  ({correct}/{total})")
    print("对比: mortal 基线 77.4% (越高=越像天凤凤凰卓人类玩家)")


if __name__ == "__main__":
    main()
