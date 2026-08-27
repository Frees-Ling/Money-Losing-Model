"""自对弈评估：用 libriichi.arena 对比两个模型的牌力。

arena.OneVsThree.py_vs_py(challenger, champion, seed_start, seed_count):
    挑战者(1) vs 冠军(3) 打 seed_count 场，返回挑战者名次（1=第一）。

用法:
    python eval/selfplay_eval.py --challenger out/model_500.pth --champion models/mortal_582500.pth \
        --games 20 --device cuda
"""

import argparse
import os
import sys

import torch

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)


def load_engine(model_file, device):
    from tools.mortal_model import Brain, DQN
    from tools.mortal_engine import MortalEngine

    st = torch.load(model_file, map_location=device)
    cfg = st["config"]
    brain = Brain(version=cfg["control"]["version"],
                  conv_channels=cfg["resnet"]["conv_channels"],
                  num_blocks=cfg["resnet"]["num_blocks"]).to(device).eval()
    dqn = DQN(version=cfg["control"]["version"]).to(device).eval()
    brain.load_state_dict(st["mortal"])
    dqn.load_state_dict(st["current_dqn"])
    return MortalEngine(brain, dqn, is_oracle=False, device=torch.device(device),
                        enable_amp=False, enable_quick_eval=False,
                        version=cfg["control"]["version"], name="mortal"), cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--challenger", required=True)
    ap.add_argument("--champion", required=True)
    ap.add_argument("--games", type=int, default=20)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    import libriichi

    device = args.device if args.device != "cuda" or torch.cuda.is_available() else "cpu"
    print(f"加载挑战者: {args.challenger}")
    ch_eng, _ = load_engine(args.challenger, device)
    print(f"加载冠军: {args.champion}")
    cm_eng, _ = load_engine(args.champion, device)

    arena = libriichi.arena.OneVsThree(disable_progress_bar=True)
    print(f"自对弈 {args.games} 场（挑战者 vs 冠军×3）...")
    rankings = arena.py_vs_py(ch_eng, cm_eng, (0, 0), args.games)

    if isinstance(rankings, (list, tuple)):
        r = list(rankings)
        import collections
        dist = collections.Counter(r)
        avg = sum(r) / len(r) if r else 0
        win = sum(1 for x in r if x == 1)
        print(f"挑战者名次分布: {dict(sorted(dist.items()))}")
        print(f"平均名次: {avg:.2f}   第一名率: {win/len(r)*100:.1f}%  ({win}/{len(r)})")
    else:
        print("返回:", rankings)


if __name__ == "__main__":
    main()
