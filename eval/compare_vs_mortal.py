"""可靠的模型对比：基于对局日志终局分数计算挑战者真实名次。

为什么不用 py_vs_py 的返回值：
    libriichi.py_vs_py 的返回值语义不透明（实测与真实名次不一致，
    导致此前所有评估"表现分"恒为 1.00、无法区分模型强弱）。
    本工具绕过它：用 CHALLENGER 标记挑战者引擎，解析每半庄
    start_game names 定位挑战者座位，从终局 scores 算出真实名次。

用法:
    python eval/compare_vs_mortal.py --model <新模型> --champion mortal_582500.pth \
        --games 3 --device cuda

输出:
    挑战者名次分布（1-indexed，1=第一）+ 平均名次 + 第一名率
    对照基准: 1.0=碾压, 2.5=随机(4家均等), 4.0=被碾压
"""

import argparse
import collections
import gzip
import glob
import json
import os
import sys
import tempfile

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="待评估模型（挑战者）")
    ap.add_argument("--champion", required=True, help="冠军模型")
    ap.add_argument("--games", type=int, default=3, help="对弈场数（每场4个半庄）")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    import libriichi
    import torch
    from eval.selfplay_eval import load_engine

    dev = args.device if args.device != "cuda" or torch.cuda.is_available() else "cpu"
    ch, _ = load_engine(args.model, dev)
    cm, _ = load_engine(args.champion, dev)
    ch.name = "CHALLENGER"   # 日志标记，用于定位挑战者座位
    print(f"挑战者: {os.path.basename(args.model)}")
    print(f"冠军:   {os.path.basename(args.champion)}")
    print(f"对弈 {args.games} 场（每场 4 个半庄，挑战者座位轮换）...", flush=True)

    ranks = []
    for g in range(args.games):
        log_dir = tempfile.mkdtemp(prefix=f"cmp_{g}_")
        arena = libriichi.arena.OneVsThree(disable_progress_bar=True, log_dir=log_dir)
        try:
            arena.py_vs_py(ch, cm, (g, 0), 1)
        except BaseException as e:
            print(f"  ⚠ 场次 {g} 失败: {e}")
            continue
        for f in sorted(glob.glob(os.path.join(log_dir, "*.json.gz"))):
            names = None
            last_start = None
            with gzip.open(f, "rt", encoding="utf-8", errors="replace") as fh:
                for ln in fh:
                    ln = ln.strip()
                    if not ln:
                        continue
                    try:
                        e = json.loads(ln)
                    except Exception:
                        continue
                    t = e.get("type")
                    if t == "start_game":
                        names = e.get("names")
                    if t == "start_kyoku":
                        last_start = e
            sc = last_start.get("scores") if last_start else None
            seat = names.index("CHALLENGER") if names and "CHALLENGER" in names else None
            if sc and len(sc) == 4 and isinstance(seat, int):
                order = sorted(range(4), key=lambda i: sc[i], reverse=True)
                ranks.append(order.index(seat) + 1)
    if not ranks:
        print("❌ 未获取到有效名次")
        return
    dist = collections.Counter(ranks)
    avg = sum(ranks) / len(ranks)
    win = dist.get(1, 0)
    print(f"\n=== 挑战者名次分布 (1-indexed, 1=第一) ===")
    for k in sorted(dist):
        print(f"  名次 {k}: {dist[k]} 次 ({dist[k]*100//len(ranks)}%)")
    print(f"总半庄数: {len(ranks)}")
    print(f"平均名次: {avg:.2f}   (1.0=碾压, 2.5=随机, 4.0=被碾压)")
    print(f"第一名率: {win*100/len(ranks):.1f}%   ({win}/{len(ranks)})")


if __name__ == "__main__":
    main()
