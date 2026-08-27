"""训练数据统计与质量控制。

统计样本集的分布与质量，输出概览（终端 + CSV，供图表系统使用）。

统计项:
    - 样本总量 / 来源（牌谱局数）
    - 动作分布（出牌/副露/过等分类）
    - 观测数据范围检查（NaN/Inf/全零）
    - 合法动作数分布（每样本可选动作多少）

用法:
    python tools/data_stats.py --data data/samples/tenhou100.npz
    python tools/data_stats.py --data data/samples/tenhou100.npz --out out/data_stats.csv
"""

import argparse
import os
import sys

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    import numpy as np

    # 支持 @file(多npz列表) 或逗号分隔
    paths = []
    if args.data.startswith("@"):
        with open(args.data[1:], encoding="utf-8") as f:
            paths = [l.strip() for l in f if l.strip()]
    elif "," in args.data:
        paths = [p.strip() for p in args.data.split(",")]
    else:
        paths = [args.data]
    print(f"数据文件: {len(paths)} 个")

    # 只统计 action/mask（小），obs 用抽样（防内存爆）
    act_parts, mask_parts, obs_sample = [], [], []
    for p in paths:
        d = np.load(p, mmap_mode="r")
        act_parts.append(d["action"])
        mask_parts.append(d["mask"])
        o = d["obs"]
        if len(o) > 0:
            idx = np.random.default_rng(0).integers(0, len(o), min(len(o), 2000))
            obs_sample.append(o[idx])
    action = np.concatenate(act_parts)
    mask = np.concatenate(mask_parts)
    n = len(action)
    obs_s = np.concatenate(obs_sample) if obs_sample else np.zeros((1, 1012, 34))
    print(f"样本总数: {n:,}")
    print(f"obs 形状: (1012,34)  抽样范围 {obs_s.min():.3f}..{obs_s.max():.3f}")
    print(f"mask 形状: {mask.shape}  action 范围 {action.min()}..{action.max()}")

    # 数据质量检查（抽样）
    nan_cnt = int(np.isnan(obs_s).sum())
    inf_cnt = int(np.isinf(obs_s).sum())
    zero_obs = int((obs_s == 0).all(axis=(1, 2)).sum())
    print(f"NaN: {nan_cnt}, Inf: {inf_cnt}, 全零观测: {zero_obs}")
    if nan_cnt or inf_cnt:
        print("⚠ 观测数据存在异常！")

    # 合法动作数分布
    n_valid = mask.sum(axis=1)
    print(f"每样本合法动作数: 均值 {n_valid.mean():.1f}, "
          f"最小 {n_valid.min()}, 最大 {n_valid.max()}")

    # 动作分类分布
    disc = int((action < 34).sum())
    aka = int(((action >= 34) & (action <= 36)).sum())
    special = int((action > 36).sum())
    print(f"动作分类: 出牌(0-33) {disc} ({disc*100//n}%), "
          f"赤宝(34-36) {aka}, 特殊动作(37+) {special}")

    # 动作 Top 分布
    from collections import Counter
    cnt = Counter(action.tolist())
    print("动作 Top 8:", cnt.most_common(8))

    # 可选：写 CSV（供图表）
    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        import csv
        with open(args.out, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["action_index", "count", "category"])
            for idx, c in sorted(cnt.items()):
                cat = "出牌" if idx < 34 else ("赤宝" if idx <= 36 else "特殊")
                w.writerow([idx, c, cat])
        print(f"动作分布已导出: {args.out}")

    # 汇总 JSON（供图表）
    import json
    summary = {"total_samples": n, "nan": nan_cnt, "inf": inf_cnt,
               "avg_valid_actions": float(n_valid.mean()),
               "action_categories": {"出牌": disc, "赤宝": aka, "特殊": special}}
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
