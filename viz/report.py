"""全面训练报告生成器（自动生成所有图表，中文，涉及方方面面）。

每次训练后调用 generate_all()，自动生成:
    ── 训练过程 ──
      1. 训练曲线：loss / acc / lr（每个指标一张）
      2. 资源使用曲线：GPU利用率 / GPU显存 / CPU / 内存（随时间）
    ── 数据分布 ──
      3. 动作分布直方图（样本动作统计）
      4. 样本量统计（训练规模）
    ── 评估结果 ──
      5. 自对弈表现分分布（新旧模型对比柱状图，可选）
    ── 模型分析 ──
      6. 权重分布直方图（模型权重数值分布）
      7. 各层参数量条形图（Top 层）
    ── 表格 ──
      8. summary.md 汇总表（起/止/均值/最值）
      9. full_table.md 明细表

用法:
    python viz/report.py --train out/reports/xxx/train_log.csv \
        --resource out/reports/xxx/resource.csv --model ../../models/mortal_582500.pth
    python viz/report.py --demo      # 演示
"""

import argparse
import os
import sys

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC",
                                       "SimSun", "Arial Unicode MS"]
    plt.rcParams["axes.unicode_minus"] = False
except Exception:
    pass

plt.style.use("ggplot")

# 指标颜色（与 live.py 一致）
METRIC_COLORS = {"loss": "crimson", "acc": "seagreen", "lr": "royalblue",
                 "reward": "darkorange", "perf": "purple"}


def load_csv(path):
    import csv
    rows = []
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows.append({k: _num(v) for k, v in r.items()})
    return rows


def _num(v):
    try:
        return float(v)
    except Exception:
        return v


def _save(fig, out):
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"  📈 {os.path.basename(out)}")


# ---------------------------------------------------------------------------
# 1) 训练曲线
# ---------------------------------------------------------------------------

def plot_train_curves(rows, out_dir, title):
    if not rows:
        return
    keys = list(rows[0].keys())
    xkey = "step" if "step" in keys else keys[0]
    for yk in keys:
        if yk in ("step", "time") or not isinstance(rows[0][yk], float):
            continue
        fig, ax = plt.subplots(figsize=(9, 4.5))
        xs = [r[xkey] for r in rows]
        ys = [r[yk] for r in rows]
        color = METRIC_COLORS.get(yk, "steelblue")
        ax.plot(xs, ys, color=color, linewidth=1.1, alpha=0.9)
        ax.set_title(f"{title} · {yk}", fontsize=13)
        ax.set_xlabel(xkey)
        ax.set_ylabel(yk, color=color)
        ax.grid(True, alpha=0.3)
        _save(fig, os.path.join(out_dir, f"curve_{yk}.png"))


# ---------------------------------------------------------------------------
# 2) 资源使用曲线
# ---------------------------------------------------------------------------

def plot_resource_curves(resource_csv, out_dir):
    rows = load_csv(resource_csv)
    if not rows:
        return
    keys = [k for k in rows[0] if k not in ("time", "step") and isinstance(rows[0][k], float)]
    xkey = "step" if "step" in rows[0] else "time"
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    axes = axes.flatten()
    for i, k in enumerate(keys[:4]):
        ax = axes[i]
        xs = [r[xkey] for r in rows]
        ys = [r[k] for r in rows]
        ax.plot(xs, ys, color=METRIC_COLORS.get(k, "steelblue"), linewidth=1.2)
        ax.set_title(k, fontsize=11)
        ax.set_xlabel(xkey)
        ax.grid(True, alpha=0.3)
    _save(fig, os.path.join(out_dir, "resource_usage.png"))


# ---------------------------------------------------------------------------
# 3) 动作分布
# ---------------------------------------------------------------------------

def plot_action_distribution(actions_npz, out_dir):
    import numpy as np
    d = np.load(actions_npz, mmap_mode="r")
    action = d["action"]
    from collections import Counter
    cnt = Counter(action.tolist())
    labels = [str(k) for k in sorted(cnt)]
    vals = [cnt[k] for k in sorted(cnt)]
    fig, ax = plt.subplots(figsize=(13, 4.5))
    colors = ["crimson" if k >= 37 else ("orange" if 34 <= k <= 36 else "steelblue")
              for k in sorted(cnt)]
    ax.bar(labels, vals, color=colors)
    ax.set_title("动作分布（0-33=出牌, 34-36=赤宝, 37+=立直/吃碰杠/和/过）", fontsize=12)
    ax.set_xlabel("动作索引")
    ax.set_ylabel("样本数")
    _save(fig, os.path.join(out_dir, "action_distribution.png"))
    print(f"  📊 样本总数: {len(action)}")


# ---------------------------------------------------------------------------
# 4) 模型权重分析
# ---------------------------------------------------------------------------

def plot_weight_distribution(model_path, out_dir):
    import torch
    st = torch.load(model_path, map_location="cpu")
    sd = st["mortal"]
    # 抽样统计权重分布
    import numpy as np
    samples = []
    for k, v in sd.items():
        if v.numel() > 100 and "running" not in k:
            samples.append(v.flatten()[:2000].numpy())
    if not samples:
        return
    allw = np.concatenate(samples)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.hist(allw, bins=100, color="steelblue", alpha=0.85)
    ax.set_title("模型权重分布（Brain 编码器抽样）", fontsize=13)
    ax.set_xlabel("权重值")
    ax.set_ylabel("数量")
    _save(fig, os.path.join(out_dir, "weight_distribution.png"))


def plot_layer_sizes(model_path, out_dir, top=15):
    import torch
    st = torch.load(model_path, map_location="cpu")
    sd = st["mortal"]
    rows = sorted(((k, v.numel()) for k, v in sd.items() if v.numel() > 0),
                  key=lambda x: -x[1])[:top]
    labels = [k.split(".")[-1] for k, _ in rows]
    vals = [v / 1e3 for _, v in rows]
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.barh(labels[::-1], vals[::-1], color="seagreen")
    ax.set_title("模型各层参数量（Top 15，单位千）", fontsize=13)
    ax.set_xlabel("参数量 (千)")
    _save(fig, os.path.join(out_dir, "layer_sizes.png"))


# ---------------------------------------------------------------------------
# 5) 评估结果（自对弈表现分）
# ---------------------------------------------------------------------------

def plot_eval_comparison(eval_csv, out_dir):
    """新旧模型表现分对比柱状图。eval_csv 有列 model / score。"""
    import csv
    from collections import defaultdict
    groups = defaultdict(list)
    with open(eval_csv, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            groups[r["model"]].append(float(r["score"]))
    models = list(groups)
    means = [sum(groups[m]) / len(groups[m]) for m in models]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(models, means, color=["steelblue", "darkorange"])
    for i, v in enumerate(means):
        ax.text(i, v + 0.02, f"{v:.2f}", ha="center")
    ax.set_title("自对弈表现分对比（越高越好）", fontsize=13)
    ax.set_ylabel("平均表现分")
    _save(fig, os.path.join(out_dir, "eval_comparison.png"))


# ---------------------------------------------------------------------------
# 表格
# ---------------------------------------------------------------------------

def write_markdown_table(rows, out, title):
    if not rows:
        return
    keys = list(rows[0].keys())
    with open(out, "w", encoding="utf-8") as f:
        f.write(f"# {title}\n\n")
        f.write("| " + " | ".join(keys) + " |\n")
        f.write("| " + " | ".join(["---"] * len(keys)) + " |\n")
        for r in rows:
            f.write("| " + " | ".join(str(r[k]) for k in keys) + " |\n")
    print(f"  📋 {os.path.basename(out)}")


def write_summary(rows, out, title):
    keys = [k for k in rows[0] if isinstance(rows[0][k], float)] if rows else []
    summary = []
    for yk in keys:
        vals = [r[yk] for r in rows]
        summary.append({"指标": yk, "起始": round(vals[0], 4), "结束": round(vals[-1], 4),
                        "均值": round(sum(vals) / len(vals), 4),
                        "最低": round(min(vals), 4), "最高": round(max(vals), 4)})
    write_markdown_table(summary, out, f"{title} · 汇总")


# ---------------------------------------------------------------------------
# 主入口：generate_all
# ---------------------------------------------------------------------------

def generate_all(out_dir, title="训练分析", train_csv=None, resource_csv=None,
                 actions_npz=None, model_path=None, eval_csv=None):
    os.makedirs(out_dir, exist_ok=True)
    print(f"生成报告: {out_dir}")

    # 1. 训练曲线
    if train_csv and os.path.exists(train_csv):
        rows = load_csv(train_csv)
        plot_train_curves(rows, out_dir, title)
        write_summary(rows, os.path.join(out_dir, "summary.md"), title)
        sample = rows[:: max(1, len(rows) // 20)]
        write_markdown_table(sample, os.path.join(out_dir, "full_table.md"),
                             f"{title} · 明细采样")
    # 2. 资源曲线
    if resource_csv and os.path.exists(resource_csv):
        plot_resource_curves(resource_csv, out_dir)
    # 3. 动作分布
    if actions_npz and os.path.exists(actions_npz):
        plot_action_distribution(actions_npz, out_dir)
    # 4. 模型分析
    if model_path and os.path.exists(model_path):
        try:
            plot_weight_distribution(model_path, out_dir)
            plot_layer_sizes(model_path, out_dir)
        except Exception as e:
            print(f"  ⚠ 模型分析跳过: {e}")
    # 5. 评估对比
    if eval_csv and os.path.exists(eval_csv):
        plot_eval_comparison(eval_csv, out_dir)

    print(f"✅ 报告完成: {out_dir}")


def demo():
    import random
    import numpy as np
    base = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "out", "demo_report")
    os.makedirs(base, exist_ok=True)
    random.seed(42)
    # 训练数据
    rows = []
    for s in range(1, 501):
        rows.append({"step": s, "loss": 3.0 * (0.5 ** (s / 200)) + random.random() * 0.1,
                     "acc": 0.5 + 0.3 * (1 - 0.7 ** (s / 300)), "lr": 1e-4 * (1 - s / 600)})
    import csv
    with open(os.path.join(base, "train_log.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    with open(os.path.join(base, "resource.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["step", "gpu_util", "gpu_mem", "cpu", "memory"])
        w.writeheader()
        for s in range(1, 501):
            w.writerow({"step": s, "gpu_util": random.uniform(60, 95),
                        "gpu_mem": random.uniform(800, 1500),
                        "cpu": random.uniform(20, 70), "memory": random.uniform(25, 45)})
    np.savez(os.path.join(base, "actions.npz"),
             action=np.random.randint(0, 46, 5000))
    generate_all(base, title="演示报告", train_csv=os.path.join(base, "train_log.csv"),
                 resource_csv=os.path.join(base, "resource.csv"),
                 actions_npz=os.path.join(base, "actions.npz"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default=None)
    ap.add_argument("--resource", default=None)
    ap.add_argument("--actions", default=None)
    ap.add_argument("--model", default=None)
    ap.add_argument("--eval", default=None)
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__))), "out", "report"))
    ap.add_argument("--title", default="训练分析报告")
    ap.add_argument("--demo", action="store_true")
    args = ap.parse_args()
    if args.demo:
        demo()
    else:
        generate_all(args.out, title=args.title, train_csv=args.train,
                     resource_csv=args.resource, actions_npz=args.actions,
                     model_path=args.model, eval_csv=args.eval)


if __name__ == "__main__":
    main()
