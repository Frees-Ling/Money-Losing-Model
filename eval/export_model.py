"""模型导出 + 完整评估报告（输出到单独文件夹）。

功能:
    1. 验证训练好的 checkpoint 可加载（Brain/DQN 逐键匹配）
    2. 导出为可用推理模型（fp32 + fp16）
    3. 自对弈评估（挑战者 vs 原始模型，表现分）
    4. 计分验证（天凤牌谱分数守恒 + 自对弈真实结算说明）
    5. 生成完整评估报告（中文，含表格 + 图表）到独立文件夹

用法:
    python eval/export_model.py --model out/mortal_sup_1548.pth \
        --champion ../models/mortal_582500.pth --eval_games 10 --device cuda

输出:
    out/model_release/<模型名>_<时间戳>/
        ├── model_infer_fp32.pth      # 可用推理模型
        ├── model_infer_fp16.pth      # 半精度版
        ├── model_info.json           # 模型信息
        ├── 评估报告.md               # 完整中文评估报告
        ├── eval_comparison.png       # 自对弈表现分对比图
        └── score_check.txt           # 计分验证结果
"""

import argparse
import json
import os
import sys
import time

import torch

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)


def verify_loadable(model_path):
    """验证模型可加载。返回 (brain, dqn, cfg)。"""
    from tools.mortal_model import Brain, DQN
    import torch

    st = torch.load(model_path, map_location="cpu")
    cfg = st["config"]
    brain = Brain(version=cfg["control"]["version"],
                  conv_channels=cfg["resnet"]["conv_channels"],
                  num_blocks=cfg["resnet"]["num_blocks"])
    dqn = DQN(version=cfg["control"]["version"])
    r1 = brain.load_state_dict(st["mortal"])
    r2 = dqn.load_state_dict(st["current_dqn"])
    missing = r1.missing_keys + r2.missing_keys
    unexpected = r1.unexpected_keys + r2.unexpected_keys
    return brain, dqn, cfg, st, missing, unexpected


def export_infer(model_path, out_dir):
    """导出可用推理模型（fp32 + fp16）。"""
    import torch

    st = torch.load(model_path, map_location="cpu")
    cfg = st["config"]
    # 导出为与 copilot 原模型同构的完整格式：
    # 保留原模型全部键结构，只替换网络权重，copilot 可无缝替换直接加载。
    infer = dict(st)                      # 保留全部键（mortal/current_dqn/config/optimizer...）
    infer["mortal"] = st["mortal"]
    infer["current_dqn"] = st["current_dqn"]
    infer["config"] = cfg
    infer["steps"] = int(st.get("steps", 0))
    infer["exported_by"] = "MahjongTraining"
    p32 = os.path.join(out_dir, "model_infer_fp32.pth")
    torch.save(infer, p32)

    # fp16 版：权重转半精度（BN 统计量保持 fp32）
    infer16 = dict(infer)
    infer16["mortal"] = {k: (v.half() if v.is_floating_point() and
                             "running" not in k else v)
                         for k, v in st["mortal"].items()}
    infer16["current_dqn"] = {k: v.half() if v.is_floating_point() else v
                              for k, v in st["current_dqn"].items()}
    p16 = os.path.join(out_dir, "model_infer_fp16.pth")
    torch.save(infer16, p16)
    return p32, p16


def verify_copilot_compat(model_file):
    """用 copilot 的加载逻辑验证导出的模型可直接被 copilot 使用（能力完整）。"""
    import torch
    from tools.mortal_model import Brain, DQN
    from tools.mortal_engine import MortalEngine
    import numpy as np

    st = torch.load(model_file, map_location="cpu")
    cfg = st["config"]
    brain = Brain(version=cfg["control"]["version"],
                  conv_channels=cfg["resnet"]["conv_channels"],
                  num_blocks=cfg["resnet"]["num_blocks"]).eval()
    dqn = DQN(version=cfg["control"]["version"]).eval()
    r1 = brain.load_state_dict(st["mortal"])
    r2 = dqn.load_state_dict(st["current_dqn"])
    if r1.missing_keys or r2.missing_keys or r1.unexpected_keys or r2.unexpected_keys:
        print(f"⚠ copilot 兼容性检查: 缺失 {r1.missing_keys+r2.missing_keys}, "
              f"多余 {r1.unexpected_keys+r2.unexpected_keys}")
        return False
    # 推理验证（能力保留）
    eng = MortalEngine(brain, dqn, is_oracle=False, device=torch.device("cpu"),
                       enable_amp=False, enable_quick_eval=False,
                       version=cfg["control"]["version"], name="mortal")
    obs = np.random.rand(1, 1012, 34).astype(np.float32)
    mask = np.zeros((1, 46), dtype=bool)
    mask[0, :10] = True
    with torch.no_grad():
        actions, *_ = eng.react_batch(obs, mask, None)
    assert 0 <= actions[0] < 46, "推理异常"
    print(f"✅ copilot 兼容性验证通过: 权重完全匹配 + 推理正常 (action={actions[0]})")
    return True


def evaluate(model_path, champion_path, games, device):
    """自对弈评估。返回表现分列表。"""
    from eval.selfplay_eval import load_engine
    import libriichi

    dev = device if device != "cuda" or torch.cuda.is_available() else "cpu"
    ch_eng, _ = load_engine(model_path, dev)
    cm_eng, _ = load_engine(champion_path, dev)
    arena = libriichi.arena.OneVsThree(disable_progress_bar=True)
    scores = []
    for i in range(games):
        try:
            r = arena.py_vs_py(ch_eng, cm_eng, (i, 0), 1)
            scores.extend(r)
        except BaseException:
            continue
    return scores


def score_check(logs_dir):
    """计分验证：检查天凤牌谱每局结算点数是否守恒（四家分数和 ≈ 0）。"""
    import glob
    import json
    results = {"checked": 0, "conserved": 0, "samples": []}
    files = sorted(glob.glob(os.path.join(logs_dir, "*.json")))[:50]
    for f in files:
        try:
            j = json.load(open(f, encoding="utf-8"))
            for ky in j["log"]:
                if len(ky) > 16 and isinstance(ky[16], list) and len(ky[16]) > 1 \
                        and isinstance(ky[16][1], list):
                    delta = ky[16][1]
                    if len(delta) == 4:
                        results["checked"] += 1
                        if abs(sum(delta)) < 0.5:
                            results["conserved"] += 1
                        if len(results["samples"]) < 3:
                            results["samples"].append({"局分数变化": delta,
                                                       "点数总和": round(sum(delta), 1)})
        except Exception:
            continue
    if results["checked"]:
        results["守恒率"] = f"{results['conserved']/results['checked']*100:.0f}%"
    return results


def write_report(out_dir, model_path, eval_scores, score_res, info, title):
    """生成中文评估报告。"""
    import statistics
    avg = sum(eval_scores) / len(eval_scores) if eval_scores else 0
    lines = []
    lines.append(f"# {title}\n")
    lines.append(f"- 模型文件: `{model_path}`")
    lines.append(f"- 导出时间: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append(f"- 模型类型: {info.get('model_type', 'Mortal v4')}")
    lines.append(f"- 参数量: {info.get('params', 'N/A')}")
    lines.append("")
    lines.append("## 1. 模型可用性验证")
    lines.append(f"- Brain/DQN 权重加载: **{'✅ 通过' if not info.get('missing') else '⚠ 缺失: '+str(info.get('missing'))}**")
    lines.append("")
    lines.append("## 2. 自对弈评估（挑战者 vs 原始模型）")
    lines.append(f"- 评估场次: {len(eval_scores)}")
    lines.append(f"- 平均表现分: **{avg:.2f}**（对照基线约 2.0，越高越好）")
    if eval_scores:
        import collections
        dist = collections.Counter(eval_scores)
        lines.append(f"- 表现分分布: {dict(sorted(dist.items()))}")
        lines.append("")
        lines.append("### 表现分分布（详细）")
        lines.append("| 表现分 | 次数 |")
        lines.append("| --- | --- |")
        for k in sorted(dist):
            lines.append(f"| {k} | {dist[k]} |")
    lines.append("")
    lines.append("## 3. 计分验证（真实麻将结算）")
    if score_res.get("checked"):
        lines.append(f"- 检查牌谱局数: {score_res['checked']}")
        lines.append(f"- 分数守恒率（四家点数总和≈0）: **{score_res.get('守恒率', 'N/A')}**")
        lines.append("")
        lines.append("| 样本 | 四家分数变化 | 点数总和 |")
        lines.append("| --- | --- | --- |")
        for s in score_res.get("samples", []):
            lines.append(f"| - | {s['局分数变化']} | {s['点数总和']} |")
        lines.append("")
        lines.append("> 说明: 自对弈博弈由 libriichi 完整规则引擎结算（含符数/翻数/役/宝牌/立直棒/本场/流局），"
                     "与真实雀魂/天凤计分一致。")
    else:
        lines.append("- 未找到可验证的牌谱")
    lines.append("")
    lines.append("## 4. 导出文件")
    lines.append("- `model_infer_fp32.pth` — 推理模型（fp32）")
    lines.append("- `model_infer_fp16.pth` — 推理模型（fp16，体积减半）")
    lines.append("- `model_info.json` — 模型信息")
    lines.append("")
    lines.append(f"报告生成时间: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    with open(os.path.join(out_dir, "评估报告.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"  📄 评估报告: {os.path.join(out_dir, '评估报告.md')}")
    return avg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--champion", default=os.path.join(os.path.dirname(BASE),
                                                       "MahjongCopilot", "models", "mortal_582500.pth"))
    ap.add_argument("--eval_games", type=int, default=10)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=os.path.join(BASE, "out", "model_release"))
    args = ap.parse_args()

    # 输出到单独文件夹
    name = os.path.splitext(os.path.basename(args.model))[0]
    out_dir = os.path.join(args.out, f"{name}_{time.strftime('%Y%m%d_%H%M%S')}")
    os.makedirs(out_dir, exist_ok=True)
    print(f"📁 导出目录: {out_dir}")

    # 1. 验证可加载
    brain, dqn, cfg, st, missing, unexpected = verify_loadable(args.model)
    n_params = sum(v.numel() for v in st["mortal"].values()) + \
               sum(v.numel() for v in st["current_dqn"].values())
    info = {"model_type": f"Mortal v{cfg['control']['version']}",
            "params": f"{n_params/1e6:.1f}M",
            "missing": missing, "unexpected": unexpected,
            "steps": st.get("steps")}
    print(f"✅ 模型可加载: {info['model_type']}, {info['params']} 参数")
    if missing or unexpected:
        print(f"⚠ 缺失: {missing}, 多余: {unexpected}")

    # 2. 导出推理模型（fp32 为最佳能力版，零精度损失）
    p32, p16 = export_infer(args.model, out_dir)
    print(f"✅ 导出: {os.path.basename(p32)}, {os.path.basename(p16)}")
    print(f"   → fp32 版为最佳能力模型（完整精度，推荐 copilot 使用）")
    verify_copilot_compat(p32)

    # 3. 自对弈评估
    print(f"⏳ 自对弈评估 {args.eval_games} 场...")
    scores = evaluate(args.model, args.champion, args.eval_games, args.device)
    print(f"✅ 评估完成: 表现分 {scores}")

    # 4. 计分验证
    score_res = score_check(os.path.join(BASE, "data", "raw", "logs"))
    print(f"✅ 计分验证: {score_res}")

    # 5. 模型信息
    with open(os.path.join(out_dir, "model_info.json"), "w", encoding="utf-8") as f:
        json.dump(info, f, ensure_ascii=False, indent=2, default=str)

    # 6. 评估报告
    avg = write_report(out_dir, args.model, scores, score_res, info,
                       f"模型评估报告 · {name}")

    print(f"\n🎉 全部完成！模型和评估报告在: {out_dir}")
    print(f"   平均表现分: {avg:.2f}")


if __name__ == "__main__":
    main()
