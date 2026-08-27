"""自动循环训练：监督训练 → 自对弈评估 → 强化训练 → 评估 → 迭代直到收敛。

流程（自动判断是否达到"完美"训练状态）:
    round 1:  监督训练(样本) → 模型A → 评估A
    round 2:  强化训练(A自对弈) → 模型B → 评估B
    round 3:  强化训练(B自对弈) → 模型C → 评估C
    ...
    早停: 表现分连续 N 轮不提升 → 停止（达到收敛）
    每个 round 自动生成图表报告，模型导出到单独文件夹

用法:
    python train/train_loop.py --data data/samples/tenhou_part1.npz \
        --max_rounds 5 --sup_epochs 3 --rl_games 50 --patience 2 --device cuda

输出:
    out/loop/round1_sup/... round1_rl/...（每轮模型）
    out/model_release/<最终模型>_<时间戳>/（最终导出 + 评估报告）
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

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PY = sys.executable
DEFAULT_BASE = os.path.join(os.path.dirname(BASE), "MahjongCopilot",
                            "models", "mortal_582500.pth")


def run(cmd, tag="", retries=2):
    """执行命令，意外失败自动重试（硬件/网络问题中断时恢复）。"""
    print(f"\n{'='*70}\n[{tag}] $ {cmd}\n{'='*70}")
    env = dict(os.environ)
    env["PYTHONUNBUFFERED"] = "1"
    for attempt in range(retries + 1):
        r = subprocess.run(cmd, shell=True, check=False, env=env)
        if r.returncode == 0:
            return True
        if attempt < retries:
            print(f"⚠ [{tag}] 意外失败(第{attempt+1}次)，3秒后自动重试...", flush=True)
            time.sleep(3)
        else:
            print(f"❌ [{tag}] 重试 {retries} 次仍失败，跳过", flush=True)
    return False


def latest_pth(prefix):
    files = glob.glob(os.path.join(BASE, "out", "loop", "**", f"{prefix}*.pth"),
                      recursive=True)
    return max(files, key=os.path.getmtime) if files else None


def latest_report_dir(prefix):
    """从 out/reports/ 找最新的 <prefix>* 报告文件夹（训练曲线/汇总随模型保存）。"""
    pats = sorted(glob.glob(os.path.join(BASE, "out", "reports", f"{prefix}*")),
                  key=os.path.getmtime)
    return pats[-1] if pats else None


def archive_model(model, args, tag, score, report_name=None, report_files=None):
    """工作留痕：每一轮/阶段模型都归档（模型 + 评估记录 + 训练报告打包在一起）。

    report_name:  从 out/reports/ 拷贝匹配的训练报告文件夹
    report_files: 直接拷贝指定的报告文件列表（如 RL 每 epoch 报告）
    """
    import json
    import shutil
    import time

    out_dir = os.path.join(BASE, "out", "model_history",
                           f"{tag}_score{score:.2f}_{time.strftime('%Y%m%d_%H%M%S')}")
    os.makedirs(out_dir, exist_ok=True)
    # 复制模型
    dst = os.path.join(out_dir, os.path.basename(model))
    shutil.copy(model, dst)
    # 评估记录（便于回溯）
    rec = {"模型": os.path.basename(model), "阶段": tag, "表现分": score,
           "对手": os.path.basename(args.champion),
           "归档时间": time.strftime('%Y-%m-%d %H:%M:%S')}
    with open(os.path.join(out_dir, "评估记录.json"), "w", encoding="utf-8") as f:
        json.dump(rec, f, ensure_ascii=False, indent=2)
    # 简要评估报告
    with open(os.path.join(out_dir, "评估摘要.md"), "w", encoding="utf-8") as f:
        f.write(f"# 模型归档评估摘要\n\n")
        f.write(f"- 模型: `{os.path.basename(model)}`\n- 阶段: {tag}\n")
        f.write(f"- 自对弈表现分: **{score:.2f}**（对照基线约 2.0）\n")
        f.write(f"- 对手: {os.path.basename(args.champion)}\n")
        f.write(f"- 归档时间: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"\n> 完整评估报告可运行: python eval/export_model.py --model {dst}\n")
    # 训练报告跟着模型一起保存（训练曲线/汇总/资源图表）
    if report_name:
        src = latest_report_dir(report_name)
        if src:
            shutil.copytree(src, os.path.join(out_dir, "训练报告"),
                            dirs_exist_ok=True)
            print(f"  📄 训练报告已随模型保存: {os.path.relpath(src, BASE)}")
    if report_files:
        os.makedirs(os.path.join(out_dir, "训练报告"), exist_ok=True)
        for f in report_files:
            if os.path.exists(f):
                shutil.copy(f, os.path.join(out_dir, "训练报告",
                                            os.path.basename(f)))
                print(f"  📄 训练报告已随模型保存: {os.path.basename(f)}")
    print(f"📦 工作留痕归档: {out_dir}")


def evaluate(model, champion, games, device):
    """自对弈评估，返回平均表现分。"""
    from eval.selfplay_eval import load_engine
    import libriichi
    import torch

    dev = device if device != "cuda" or torch.cuda.is_available() else "cpu"
    ch, _ = load_engine(model, dev)
    cm, _ = load_engine(champion, dev)
    arena = libriichi.arena.OneVsThree(disable_progress_bar=True)
    scores = []
    for i in range(games):
        for attempt in range(3):   # 意外失败自动重试
            try:
                scores.extend(arena.py_vs_py(ch, cm, (i, 0), 1))
                break
            except BaseException:
                if attempt == 2:
                    print(f"  ⚠ 对弈 {i} 重试3次仍失败，跳过")
                else:
                    time.sleep(2)
    return sum(scores) / len(scores) if scores else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--base", default=DEFAULT_BASE)
    ap.add_argument("--champion", default=DEFAULT_BASE)
    ap.add_argument("--max_rounds", type=int, default=999,
                    help="轮数安全阀（默认不设上限）；实际由表现分早停控制，在效果最好处停止")
    ap.add_argument("--sup_epochs", type=int, default=3)
    ap.add_argument("--rl_games", type=int, default=50)
    ap.add_argument("--rl_epochs", type=int, default=1)
    ap.add_argument("--eval_games", type=int, default=8)
    ap.add_argument("--patience", type=int, default=2,
                    help="表现分连续几次评估未提升则早停（在最好处停止）")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    os.makedirs(os.path.join(BASE, "out", "loop"), exist_ok=True)
    best_score = 0.0
    best_model = None
    best_tag = "无"          # 最佳出现在哪一轮哪个阶段
    best_round = 0
    no_improve = 0
    fail_rounds = 0          # 连续失败安全阀（防训练崩溃时空转 999 轮）
    current = args.base

    print(f"🔥 开始自动循环训练 (不设硬上限，靠表现分早停在效果最好处停止，容忍 {args.patience} 次未提升)")
    for rnd in range(1, args.max_rounds + 1):
        print(f"\n{'#'*70}\n# 第 {rnd} 轮\n{'#'*70}")

        # 轮内阶段1：监督训练（用牌谱样本，从当前最佳模型继续）
        sup_out = os.path.join(BASE, "out", "loop", f"round{rnd}_sup")
        run(f'{PY} train/train_supervised.py --data {args.data} --base "{current}" '
            f'--epochs {args.sup_epochs} --device {args.device} '
            f'--save_every 500 --keep_checkpoints 5 '       # 迭代保存工作留痕
            f'--name "第{rnd}轮监督" --out {sup_out}', tag=f"轮{rnd} 监督训练")
        sup_model = latest_pth(f"round{rnd}_sup")
        if not sup_model:
            fail_rounds += 1
            print(f"⚠ 监督训练未产出(第{fail_rounds}次连续失败)")
            if fail_rounds >= 3:
                print("⏹ 连续 3 轮训练失败，停止（避免空转）")
                break
            continue
        fail_rounds = 0
        s_sup = evaluate(sup_model, args.champion, args.eval_games, args.device)
        print(f"📊 监督后表现分: {s_sup:.2f}")
        # 每一轮都归档留痕；同时跟踪是否刷新最佳
        archive_model(sup_model, args, f"round{rnd}_sup", s_sup,
                      report_name=f"第{rnd}轮监督")
        if s_sup > best_score:
            best_score, best_model = s_sup, sup_model
            best_tag, best_round = f"round{rnd}_sup 监督训练", rnd
            no_improve = 0
        else:
            no_improve += 1

        # 轮内阶段2：自对弈强化（从监督模型继续）
        rl_out = os.path.join(BASE, "out", "loop", f"round{rnd}_rl")
        run(f'{PY} train/train_rl.py --base "{sup_model}" --opponent {args.champion} '
            f'--games {args.rl_games} --epochs {args.rl_epochs} '
            f'--device {args.device} --out {rl_out}/round{rnd}_rl',
            tag=f"轮{rnd} 自对弈强化")
        rl_model = latest_pth(f"round{rnd}_rl")
        if not rl_model:
            rl_model = sup_model
        s_rl = evaluate(rl_model, args.champion, args.eval_games, args.device)
        print(f"📊 强化后表现分: {s_rl:.2f}")
        # RL 每 epoch 训练报告一并归档
        rl_reports = glob.glob(os.path.join(rl_out, "rl_report_*.md"))
        archive_model(rl_model, args, f"round{rnd}_rl", s_rl,
                      report_files=rl_reports)
        if s_rl > best_score:
            best_score, best_model = s_rl, rl_model
            best_tag, best_round = f"round{rnd}_rl 自对弈强化", rnd
            no_improve = 0
        else:
            no_improve += 1

        current = best_model  # 下一轮从最佳模型继续
        print(f"🏆 当前最佳: {best_score:.2f} ({os.path.basename(best_model)})")

        # 效果最好处停止：最佳之后连续 patience 次评估无提升 → 收敛
        if no_improve >= args.patience:
            print(f"⏹ 自最佳(第{best_round}轮 {best_tag}, {best_score:.2f})之后 "
                  f"连续 {no_improve} 次评估未提升，已收敛，停止")
            break

    # 导出最终模型 + 评估报告
    if best_model:
        print(f"\n🎯 最佳模型: {best_model} (表现分 {best_score:.2f}, "
              f"出自 第{best_round}轮 {best_tag})")
        run(f'{PY} eval/export_model.py --model "{best_model}" --champion {args.champion} '
            f'--eval_games {args.eval_games} --device {args.device}',
            tag="导出最终模型 + 评估报告")
        # 把最佳模型的训练报告也拷进最终发布目录（报告跟着模型一起保存）
        best_report = latest_report_dir(f"第{best_round}轮{('自对弈强化' if '自对弈' in best_tag else '监督')}")
        release = sorted(glob.glob(os.path.join(BASE, "out", "model_release", "*")),
                         key=os.path.getmtime)
        if best_report and release:
            import shutil
            shutil.copytree(best_report, os.path.join(release[-1], "训练报告"),
                            dirs_exist_ok=True)
            print(f"  📄 最佳模型训练报告已一并保存: {os.path.relpath(best_report, BASE)}")
    else:
        print("❌ 未产生可用模型")


if __name__ == "__main__":
    main()
