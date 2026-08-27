"""混合循环训练编排：监督↔自对弈交替 → 样本尽后纯自对弈。

流程:
    [后台] 持续下载天凤牌谱（纯网络 IO，与训练并行，不抢 GPU）
    交替循环: 监督训练一批样本 → 自对弈强化 → 评估 → 下一批
    批次耗尽: 增量转换新 json 补批；无新样本 → 纯自对弈阶段
    纯自对弈: 表现分连续 patience 轮不提升 → 收敛停止
    最终:     导出最佳模型 + 报告归档（报告跟着模型走）

样本批次:
    按 chunk 分组（每个 worker 采集的 chunk ≈ 7.5 万样本），
    每批独立监督训练，批间从当前最佳模型继续（监督→自对弈交替推进）。

用法:
    python train/autopilot.py --device cuda \
        --sup_epochs 5 --rl_games 100 --eval_games 8 --patience 2
    python train/autopilot.py --download 100000   # 全量储备 10 万局牌谱
    python train/autopilot.py --download 0        # 不用后台下载
    python train/autopilot.py --max_batches 2     # 只交替 2 批（验证用）
"""

import argparse
import glob
import os
import subprocess
import sys
import threading
import time

try:
    # line_buffering: 重定向到文件时保持逐行写入，避免与子进程输出乱序
    sys.stdout.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
    sys.stderr.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
except Exception:
    pass

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PY = sys.executable
DEFAULT_MODEL = os.path.join(os.path.dirname(BASE), "MahjongCopilot",
                             "models", "mortal_582500.pth")
SAMPLES = os.path.join(BASE, "data", "samples")
LOGS = os.path.join(BASE, "out", "logs")
BATCH_DIR = os.path.join(SAMPLES, "batches")
USED_FILE = os.path.join(SAMPLES, "used_chunks.json")
BEST_FILE = os.path.join(BASE, "out", "loop", "best_model.txt")  # 断点续训记录

# 以 `python train/autopilot.py` 运行时 sys.path[0] 是 train/ 目录，
# 需把项目根放回 path 才能 `from train.xxx import ...`
sys.path.insert(0, BASE)

from train.train_loop import run, latest_pth, evaluate, archive_model  # noqa: E402
from train.safety import (acquire_single_instance, release_single_instance,
                          check_model_health)  # noqa: E402


def load_batch_queue():
    """扫描未用样本 → 按 chunk 分组 → 批次队列（跳过已用 chunk）。

    返回 [{chunk, parts:[绝对路径...]}]，按 chunk 名排序。
    """
    marker = os.path.join(SAMPLES, "current_cycle.txt")
    ref = ""
    if os.path.exists(marker):
        ref = open(marker, encoding="utf-8").read().strip()
    parts = []
    if ref.startswith("@"):
        parts = [l.strip() for l in open(ref[1:], encoding="utf-8") if l.strip()]
    elif ref and os.path.exists(ref):
        parts = [ref]                       # 单 npz → 一整批
    if not parts:
        parts = sorted(glob.glob(os.path.join(SAMPLES, "_chunks", "**",
                                              "chunk_*.npz"), recursive=True))
    if not parts:
        print("⚠ 未找到任何样本批次")
        return []

    used = set()
    if os.path.exists(USED_FILE):
        try:
            import json as _j
            used = set(_j.load(open(USED_FILE, encoding="utf-8")))
        except Exception:
            used = set()

    batches = {}                            # chunk 名 → part 列表
    for p in parts:
        b = os.path.basename(p)
        key = "_".join(b.split("_")[:2]) if b.startswith("chunk_") else b
        batches.setdefault(key, []).append(p)

    queue = []
    for key in sorted(batches):
        if key in used:
            print(f"  ↪ 跳过已用批次 {key}")
            continue
        queue.append({"chunk": key, "parts": sorted(batches[key])})
    print(f"📦 未用样本批次: {len(queue)} 个（{sum(len(q['parts']) for q in queue)} part）")
    return queue


def write_batch_file(parts):
    """把一批 part 写成 @文件，返回给 train_supervised --data 用。"""
    os.makedirs(BATCH_DIR, exist_ok=True)
    base = os.path.basename(parts[0]).split("_p")[0]     # "chunk_0"
    path = os.path.join(BATCH_DIR, f"batch_{base}.txt")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(os.path.abspath(p) for p in parts))
    return "@" + path


def mark_used(batch):
    """标记一批样本已用（防止下次重复训练）。"""
    import json as _j
    used = set()
    if os.path.exists(USED_FILE):
        try:
            used = set(_j.load(open(USED_FILE, encoding="utf-8")))
        except Exception:
            used = set()
    used.add(batch["chunk"])
    os.makedirs(os.path.dirname(USED_FILE), exist_ok=True)
    with open(USED_FILE, "w", encoding="utf-8") as f:
        _j.dump(sorted(used), f, ensure_ascii=False, indent=1)
    print(f"  🗂 批次 {batch['chunk']} 已标记用毕（下次跳过）")


def convert_new_batches(collect_limit):
    """增量转换新 json → 新批次（每个新 chunk 一批）。返回批次列表或 []。

    仅在训练暂停（批次耗尽）时调用，避免与训练抢 GPU/CPU。
    """
    cycle_ts = time.strftime("%Y%m%d_%H%M%S")
    out = os.path.join(SAMPLES, f"cycle_{cycle_ts}.npz")
    run(f'{PY} tools/collect_mp.py --limit {collect_limit} --out "{out}"',
        tag="增量采集补充样本")
    parts_txt = out + ".parts.txt"
    if not os.path.exists(parts_txt):
        print("ℹ 增量采集无新样本（json 也还没攒够）")
        return []
    parts = [l.strip() for l in open(parts_txt, encoding="utf-8") if l.strip()]
    batches = {}
    for p in parts:
        b = os.path.basename(p)
        key = "_".join(b.split("_")[:2]) if b.startswith("chunk_") else b
        batches.setdefault(key, []).append(p)
    queue = [{"chunk": k, "parts": sorted(v)} for k, v in sorted(batches.items())]
    n = sum(len(q["parts"]) for q in queue)
    print(f"✅ 新转换 {len(queue)} 批样本（{n} part），追加到批次队列")
    return queue


def build_opponent_pool(champion, pool_size, exclude_model):
    """自对弈对手池：champion + 最近 pool_size-1 个历史产出模型。

    自对弈本质是与"自己的最近版本"对弈（而非固定对手），让对手随训练
    进化，避免过拟合单一策略。返回逗号分隔的模型文件列表。
    """
    pool = [champion]
    hist = sorted(
        glob.glob(os.path.join(BASE, "out", "loop", "round*_sup*.pth")) +
        glob.glob(os.path.join(BASE, "out", "loop", "round*_rl", "*.pth")) +
        glob.glob(os.path.join(BASE, "out", "loop", "rl_only*", "*.pth")),
        key=os.path.getmtime)
    added = {os.path.abspath(champion)}
    excl = os.path.abspath(exclude_model)
    for m in reversed(hist):            # 从最新开始收集
        if len(pool) >= pool_size:
            break
        am = os.path.abspath(m)
        if am not in added and am != excl:
            pool.append(m)
            added.add(am)
    return ",".join(pool)


def background_download(limit, interval=300):
    """后台线程：持续增量下载天凤牌谱（子进程，输出重定向避免刷屏）。

    纯网络 IO，与 GPU 训练并行无争抢；已下载的 json 自动跳过。
    """
    os.makedirs(LOGS, exist_ok=True)
    logfile = open(os.path.join(LOGS, "fetch_background.log"), "a",
                   encoding="utf-8")
    env = dict(os.environ)
    env["PYTHONUNBUFFERED"] = "1"
    while True:
        try:
            subprocess.run(f'{PY} tools/fetch_tenhou.py --all --limit {limit}',
                           shell=True, cwd=BASE, env=env,
                           stdout=logfile, stderr=logfile)
            logfile.flush()
            print(f"🌐 后台下载一轮完成（日志 → out/logs/fetch_background.log）",
                  flush=True)
        except Exception as e:
            print(f"⚠ 后台下载失败: {e}", flush=True)
        time.sleep(interval)


def main():
    ap = argparse.ArgumentParser(description="混合循环训练（监督↔自对弈交替 → 样本尽后纯自对弈）")
    ap.add_argument("--base", default=DEFAULT_MODEL)
    ap.add_argument("--champion", default=DEFAULT_MODEL)
    ap.add_argument("--sup_epochs", type=int, default=5)
    ap.add_argument("--rl_games", type=int, default=100)
    ap.add_argument("--rl_epochs", type=int, default=1)
    ap.add_argument("--eval_games", type=int, default=8)
    ap.add_argument("--patience", type=int, default=2,
                    help="表现分连续几次评估未提升则判收敛（早停）")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--download", type=int, default=100000,
                    help="后台储备下载局数（0=不下载；默认10万局≈1GB）")
    ap.add_argument("--max_batches", type=int, default=0,
                    help="交替循环最多处理的样本批数（0=不限；验证用）")
    ap.add_argument("--max_rl_rounds", type=int, default=50,
                    help="纯自对弈阶段最大轮数（安全阀）")
    ap.add_argument("--collect_limit", type=int, default=5000,
                    help="样本耗尽时一次增量采集的牌谱局数上限")
    ap.add_argument("--opp_pool", type=int, default=3,
                    help="自对弈对手池大小（champion + 最近 N-1 个历史模型，默认3）")
    args = ap.parse_args()
    if args.device == "cuda":
        import torch
        if not torch.cuda.is_available():
            args.device = "cpu"

    # 🛡 单实例锁：防止重复启动训练竞争写模型（曾导致污染）
    lock_file = os.path.join(BASE, "out", "loop", "autopilot.lock")
    _ok_lock, _lock_msg = acquire_single_instance(lock_file)
    if not _ok_lock:
        print(f"❌ {_lock_msg}")
        return
    print(f"🛡 {_lock_msg}")

    os.makedirs(os.path.join(BASE, "out", "loop"), exist_ok=True)

    # ---- 断点续训：上次中断的最佳模型优先作为 base ----
    if os.path.exists(BEST_FILE):
        try:
            prev_best = open(BEST_FILE, encoding="utf-8").read().strip()
            if prev_best and os.path.exists(prev_best):
                # 🛡 续训前健康验证：污染模型绝不再续
                _ok_h, _msg_h = check_model_health(prev_best)
                if _ok_h:
                    args.base = prev_best
                    print(f"↻ 断点续训: 从上次最佳继续 {os.path.basename(prev_best)}")
                else:
                    print(f"⚠ 上次最佳不健康（{_msg_h}），回退用原始 base 重新开始")
        except Exception:
            pass

    # ---- 后台下载线程（与训练并行）----
    if args.download > 0:
        threading.Thread(target=background_download, args=(args.download,),
                         daemon=True).start()
        print(f"🌐 后台下载线程已启动（储备 {args.download} 局，"
              f"输出 → out/logs/fetch_background.log）")

    # ---- 批次队列 ----
    queue = load_batch_queue()
    if not queue:
        print("⚠ 无未用样本，直接进入纯自对弈阶段")

    ns = argparse.Namespace(champion=args.champion)
    best_score = 0.0
    best_model = None
    best_tag = "无"
    no_improve = 0
    current = args.base
    rnd = 1
    processed = 0

    # ---- 交替循环：监督一批 → 自对弈强化 → 评估 → 下一批 ----
    total_batches = len(queue) + processed
    while queue:
        if args.max_batches and processed >= args.max_batches:
            print(f"⏹ 达到 --max_batches {args.max_batches}，停止交替（验证模式）")
            break
        batch = queue.pop(0)
        bfile = write_batch_file(batch["parts"])
        n_part = len(batch["parts"])
        print(f"\n{'#'*70}\n# 样本批次 {batch['chunk']} ({n_part} part) 监督训练"
              f"  【批次 {processed+1}/{total_batches}】\n{'#'*70}")

        # ① 监督训练该批（从当前最佳模型继续）
        sup_out = os.path.join(BASE, "out", "loop", f"round{rnd}_sup")
        run(f'{PY} train/train_supervised.py --data "{bfile}" --base "{current}" '
            f'--epochs {args.sup_epochs} --device {args.device} '
            f'--save_every 500 --keep_checkpoints 5 '
            f'--name "批{rnd}监督" --out {sup_out}',
            tag=f"批{rnd} 监督训练 {batch['chunk']}")
        sup_model = latest_pth(f"round{rnd}_sup")
        if not sup_model:
            print(f"⚠ 监督训练未产出模型，停止训练（排查原因，防止污染传播）")
            break
        # 🛡 监督产出模型健康验证（防污染传播到 RL/下一批）
        _ok_h, _msg_h = check_model_health(sup_model)
        if not _ok_h:
            print(f"❌ 监督产出模型不健康（{_msg_h}），停止训练（防止污染链）")
            break

        # ② 自对弈强化（从监督后模型继续）
        rl_out = os.path.join(BASE, "out", "loop", f"round{rnd}_rl")
        opp_pool = build_opponent_pool(args.champion, args.opp_pool, sup_model)
        run(f'{PY} train/train_rl.py --base "{sup_model}" --opponent {args.champion} '
            f'--opponents "{opp_pool}" --games {args.rl_games} --epochs {args.rl_epochs} '
            f'--device {args.device} --out {rl_out}/round{rnd}_rl',
            tag=f"批{rnd} 自对弈强化")
        rl_model = latest_pth(f"round{rnd}_rl") or sup_model
        # 🛡 RL 产出模型健康验证
        _ok_h, _msg_h = check_model_health(rl_model)
        if not _ok_h:
            print(f"❌ RL 产出模型不健康（{_msg_h}），停止训练（防止污染链）")
            break

        # ③ 评估表现分（自对弈评估）
        print(f"  ⏳ 自对弈评估 {args.eval_games} 局，请稍候…", flush=True)
        s = evaluate(rl_model, args.champion, args.eval_games, args.device)
        print(f"📊 批{rnd} 表现分: {s:.2f}")

        # ④ 归档 + 更新 best（报告跟着模型走）
        rl_reports = glob.glob(os.path.join(rl_out, "rl_report_*.md"))
        archive_model(rl_model, ns, f"autopilot_batch{rnd}_{batch['chunk']}", s,
                      report_name=f"批{rnd}监督", report_files=rl_reports)
        if s > best_score:
            best_score, best_model = s, rl_model
            best_tag = f"批{rnd}({batch['chunk']}) 自对弈强化"
            no_improve = 0
            try:
                with open(BEST_FILE, "w", encoding="utf-8") as f:
                    f.write(rl_model)     # 断点续训：记录最新最佳
            except Exception:
                pass
        else:
            no_improve += 1
        mark_used(batch)
        current = best_model
        processed += 1
        rnd += 1
        # 后台储备进度（不打断训练）
        n_json = len(glob.glob(os.path.join(BASE, "data", "raw", "logs", "*.json")))
        print(f"  🌐 后台储备: 已抓 {n_json} 局牌谱", flush=True)

        # ⑤ 批次耗尽 → 尝试增量转换补批
        if not queue:
            new_b = convert_new_batches(args.collect_limit)
            if new_b:
                print(f"🔄 新转换 {len(new_b)} 批样本，继续交替循环")
                queue.extend(new_b)
                continue
            else:
                print("ℹ 无新牌谱可转换，进入纯自对弈阶段")
                break

    # ---- 纯自对弈阶段（样本用尽 / 验证模式）----
    print(f"\n{'#'*70}\n# 纯自对弈强化阶段（表现分早停收敛）\n{'#'*70}")
    rl_round = 0
    while rl_round < args.max_rl_rounds:
        rl_round += 1
        rl_out = os.path.join(BASE, "out", "loop", f"rl_only_{rnd}")
        opp_pool = build_opponent_pool(args.champion, args.opp_pool, current)
        run(f'{PY} train/train_rl.py --base "{current}" --opponent {args.champion} '
            f'--opponents "{opp_pool}" --games {args.rl_games} --epochs {args.rl_epochs} '
            f'--device {args.device} --out {rl_out}/round{rnd}_rl',
            tag=f"纯自对弈轮{rl_round}")
        m = latest_pth(f"round{rnd}_rl") or current
        # 🛡 纯自对弈产出模型健康验证
        _ok_h, _msg_h = check_model_health(m)
        if not _ok_h:
            print(f"❌ 纯自对弈产出模型不健康（{_msg_h}），停止")
            break
        print(f"  ⏳ 自对弈评估 {args.eval_games} 局，请稍候…", flush=True)
        s = evaluate(m, args.champion, args.eval_games, args.device)
        print(f"📊 纯自对弈轮{rl_round} 表现分: {s:.2f}")
        rl_reports = glob.glob(os.path.join(rl_out, "rl_report_*.md"))
        archive_model(m, ns, f"autopilot_rl_only{rl_round}", s,
                      report_files=rl_reports)
        if s > best_score:
            best_score, best_model = s, m
            best_tag = f"纯自对弈轮{rl_round}"
            no_improve = 0
            try:
                with open(BEST_FILE, "w", encoding="utf-8") as f:
                    f.write(m)
            except Exception:
                pass
        else:
            no_improve += 1
        current = best_model
        rnd += 1
        if no_improve >= args.patience:
            print(f"⏹ 连续 {no_improve} 轮未提升，自对弈已收敛，停止")
            break

    # ---- 导出最终模型 + 评估报告 ----
    if best_model:
        print(f"\n🎯 最佳模型: {best_model} (表现分 {best_score:.2f}, 出自 {best_tag})")
        run(f'{PY} eval/export_model.py --model "{best_model}" '
            f'--champion {args.champion} --eval_games {args.eval_games} '
            f'--device {args.device}', tag="导出最终模型 + 评估报告")
    else:
        print("❌ 未产生可用模型")
    release_single_instance(lock_file)   # 释放单实例锁


if __name__ == "__main__":
    main()
