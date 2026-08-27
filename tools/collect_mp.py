"""多进程并行采集训练样本（加速大量牌谱采集）。

原理:
    把牌谱文件分成 N 份，每份一个子进程独立采集（各加载一份引擎，CPU 即可，
    因为 encode_obs 不依赖 GPU 推理），最后合并成一个大 npz。

用法:
    python tools/collect_mp.py --limit 3000 --workers 4 \
        --out data/samples/tenhou_full.npz

注意:
    encode_obs 是 CPU 运算（libriichi），多进程并行能显著加速。
    GPU 版引擎留给训练，采集用 CPU 引擎即可（本脚本 load 到 cpu）。
"""

import argparse
import glob
import json
import multiprocessing as mp
import os
import sys

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)

from tools.collect import load_engine, collect_game  # noqa: E402
from tools.tenhou_convert import parse_log  # noqa: E402


def worker(chunk_files, chunk_idx, out_dir, model_file, per_game_limit=0):
    """采集一批文件，保存到 out_dir/chunk_{idx}.npz。"""
    import json as _json
    import numpy as np
    import torch  # noqa: F401
    import libriichi

    device = "cpu"  # 采集用 CPU 引擎（encode_obs 不依赖 GPU）
    try:
        engine = load_engine(model_file, device)
    except Exception as e:
        print(f"worker{chunk_idx} 引擎加载失败: {e}")
        return 0

    obs_list, mask_list, action_list = [], [], []
    stats = {"games": 0, "n_act": 0, "n_pass": 0}
    processed = []           # 已成功处理的文件（供增量记录）
    SAVE_EVERY = 5000        # 每累积 5000 样本写盘一次（防内存爆）
    part_idx = 0

    def flush():
        nonlocal obs_list, mask_list, action_list, part_idx
        if not action_list:
            return
        obs = np.stack(obs_list)
        mask = np.stack(mask_list)
        action = np.array(action_list, dtype=np.int64)
        valid = mask[np.arange(len(action)), action]
        obs, mask, action = obs[valid], mask[valid], action[valid]
        os.makedirs(out_dir, exist_ok=True)
        np.savez(os.path.join(out_dir, f"chunk_{chunk_idx}_p{part_idx}.npz"),
                 obs=obs, mask=mask, action=action)
        part_idx += 1
        obs_list, mask_list, action_list = [], [], []   # 释放内存

    from tqdm import tqdm
    for f in tqdm(chunk_files, desc=f"worker{chunk_idx}", unit="局",
                  colour="blue", position=chunk_idx, leave=False):
        try:
            j = json.load(open(f, encoding="utf-8"))
            parsed_list = parse_log(j)
            for seat in range(4):
                bot = libriichi.mjai.Bot(engine, seat)
                try:
                    bot.react(_json.dumps({"type": "start_game", "id": seat}))
                    for parsed in parsed_list:
                        # 每局独立收集（per_game_limit 只限制单局），再合并
                        l_obs, l_mask, l_act = [], [], []
                        collect_game(bot, parsed["events"], seat,
                                     l_obs, l_mask, l_act, stats,
                                     max_samples=per_game_limit)
                        obs_list.extend(l_obs)
                        mask_list.extend(l_mask)
                        action_list.extend(l_act)
                        if len(action_list) >= SAVE_EVERY:
                            flush()      # 定期写盘释放内存
                except BaseException:
                    continue
        except BaseException:
            continue
        stats["games"] += 1
        processed.append(f)

    flush()   # 写剩余
    print(f"worker{chunk_idx}: {stats['games']} 局, {stats['n_act']} 有效样本")
    return processed


def main():
    import numpy as np   # noqa: F401  (main 作用域需要)
    ap = argparse.ArgumentParser()
    ap.add_argument("--logs", default=os.path.join(BASE, "data", "raw", "logs"))
    ap.add_argument("--limit", type=int, default=3000)
    ap.add_argument("--workers", type=int, default=14, help="并行进程数（建议=CPU核数-2）")
    ap.add_argument("--per_game_limit", type=int, default=0,
                    help="每局每座位最多采多少样本（0=不限），用于控制总规模")
    ap.add_argument("--model", default=os.path.join(os.path.dirname(BASE),
                                                    "MahjongCopilot", "models", "mortal_582500.pth"))
    ap.add_argument("--out", default=os.path.join(BASE, "data", "samples", "tenhou_full.npz"))
    args = ap.parse_args()

    files = sorted(glob.glob(os.path.join(args.logs, "*.json")))[: args.limit]
    # 增量模式：跳过已采集的牌谱（collected.json 记录）
    collected_file = os.path.join(os.path.dirname(args.out), "collected.json")
    done = set()
    if os.path.exists(collected_file):
        try:
            import json as _j
            done = set(_j.load(open(collected_file, encoding="utf-8")))
        except Exception:
            done = set()
    new_files = [f for f in files if f not in done]
    print(f"待采集: {len(files)} 局, 其中新牌谱 {len(new_files)} 局 "
          f"({args.workers} 进程, 每局限 {args.per_game_limit or '不限'} 样本)")
    if not new_files:
        print("✅ 无新牌谱，跳过采集")
        return
    files = new_files

    # 输出隔离：每次转换用独立子目录（按 out 文件名区分），
    # 避免多次增量转换的 chunk_0 等命名互相覆盖/混杂旧 part
    out_base = os.path.splitext(os.path.basename(args.out))[0]
    chunk_dir = os.path.join(os.path.dirname(args.out), "_chunks", out_base)
    chunks = [files[i:: args.workers] for i in range(args.workers)]
    chunks = [c for c in chunks if c]

    with mp.Pool(args.workers) as pool:
        results = pool.starmap(worker, [(chunk, i, chunk_dir, args.model, args.per_game_limit)
                                        for i, chunk in enumerate(chunks)])

    # 更新已采集记录（增量生效：中断/重试后跳过已采，不重复）
    try:
        import json as _j
        for r in results:
            if isinstance(r, list):
                done.update(r)
        with open(collected_file, "w", encoding="utf-8") as f:
            _j.dump(sorted(done), f)
        print(f"📋 已记录 {len(done)} 局（增量生效，下次跳过）")
    except Exception as e:
        print(f"⚠ 更新采集记录失败: {e}")

    # 低内存合并：把 part 文件列表写到 <out>.parts.txt，训练时直接用多 npz 加载
    parts = sorted(glob.glob(os.path.join(chunk_dir, "chunk_*_p*.npz")))
    if not parts:
        parts = sorted(glob.glob(os.path.join(chunk_dir, "chunk_*.npz")))
    if parts:
        total = sum(len(np.load(f)["action"]) for f in parts)
        parts_txt = args.out + ".parts.txt"
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        with open(parts_txt, "w", encoding="utf-8") as f:
            f.write("\n".join(os.path.abspath(p) for p in parts))
        # 小数据集才真正合并（≤3万样本，内存安全）
        if total <= 30000:
            obs_all = [np.load(f)["obs"] for f in parts]
            mask_all = [np.load(f)["mask"] for f in parts]
            act_all = [np.load(f)["action"] for f in parts]
            np.savez(args.out, obs=np.concatenate(obs_all),
                     mask=np.concatenate(mask_all), action=np.concatenate(act_all))
            print(f"✅ 已合并: {total} 样本 → {args.out}")
        else:
            print(f"✅ 产出 part 文件 {len(parts)} 个，共 {total} 样本")
            print(f"   (大数据集用 parts.txt 加载: {parts_txt})")
    else:
        print("无样本产出")


if __name__ == "__main__":
    main()
