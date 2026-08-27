"""从牌谱采集训练样本：天凤事件流 → (obs, mask, action)。

采集方式（完整版 libriichi）:
    1. tenhou_convert.py 把天凤 JSON log 转成 mjai 事件流
    2. libriichi.mjai.Bot(can_act=False) 逐事件推进状态
    3. 在 target_seat 决策点，用 bot.state.encode_obs(4, False) 直接取 (obs, mask)
    4. 监督标签 = 天凤实际动作映射到 mask 索引

样本格式: {"obs": [1012,34], "mask": [46] bool, "action": int}

用法:
    python tools/collect.py --logs data/raw/logs --limit 100 \
        --model ... --device cuda --out data/samples/set1.json
"""

import argparse
import glob
import json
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

from tools.tenhou_convert import parse_log  # noqa: E402

MJAI_MASK_LIST = [
    "1m","2m","3m","4m","5m","6m","7m","8m","9m",
    "1p","2p","3p","4p","5p","6p","7p","8p","9p",
    "1s","2s","3s","4s","5s","6s","7s","8s","9s",
    "E","S","W","N","P","F","C",
    "5mr","5pr","5sr",
    "reach","chi_low","chi_mid","chi_high","pon","kan_select","hora","ryukyoku","none",
]
IDX = {t: i for i, t in enumerate(MJAI_MASK_LIST)}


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
                        version=cfg["control"]["version"], name="mortal")


def act_to_idx(act_type, pai):
    if act_type == "dahai" and pai is not None:
        return IDX.get(pai)
    if act_type == "reach":
        return IDX["reach"]
    if act_type == "pon":
        return IDX["pon"]
    if act_type in ("ankan", "kakan", "daiminkan"):
        return IDX["kan_select"]
    if act_type == "hora":
        return IDX["hora"]
    if act_type == "chi":
        return IDX["chi_mid"]
    if act_type == "none":
        return IDX["none"]
    return None


def collect_game(bot, events: list, target_seat: int,
                 obs_list: list, mask_list: list, action_list: list, stats: dict,
                 max_samples: int = 0):
    n = len(events)
    if max_samples and len(action_list) >= max_samples:
        return
    # start_kyoku 不带 can_act（初始化对局）
    bot.react(json.dumps(events[0]))
    for ei in range(1, n):
        ev = events[ei]
        etype = ev["type"]
        actor = ev.get("actor", -1)
        bot.react(json.dumps({**ev, "can_act": False}))

        # 决策点 A：target_seat 摸牌后
        if etype == "tsumo" and actor == target_seat:
            nxt = events[ei + 1] if ei + 1 < n else None
            if nxt and nxt.get("actor") == target_seat:
                idx = act_to_idx(nxt["type"], nxt.get("pai"))
                obs, mask = bot.state.encode_obs(4, False)
                if idx is not None and mask[idx]:
                    obs_list.append(np.asarray(obs, dtype=np.float32))
                    mask_list.append(np.asarray(mask, dtype=bool))
                    action_list.append(idx)
                    stats["n_act"] += 1
        # 决策点 B：其他玩家打牌后
        elif etype == "dahai" and actor != target_seat:
            obs, mask = bot.state.encode_obs(4, False)
            sub_idx = [IDX["chi_low"], IDX["chi_mid"], IDX["chi_high"],
                       IDX["pon"], IDX["kan_select"], IDX["hora"]]
            has_option = any(mask[a] for a in sub_idx)
            nxt = events[ei + 1] if ei + 1 < n else None
            if nxt and nxt.get("actor") == target_seat and \
               nxt["type"] in ("chi", "pon", "daiminkan", "hora"):
                idx = act_to_idx(nxt["type"], nxt.get("pai"))
                if idx is not None and mask[idx]:
                    obs_list.append(np.asarray(obs, dtype=np.float32))
                    mask_list.append(np.asarray(mask, dtype=bool))
                    action_list.append(idx)
                    stats["n_act"] += 1
            elif has_option:
                if stats["n_pass"] % 5 == 0:
                    obs_list.append(np.asarray(obs, dtype=np.float32))
                    mask_list.append(np.asarray(mask, dtype=bool))
                    action_list.append(IDX["none"])
                stats["n_pass"] += 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--logs", default=os.path.join(BASE, "data", "raw", "logs"))
    ap.add_argument("--limit", type=int, default=30)
    ap.add_argument("--model", default=os.path.join(os.path.dirname(BASE),
                                                    "MahjongCopilot", "models", "mortal_582500.pth"))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    import libriichi

    device = args.device if args.device != "cuda" or torch.cuda.is_available() else "cpu"
    engine = load_engine(args.model, device)

    files = sorted(glob.glob(os.path.join(args.logs, "*.json")))[: args.limit]
    obs_list, mask_list, action_list = [], [], []
    stats = {"games": 0, "n_act": 0, "n_pass": 0}
    for f in files:
        j = json.load(open(f, encoding="utf-8"))
        parsed_list = parse_log(j)
        for seat in range(4):
            bot = libriichi.mjai.Bot(engine, seat)
            try:
                bot.react(json.dumps({"type": "start_game", "id": seat}))
                for parsed in parsed_list:
                    collect_game(bot, parsed["events"], seat,
                                 obs_list, mask_list, action_list, stats)
            except BaseException:
                continue  # 被 libriichi 拒绝的对局，跳过
        stats["games"] += 1
        if stats["games"] % 5 == 0:
            print(f"  已处理 {stats['games']} 局, 有效样本 {stats['n_act']}, 过 {stats['n_pass']}")

    if not action_list:
        print("!! 未采集到样本")
        return
    import numpy as np
    out = args.out or os.path.join(BASE, "data", "samples", "tenhou.npz")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    obs = np.stack(obs_list)
    mask = np.stack(mask_list)
    action = np.array(action_list, dtype=np.int64)
    # 过滤非法样本（保险）
    valid = mask[np.arange(len(action)), action]
    obs, mask, action = obs[valid], mask[valid], action[valid]
    np.savez(out, obs=obs, mask=mask, action=action)
    print(f"完成: {len(obs)} 样本（过滤非法 {len(action_list)-len(obs)}）→ {out}")
    print(f"统计: {stats}  文件大小 {os.path.getsize(out)/1e6:.0f}MB")


if __name__ == "__main__":
    main()
