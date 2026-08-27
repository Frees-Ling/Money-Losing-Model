"""天凤 JSON log → mjai 事件流转换器。

输入: 天凤 mjlog2json.cgi 返回的 JSON（{"ver","ref","log":[...]}）
输出: mjai 协议事件序列（与 game/game_state.py 生成给 libriichi.mjai.Bot 的事件同构），
      以及每步"天凤实际动作标签"（用于监督采集）。

天凤编码规则（已通过真实牌谱验证）:
    瓦片: 11-19万, 21-29筒, 31-39索, 41=东 42=南 43=西 44=北 45=白 46=發 47=中
    赤宝: 51=赤5万, 52=赤5筒, 53=赤5索
    摸序列(每玩家): 数字=摸到的新牌; "cXXX"=吃; "pXXX"=碰;
                    "kXXXX"=大明杠; "NNNNpNN"/"NNpNNNN"=加杠; "NNNNNNaNN"=暗杠
    打序列(每玩家): 60=摸切; 数字=手切; "rNN"=立直宣言+打出; "f44"=打出北
    每局 log[i]: [0]seed[局,本场,供托] [1]分数 [2]宝牌? [3]宣言
                 [4+i*3]配牌 [5+i*3]摸 [6+i*3]打 (i=0..3)  [16]结果

用法:
    python tools/tenhou_convert.py --log data/raw/logs/xxx.json   # 单局验证
    python tools/tenhou_convert.py --verify                        # 批量验证
"""

import argparse
import json
import os
import sys

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# ---------------------------------------------------------------------------
# 天凤瓦片解码
# ---------------------------------------------------------------------------

ZIHATSU = {41: "E", 42: "S", 43: "W", 44: "N", 45: "P", 46: "F", 47: "C"}
TILE_ORDER = ["1m","2m","3m","4m","5m","6m","7m","8m","9m",
              "1p","2p","3p","4p","5p","6p","7p","8p","9p",
              "1s","2s","3s","4s","5s","6s","7s","8s","9s",
              "E","S","W","N","P","F","C"]


def decode_tile(code) -> str:
    if isinstance(code, str):
        code = int(code)
    if 11 <= code <= 19:
        return f"{code - 10}m"
    if 21 <= code <= 29:
        return f"{code - 20}p"
    if 31 <= code <= 39:
        return f"{code - 30}s"
    if 41 <= code <= 47:
        return ZIHATSU[code]
    if code == 51:
        return "5mr"
    if code == 52:
        return "5pr"
    if code == 53:
        return "5sr"
    raise ValueError(f"未知瓦片码: {code}")


def decode_hand(codes: list) -> list:
    return [decode_tile(c) for c in codes if isinstance(c, int)]


def sort_tiles(tiles: list) -> list:
    key = {"5mr": "5m", "5pr": "5p", "5sr": "5s"}
    return sorted(tiles, key=lambda t: TILE_ORDER.index(key.get(t, t)))


def furou_parse(mark: str):
    """解析摸序列中的副露标记 → (type, 牌码段)。

    规则（已通过真实牌谱验证）:
        摸序列: "cXXX"=吃; 任何含 p 的("pXXX"/"NNNNpNN"/"NNpNNNN")=碰
        打序列: "rNN"=立直; "fNN"=打北; "kNNNNNNNN"开头=大明杠;
                含 "a"=暗杠; 中间 "k"=加杠
    """
    if mark.startswith("c"):
        return ("chi", mark[1:])
    if "p" in mark:
        return ("pon", mark.replace("p", ""))
    if "m" in mark:
        return ("daiminkan", mark.split("m")[1])
    if mark.startswith("k") and mark[1:].isdigit():
        return ("daiminkan", mark[1:])
    if "a" in mark:
        return ("ankan", mark.split("a")[1])
    if "k" in mark:
        return ("kakan", mark.split("k")[1])
    return (None, None)


# ---------------------------------------------------------------------------
# 每局 → mjai 事件序列
# ---------------------------------------------------------------------------

def _tile_seq(codes: str) -> list:
    """把连续 2 位一组的码串转成 mjai 瓦片列表。"""
    return [decode_tile(codes[i:i+2]) for i in range(0, len(codes), 2)]


def parse_kyoku(kyoku: list) -> dict:
    seed = kyoku[0]
    kyoku_no, honba, kyotaku = seed[0], seed[1], seed[2]
    scores = kyoku[1]
    oya = kyoku_no % 4                      # 东1局起家=玩家0（验证中）

    hands = [decode_hand(kyoku[4]), decode_hand(kyoku[7]),
             decode_hand(kyoku[10]), decode_hand(kyoku[13])]
    # 三麻或异常（某家配牌不足 13）→ 返回 None，调用方跳过
    if any(len(h) != 13 for h in hands):
        return None
    # 含 0（异常/中途退出）→ 跳过
    if any(0 in seq for seq in [kyoku[5], kyoku[6], kyoku[8], kyoku[9],
                                kyoku[11], kyoku[12], kyoku[14], kyoku[15]]):
        return None
    actions = [kyoku[5], kyoku[8], kyoku[11], kyoku[14]]   # 摸序列（含碰/吃标记）
    discs = [kyoku[6], kyoku[9], kyoku[12], kyoku[15]]      # 打序列（含杠标记）

    bakaze = "E" if kyoku_no < 4 else "S"
    dora_marker = None
    if len(kyoku) > 2 and isinstance(kyoku[2], list) and kyoku[2]:
        try:
            dora_marker = decode_tile(kyoku[2][0])
        except Exception:
            dora_marker = None

    events = [{
        "type": "start_kyoku",
        "bakaze": bakaze, "dora_marker": dora_marker or "5m", "honba": honba,
        "kyoku": kyoku_no % 4 + 1, "kyotaku": kyotaku, "oya": oya,
        "scores": scores,
        "tehais": [hands[0], hands[1], hands[2], hands[3]],
    }]
    labels = []
    last_tsumo = {}                         # {seat: 刚摸的牌}
    last_discard_pai = {}                   # {seat: 刚打的牌}
    pon_set = [set(), set(), set(), set()]  # 各家碰过的牌（判断加杠）

    ap = [0, 0, 0, 0]                       # actions 指针
    dp = [0, 0, 0, 0]                       # discs 指针
    pending_pai = [None]                    # 最近一次打出的牌（供副露用）

    def next_furou(last_seat: int, last_pai):
        """打牌后检查哪家要副露（验证牌匹配，防止标记错位）。"""
        for p in ((last_seat + 1) % 4, (last_seat + 2) % 4, (last_seat + 3) % 4):
            if ap[p] >= len(actions[p]):
                continue
            m = actions[p][ap[p]]
            if not isinstance(m, str):
                continue
            ftype, codes = furou_parse(m)
            if ftype == "chi":
                if p == (last_seat + 3) % 4 and last_pai and last_pai in _tile_seq(codes):
                    return p
            elif ftype in ("pon", "daiminkan"):
                if last_pai and _tile_seq(codes)[0] == last_pai:
                    return p
        return None

    seat = oya
    safety = 0
    while safety < 400:
        safety += 1
        # ---- seat 摸或副露 ----
        if ap[seat] >= len(actions[seat]):
            break
        m = actions[seat][ap[seat]]
        if isinstance(m, str):
            ftype, codes = furou_parse(m)
            ap[seat] += 1
            if ftype == "chi":
                three = _tile_seq(codes)
                target = (seat + 3) % 4
                pai = pending_pai[0] if pending_pai[0] in three else three[1]
                consumed = [t for t in three if t != pai]  # 2 张（自己）
                events.append({"type": "chi", "actor": seat, "target": target,
                               "pai": pai, "consumed": sort_tiles(consumed)})
                labels.append(("chi", consumed))
            elif ftype == "pon":
                pai = _tile_seq(codes)[0]
                target = None
                for s, p_ in last_discard_pai.items():
                    if p_ == pai:
                        target = s
                        break
                target = target if target is not None else (seat + 3) % 4
                pon_set[seat].add(pai)
                events.append({"type": "pon", "actor": seat, "target": target,
                               "pai": pai, "consumed": [pai]*2})
                labels.append(("pon", pai))
            elif ftype == "daiminkan":
                pai = _tile_seq(codes)[0]
                target = None
                for s, p_ in last_discard_pai.items():
                    if p_ == pai:
                        target = s
                        break
                target = target if target is not None else (seat + 3) % 4
                events.append({"type": "daiminkan", "actor": seat, "target": target,
                               "pai": pai, "consumed": [pai]*3})
                labels.append(("daiminkan", pai))
            else:
                raise ValueError(f"摸序列未知标记: {m}")
        else:
            tile = decode_tile(m)
            ap[seat] += 1
            events.append({"type": "tsumo", "actor": seat, "pai": tile})
            labels.append(("tsumo", tile))
            last_tsumo[seat] = tile

        # ---- seat 打或杠 ----
        if dp[seat] >= len(discs[seat]):
            break
        d = discs[seat][dp[seat]]
        if isinstance(d, str) and not d.startswith(("r", "f")) and ("k" in d or "a" in d):
            # 杠标记：k开头/含a/k中间 → 大明杠/暗杠/加杠
            dp[seat] += 1
            ftype, codes = furou_parse(d)
            pai = _tile_seq(codes)[0]
            if "a" in d:
                events.append({"type": "ankan", "actor": seat, "consumed": [pai]*4})
                labels.append(("ankan", pai))
            elif pai in pon_set[seat]:
                events.append({"type": "kakan", "actor": seat, "pai": pai,
                               "consumed": [pai]*3})
                labels.append(("kakan", pai))
            else:
                target = None
                for s, p_ in last_discard_pai.items():
                    if p_ == pai:
                        target = s
                        break
                events.append({"type": "daiminkan", "actor": seat,
                               "target": target if target is not None else (seat + 3) % 4,
                               "pai": pai, "consumed": [pai]*3})
                labels.append(("daiminkan", pai))
            # 杠后补牌：回到摸（seat 不变）
            continue
        else:
            dp[seat] += 1
            if d == 60:
                pai = last_tsumo.get(seat)
                events.append({"type": "dahai", "actor": seat, "pai": pai, "tsumogiri": True})
                labels.append(("dahai", pai))
                last_discard_pai[seat] = pai
            elif isinstance(d, str) and d.startswith("r"):
                events.append({"type": "reach", "actor": seat})
                labels.append(("reach", None))
                pai = decode_tile(d[1:]) if d[1:] != "60" else last_tsumo.get(seat)
                events.append({"type": "dahai", "actor": seat, "pai": pai,
                               "tsumogiri": d[1:] == "60"})
                labels.append(("dahai", pai))
                last_discard_pai[seat] = pai
            elif isinstance(d, str) and d.startswith("f"):
                pai = decode_tile(d[1:])
                events.append({"type": "dahai", "actor": seat, "pai": pai, "tsumogiri": False})
                labels.append(("dahai", pai))
                last_discard_pai[seat] = pai
            elif isinstance(d, str):
                raise ValueError(f"打序列未知字符串: {d}")
            else:
                pai = decode_tile(d)
                events.append({"type": "dahai", "actor": seat, "pai": pai, "tsumogiri": False})
                labels.append(("dahai", pai))
                last_discard_pai[seat] = pai

            # 打牌后：检查副露
            sub = next_furou(seat, last_discard_pai.get(seat))
            pending_pai[0] = last_discard_pai.get(seat)
            seat = sub if sub is not None else (seat + 1) % 4

    end = kyoku[16] if len(kyoku) > 16 else None
    return {"events": events, "labels": labels, "end": end,
            "seed": seed, "scores": scores, "oya": oya}


def parse_log(json_log: dict) -> list[dict]:
    return [r for r in (parse_kyoku(k) for k in json_log["log"]) if r is not None]


def verify(log_path: str, verbose: bool = False) -> int:
    j = json.load(open(log_path, encoding="utf-8"))
    results = parse_log(j)
    if verbose:
        print(f"\n=== {os.path.basename(log_path)} ===")
        for i, r in enumerate(results):
            end_str = str(r["end"])[:60] if r["end"] else "?"
            print(f"  局{i}: seed={r['seed']} 事件数={len(r['events'])} 结束={end_str}")
    return len(results)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", default=None)
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--limit", type=int, default=50)
    args = ap.parse_args()

    if args.verify:
        import glob
        files = sorted(glob.glob(os.path.join(BASE, "data", "raw", "logs", "*.json")))[: args.limit]
        ok = fail = 0
        for f in files:
            try:
                verify(f)
                ok += 1
            except Exception as e:
                fail += 1
                if fail <= 5:
                    print(f"  解析失败 {os.path.basename(f)}: {type(e).__name__}: {e}")
        print(f"\n批量验证: {ok} 成功, {fail} 失败 (共 {len(files)})")
    elif args.log:
        verify(args.log, verbose=True)


if __name__ == "__main__":
    main()
