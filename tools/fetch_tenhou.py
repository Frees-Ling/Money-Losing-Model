"""天凤牌谱抓取工具：list.cgi → 凤凰卓(scc) 对局列表 → mjlog2json 牌谱。

抓取链路（已实测打通）:
    https://tenhou.net/sc/raw/list.cgi        → 文件列表（含 scc 凤凰卓每小时文件）
    https://tenhou.net/sc/raw/dat/<scc文件>    → 每行一局，含 log id
    https://tenhou.net/5/mjlog2json.cgi?<id>  → 天凤 JSON log（含完整牌局数据）

数据分层:
    data/raw/logs/<id>.json     天凤 JSON log（mjlog2json 输出）
    data/raw/index.json         log id 索引（来源 scc 文件、时间、对局规则）

用法:
    python tools/fetch_tenhou.py --hours 6            # 抓最近 6 小时凤凰卓牌谱
    python tools/fetch_tenhou.py --days 2             # 抓最近 2 天
    python tools/fetch_tenhou.py --index-only         # 只更新索引（不下载 log）
"""

import argparse
import gzip
import json
import os
import re
import sys
import time
import urllib.request

from tqdm import tqdm

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_DIR = os.path.join(BASE, "data", "raw")
LOGS_DIR = os.path.join(RAW_DIR, "logs")
LIST_URL = "https://tenhou.net/sc/raw/list.cgi"
DAT_URL = "https://tenhou.net/sc/raw/dat/{}"
MJLOG2JSON = "https://tenhou.net/5/mjlog2json.cgi?{}"
UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}


def http_get(url: str, timeout: int = 30, retries: int = 3) -> bytes:
    """GET 请求，失败自动重试（网络抖动时恢复）。"""
    last_ex = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read()
        except Exception as ex:
            last_ex = ex
            if attempt < retries - 1:
                time.sleep(1 + attempt)   # 递增等待
    raise last_ex


def fetch_file_list() -> list[dict]:
    """从 list.cgi 拉取文件列表，返回 [{file, size, type}]。"""
    data = http_get(LIST_URL).decode("utf-8", "replace")
    files = re.findall(r"\{file:'([^']+)',size:(\d+)\}", data)
    out = []
    for f, s in files:
        m = re.match(r"(sc[abcdef])", f)
        out.append({"file": f, "size": int(s), "type": m.group(1) if m else "?"})
    return out


def get_scc_index(hours: int = None, days: int = None) -> list[dict]:
    """收集 scc（凤凰卓）对局索引。返回 [{id, time, rule, players, ...}]。"""
    files = [f for f in fetch_file_list() if f["type"] == "scc"]
    print(f"找到 scc 文件 {len(files)} 个")
    # 按文件名时间排序，取最近 N 个（每个 scc 覆盖 1 小时）
    files.sort(key=lambda f: f["file"])
    if hours:
        files = files[-hours:]
    elif days:
        files = files[-days * 24:]
    if hours or days:
        print(f"选取最近 {len(files)} 个 scc 文件（每小时一个，共约 {len(files)} 小时数据）")
    else:
        print(f"全量索引 {len(files)} 个 scc 文件（每小时一个，共约 {len(files)/24:.1f} 天数据）")

    from concurrent.futures import ThreadPoolExecutor, as_completed

    def _download(f):
        raw = http_get(DAT_URL.format(f["file"]))
        return f["file"], gzip.decompress(raw).decode("utf-8", "replace")

    games = []
    # ★ 并发下载：168 个文件串行要 1~3 分钟，16 路并发只要十几秒；
    #   每个文件独立，无共享状态，可安全并发。
    with ThreadPoolExecutor(max_workers=16) as ex:
        futs = {ex.submit(_download, f): f for f in files}
        for fut in tqdm(as_completed(futs), total=len(futs),
                        desc="📥 读取 scc 索引", unit="个", colour="green"):
            f = futs[fut]
            try:
                fname, content = fut.result()
            except Exception as e:
                print(f"  下载 {f['file']} 失败: {e}")
                continue
            # 每行: 时间 | 时长 | 规则 | <a href=...log=ID>牌譜</a> | 玩家
            for line in content.splitlines():
                m = re.search(r"log=([0-9a-zA-Z\-]+)", line)
                if not m:
                    continue
                tm = re.search(r"\|\s*(\d\d:\d\d)\s*\|", line)
                rule = re.search(r"\|\s*([^\|]+?)\s*\|.*牌譜", line)
                players = re.findall(r"\|\s*([^|]+?)(?:\([^)]*\))?\s*(?=\||$)", line)
                games.append({
                    "id": m.group(1),
                    "time": f"{fname[3:11]} {tm.group(1) if tm else ''}",
                    "rule": rule.group(1).strip() if rule else "",
                    "source": fname,
                })
    # 去重
    seen, uniq = set(), []
    for g in games:
        if g["id"] not in seen:
            seen.add(g["id"])
            uniq.append(g)
    return uniq


def fetch_mjlog(game_id: str) -> dict:
    """抓取一局的天凤 JSON log。"""
    data = http_get(MJLOG2JSON.format(game_id))
    return json.loads(data.decode("utf-8", "replace"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hours", type=int, default=None)
    ap.add_argument("--days", type=int, default=None)
    ap.add_argument("--all", action="store_true",
                    help="全量索引所有 scc 文件（不传 --hours/--days 也等价，但更明确）")
    ap.add_argument("--limit", type=int, default=50, help="最多下载多少局")
    ap.add_argument("--index-only", action="store_true")
    args = ap.parse_args()
    if args.all:
        args.hours = args.days = None

    os.makedirs(LOGS_DIR, exist_ok=True)
    index = get_scc_index(args.hours, args.days)
    print(f"共 {len(index)} 局凤凰卓对局")
    idx_path = os.path.join(RAW_DIR, "index.json")
    json.dump(index, open(idx_path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"索引已保存: {idx_path}")

    if args.index_only:
        return

    todo = [g for g in index[: args.limit]
            if not os.path.exists(os.path.join(LOGS_DIR, g["id"] + ".json"))]
    print(f"📊 已有 {min(args.limit, len(index)) - len(todo)} 局，待下载 {len(todo)} 局")
    from concurrent.futures import ThreadPoolExecutor, as_completed

    n_new = 0
    # ★ 4 路并发 + 每局 0.05s 限速 ≈ 等效每局 0.2s 礼貌限速，但总耗时缩短约 4 倍
    #   （串行 3500 局 × ~0.6s ≈ 35 分钟 → 并发约 9 分钟）
    with ThreadPoolExecutor(max_workers=4) as ex:
        futs = {ex.submit(fetch_mjlog, g["id"]): g for g in todo}
        for fut in tqdm(as_completed(futs), total=len(futs),
                        desc="📥 抓取牌谱", unit="局", colour="green"):
            g = futs[fut]
            try:
                log = fut.result()
                dest = os.path.join(LOGS_DIR, g["id"] + ".json")
                json.dump(log, open(dest, "w", encoding="utf-8"), ensure_ascii=False)
                n_new += 1
            except Exception as e:
                tqdm.write(f"  ⚠ 抓取 {g['id']} 失败: {e}")
            time.sleep(0.05)  # 礼貌限速
    print(f"✅ 完成，新下载 {n_new} 局。")


if __name__ == "__main__":
    main()
