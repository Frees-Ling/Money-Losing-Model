"""训练完成监视器 + 全套测试。

等待 autopilot 进程自然结束后自动执行:
    1. 定位最新 release 模型（autopilot 末尾会跑 export_model；缺失则兜底）
    2. 研究级报告（research_report）
    3. 计分验证（score_verify）
    4. 输出完成摘要

用法:
    python tools/finalize_on_done.py          # 后台运行，等训练完成后自动收尾
"""

import glob
import os
import subprocess
import sys
import time

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
    sys.stderr.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
except Exception:
    pass

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(BASE)
PY = sys.executable
RELEASE_DIR = os.path.join(BASE, "out", "model_release")
CHAMPION = os.path.join(os.path.dirname(BASE), "MahjongCopilot",
                        "models", "mortal_582500.pth")


def autopilot_running():
    import psutil
    for p in psutil.process_iter(["pid", "cmdline"]):
        try:
            cl = " ".join(p.info["cmdline"] or [])
            if "autopilot" in cl and "psutil" not in cl:
                return True
        except Exception:
            pass
    return False


def run(cmd, tag):
    print(f"\n{'='*60}\n[{tag}] $ {' '.join(cmd)}\n{'='*60}", flush=True)
    r = subprocess.run(cmd)
    print(f"[{tag}] 退出码 {r.returncode}", flush=True)
    return r.returncode == 0


def latest_release_model():
    releases = sorted(glob.glob(os.path.join(RELEASE_DIR, "*")),
                      key=os.path.getmtime)
    if not releases:
        return None, None
    models = sorted(glob.glob(os.path.join(releases[-1], "*.pth")))
    if not models:
        return None, None
    return releases[-1], models[-1]


def main():
    print(f"[monitor] 等待 autopilot 训练完成…（每 60s 检查）", flush=True)
    while autopilot_running():
        time.sleep(60)
    print(f"[monitor] autopilot 已结束", flush=True)

    # 稍等 release 落盘
    for _ in range(10):
        rel, model = latest_release_model()
        if model:
            break
        time.sleep(5)
    if not model:
        print("⚠ 未发现 release 导出，用最新模型兜底导出", flush=True)
        import train.train_loop  # noqa
        best = None
        from train.train_loop import latest_pth
        best = latest_pth("")
        if not best:
            print("❌ 连训练模型都没有，无法收尾")
            return
        run([PY, "eval/export_model.py", "--model", best,
             "--champion", CHAMPION, "--eval_games", "10", "--device", "cuda"],
            "兜底导出")
        rel, model = latest_release_model()
    if not model:
        print("❌ 导出仍失败，停止")
        return
    print(f"\n🎯 release 模型: {model}", flush=True)

    print(f"\n{'#'*60}\n# 全套测试\n{'#'*60}", flush=True)
    # ① 研究级报告（曲线/分布/层结构）
    run([PY, "eval/research_report.py", "--model", model,
         "--champion", CHAMPION, "--eval_games", "10", "--device", "cuda"],
        "研究级报告")
    # ② 计分验证（真实计分正确性）
    run([PY, "eval/score_verify.py", "--limit", "500"], "计分验证")

    print(f"\n✅ 全部收尾完成！release: {rel}", flush=True)
    print(f"  模型: {model}", flush=True)


if __name__ == "__main__":
    main()
