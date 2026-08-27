"""监督微调（行为克隆）：用天凤牌谱采集的 (obs, mask, action) 样本训练模型。

目标:
    让模型模仿天凤凤凰卓高段位玩家的决策（含真实计分环境下的选择），
    从而改善"只顾和牌、不顾分数"的缺陷——因为凤凰卓玩家会权衡攻守/点差。

样本格式 (npz):
    obs (N,1012,34) float32, mask (N,46) bool, action (N,) int64

训练:
    DQN 输出 q(46)，对被选动作算交叉熵，非法动作 -inf 屏蔽。
    支持冻结策略、AMP、学习率调度。

进度汇报（monitor）:
    每 --log_every 步输出 loss / top1 准确率 / lr；每 --save_every 步保存 checkpoint。

用法:
    python train/train_supervised.py --data data/samples/set1.npz \
        --base ../models/mortal_582500.pth --epochs 5 --device cuda --out out/model
"""

import argparse
import os
import queue
import sys
import threading
import time

import numpy as np
import torch
import torch.nn.functional as F

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)


class SampleDataset:
    """流式分块数据集：大文件按顺序读块，块内洗牌，后台线程预取。

    为什么这样设计：
        1M+ 样本的 npz 总量可达 150GB。若像普通 Dataset 那样逐条随机索引，
        每次 batch 的 64 次随机 mmap 读都会打页缓存、狂读磁盘，
        GPU 算完一个 batch(38ms) 就空等数据几百毫秒 → GPU 利用率 2%。
        本类按 5000 样本/块顺序读入内存(约685MB)，块内随机洗牌，
        再用后台线程预取下一块，让磁盘 I/O 与 GPU 计算重叠。

    支持:
        - 单 npz: "data/samples/tenhou100.npz"
        - 多 npz: "a.npz,b.npz"
        - 多文件列表: "@file.txt"（每行一个 npz，大数据集用）
    """

    CHUNK = 5000   # 每块样本数（5000×1012×34×4B ≈ 685MB，顺序读入内存）

    def __init__(self, npz_paths, batch_size=64, shuffle=True):
        if isinstance(npz_paths, str):
            if npz_paths.startswith("@"):
                with open(npz_paths[1:], encoding="utf-8") as f:
                    npz_paths = [l.strip() for l in f if l.strip()]
            else:
                npz_paths = npz_paths.split(",")
        self.paths = [p.strip() for p in npz_paths if p.strip()]
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.n = self._count()

    def _count(self):
        total = 0
        for p in self.paths:
            with np.load(p, mmap_mode="r") as d:
                total += int(len(d["action"]))
        return total

    def __len__(self):
        return self.n

    def n_batches(self):
        """每 epoch 实际 batch 数（按块内切片精确统计，用于进度条/剩余时间）。"""
        total = 0
        B = self.batch_size
        for p in self.paths:
            with np.load(p, mmap_mode="r") as d:
                n = int(len(d["action"]))
            for cstart in range(0, n, self.CHUNK):
                csize = min(self.CHUNK, n - cstart)
                total += -(-csize // B)
        return total

    def __iter__(self):
        """逐块顺序加载 → 块内洗牌 → 切 batch。后台线程预取，块之间零等待。"""
        _END = object()        # 结束哨兵
        _ERR_MARK = object()   # 错误哨兵
        q = queue.Queue(maxsize=2)   # 预取 1 块 + 缓冲 1 块

        def _loader():
            rng = np.random.default_rng()
            try:
                for p in self.paths:
                    with np.load(p, mmap_mode="r") as d:
                        n = int(len(d["action"]))
                        for cstart in range(0, n, self.CHUNK):
                            cend = min(n, cstart + self.CHUNK)
                            # np.array(copy=True) 把顺序切片真正拷进 RAM（否则仍是惰性 mmap）
                            obs = np.array(d["obs"][cstart:cend], dtype=np.float32)
                            mask = np.array(d["mask"][cstart:cend], dtype=bool)
                            act = np.array(d["action"][cstart:cend], dtype=np.int64)
                            order = (rng.permutation(len(act)) if self.shuffle
                                     else np.arange(len(act)))
                            q.put((obs, mask, act, order))
                q.put(_END)
            except BaseException as e:
                q.put((_ERR_MARK, e))

        threading.Thread(target=_loader, daemon=True).start()
        while True:
            item = q.get()
            if item is _END:
                break
            if isinstance(item, tuple) and item[0] is _ERR_MARK:
                raise item[1]
            obs, mask, act, order = item
            B = self.batch_size
            for start in range(0, len(order), B):
                idx = order[start:start + B]
                yield (torch.from_numpy(obs[idx]),
                       torch.from_numpy(mask[idx]),
                       torch.from_numpy(act[idx]))


def load_model(model_file, device):
    from tools.mortal_model import Brain, DQN

    st = torch.load(model_file, map_location="cpu")
    cfg = st["config"]
    brain = Brain(version=cfg["control"]["version"],
                  conv_channels=cfg["resnet"]["conv_channels"],
                  num_blocks=cfg["resnet"]["num_blocks"]).to(device)
    dqn = DQN(version=cfg["control"]["version"]).to(device)
    brain.load_state_dict(st["mortal"])
    dqn.load_state_dict(st["current_dqn"])
    return brain, dqn, st, cfg


def train(args):
    from viz.session import TrainingSession
    from logger import get_logger, log_phase, log_metric

    log = get_logger("train_supervised", os.path.join(BASE, "out", "logs"))
    log_phase(log, "监督训练", f"加载基础模型 {args.base}")

    device = torch.device(args.device)
    brain, dqn, st, cfg = load_model(args.base, device)
    # 🛡 base 模型健康验证（防污染传播）
    from train.safety import check_state_health, is_loss_healthy
    _ok_b, _msg_b = check_state_health(st["mortal"], "mortal")
    _ok_d, _msg_d = check_state_health(st["current_dqn"], "current_dqn")
    if not (_ok_b and _ok_d):
        print(f"❌ base 模型不健康: {_msg_b if not _ok_b else _msg_d}，停止训练（防止污染）")
        sys.exit(1)
    log.info(f"模型加载完成: version={cfg['control']['version']}, "
             f"conv={cfg['resnet']['conv_channels']}, blocks={cfg['resnet']['num_blocks']}")
    if device.type == "cuda":
        print(f"⚡ 训练设备: {torch.cuda.get_device_name(0)}  "
              f"显存 {torch.cuda.get_device_properties(0).total_memory/1024/1024:.0f}MB", flush=True)

    # 冻结策略
    if args.freeze == "backbone":
        for p in brain.parameters():
            p.requires_grad_(False)
        brain.eval()
        trainable = [p for p in dqn.parameters() if p.requires_grad]
        print("冻结 Brain，仅训练 DQN")
    elif args.freeze == "dqn":
        for p in dqn.parameters():
            p.requires_grad_(False)
        trainable = [p for p in brain.parameters() if p.requires_grad]
        print("冻结 DQN，仅训练 Brain")
    else:
        brain.train()
        trainable = [p for p in list(brain.parameters()) + list(dqn.parameters())
                     if p.requires_grad]
        print("全量训练")

    dataset = SampleDataset(args.data, batch_size=args.batch_size)
    n_batches = dataset.n_batches()
    init_checked = False   # 初始 loss 异常检测标志
    print(f"样本数: {len(dataset)}, batches/epoch: {n_batches}, "
          f"流式加载: 顺序读块({SampleDataset.CHUNK}样本/块)+块内洗牌+后台预取")

    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.01)
    scaler = torch.cuda.amp.GradScaler() if device.type == "cuda" else None
    warmup = min(100, n_batches)
    total_steps = n_batches * args.epochs

    def lr_at(rel_step):
        """相对本训练会话的步数（0 起），保证每轮有完整 warmup + 衰减。

        不能用全局步数（global_step 含 base 模型已训练步数）：
        base 已训练 58 万步 ≫ 本轮 total_steps，衰减公式会把 lr 压到
        最小 0.1 倍且永不 warmup——学习率曲线完全失效（曾导致 lr 恒为
        args.lr×0.1）。改用相对步数后每轮都从 warmup 正常调度。"""
        if rel_step < warmup:
            return (rel_step + 1) / warmup
        return max(0.1, 1.0 - (rel_step - warmup) / max(1, total_steps - warmup))

    # 断点续训：从基础模型已训练步数继续（无需重复训练）
    init_step = int(st.get("steps", 0))
    if init_step > 0:
        print(f"↻ 断点续训: 基础模型已训练 {init_step} 步，从该步继续")

    # 训练会话（实时面板 + CSV + 单独报告文件夹；offset=初始步数，进度条从 0 开始）
    sess = TrainingSession(args.name, total_steps, metrics_keys=["loss", "acc", "lr"],
                           offset=init_step)
    global_step = init_step
    t0 = time.time()
    for epoch in range(args.epochs):
        for bi, (obs, mask, action) in enumerate(dataset):
            _td0 = time.time()
            obs = obs.to(device, non_blocking=True)
            mask = mask.to(device, non_blocking=True)
            action = action.to(device, non_blocking=True)
            t_data = time.time() - _td0          # 数据搬运到 GPU 耗时
            for g in optimizer.param_groups:
                # 相对步数 = global_step - init_step（本轮从 0 开始调度）
                g["lr"] = args.lr * lr_at(global_step - init_step)

            _tc0 = time.time()
            optimizer.zero_grad()
            try:
                with torch.autocast("cuda", enabled=args.amp and device.type == "cuda"):
                    q = dqn(brain(obs), mask)          # (B, 46)
                    logits = q.masked_fill(~mask, -1e9)
                    loss = F.cross_entropy(logits, action)
                    acc = (logits.argmax(dim=1) == action).float().mean()
                if scaler and args.amp:
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()
            except torch.cuda.OutOfMemoryError:
                # 硬件问题：显存不足，清缓存跳过该 batch 自动恢复
                torch.cuda.empty_cache()
                print(f"⚠ GPU 显存不足(OOM) batch {bi}，已清缓存跳过，自动继续", flush=True)
                continue
            except RuntimeError as e:
                # 硬件问题：CUDA 错误/掉线，自动恢复
                if device.type == "cuda" and ("out of memory" in str(e).lower()
                                              or "cuda" in str(e).lower()):
                    torch.cuda.empty_cache()
                    print(f"⚠ CUDA 错误(batch {bi}): {str(e)[:60]}，自动跳过恢复", flush=True)
                    continue
                raise
            t_comp = time.time() - _tc0          # 前向+反向+更新耗时（GPU 忙的时间）
            global_step += 1

            # 🛡 初始 loss 异常检测（防污染链传播：正常 ~0.5-2，污染 1e4+）
            if not init_checked:
                init_checked = True
                _ok_l, _loss_v = is_loss_healthy(loss.item())
                if not _ok_l:
                    print(f"❌ 初始 loss 异常（{_loss_v:.1f}），base 模型可能已污染，停止训练")
                    sys.exit(2)

            # ★ 实时进度 + 指标记录（面板/CSV/日志）
            _tl0 = time.time()
            try:
                sess.log(step=global_step, epoch=epoch,
                         metrics={"loss": loss.item(), "acc": acc.item(),
                                  "lr": optimizer.param_groups[0]["lr"]})
            except Exception as _e:
                # 可视化/记录异常绝不拖垮训练
                print(f"⚠ 可视化记录异常(不影响训练): {str(_e)[:80]}", flush=True)
            t_log = time.time() - _tl0           # 记录/面板耗时

            # ★ 稳定文本进度（每 10 步，含计时+剩余时间+GPU占用诊断；用相对步数）
            if global_step % 10 == 0:
                _rel = max(1, global_step - init_step)   # 相对本训练的步数
                _el = time.time() - t0
                _remain = _el / _rel * max(0, total_steps - _rel)
                # GPU 计算占比 = 计算耗时 / 总耗时（>90% 说明 GPU 满载；偏低说明数据/记录拖后腿）
                _busy = t_comp / max(1e-9, t_data + t_comp + t_log) * 100
                print(f"[{_el:6.0f}s | 剩余{_remain:5.0f}s] epoch {epoch+1}/{args.epochs} "
                      f"step {global_step}/{init_step+total_steps} "
                      f"({_rel*100//total_steps}%) "
                      f"loss {loss.item():.4f} acc {acc.item()*100:.1f}% "
                      f"lr {optimizer.param_groups[0]['lr']:.1e} | "
                      f"GPU计算占比 {_busy:>3.0f}% "
                      f"[数据{t_data*1000:4.0f}ms 计算{t_comp*1000:4.0f}ms 记录{t_log*1000:4.0f}ms]", flush=True)
            if global_step % 50 == 0:
                log_metric(log, global_step, {"loss": loss.item(), "acc": acc.item(),
                                              "lr": optimizer.param_groups[0]["lr"]},
                           phase="训练")

            # ★ 定期保存（迭代保存工作留痕，中断不丢失）
            if global_step % args.save_every == 0:
                save_checkpoint(brain, dqn, cfg, st, global_step, args.out,
                                keep=args.keep_checkpoints)
                log.info(f"已保存 checkpoint step={global_step}")

        log.info(f"epoch {epoch+1}/{args.epochs} 完成")
        sess.line(f"epoch {epoch+1}/{args.epochs} 完成")

    save_checkpoint(brain, dqn, cfg, st, global_step, args.out,
                    keep=args.keep_checkpoints)
    sess.finish(title=f"{args.name} 训练分析",
                model_path=f"{args.out}_{global_step}.pth",
                actions_npz=args.data)
    print(f"训练完成，模型已保存到 {args.out}*")


def save_checkpoint(brain, dqn, cfg, st, steps, out, keep=5):
    os.makedirs(os.path.dirname(out), exist_ok=True)
    path = f"{out}_{steps}.pth"
    state = {
        "mortal": {k: v.detach().cpu() for k, v in brain.state_dict().items()},
        "current_dqn": {k: v.detach().cpu() for k, v in dqn.state_dict().items()},
        "config": cfg,
        "steps": steps,
        "trained_by": "train_supervised",
    }
    torch.save(state, path)
    print(f"  💾 已保存 checkpoint: {path} ({os.path.getsize(path)/1e6:.1f}MB)")
    # 迭代保存工作留痕：清理旧 checkpoint，只留最新 keep 个（防止磁盘无限膨胀）
    import glob
    old = sorted(glob.glob(f"{out}_*.pth"), key=os.path.getmtime)
    for f in old[:-keep] if keep > 0 else []:
        try:
            os.remove(f)
            print(f"  🧹 已清理旧 checkpoint: {os.path.basename(f)} (只留最新 {keep} 个)")
        except OSError:
            pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--base", default=os.path.join(os.path.dirname(BASE),
                                                   "MahjongCopilot", "models", "mortal_582500.pth"))
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--freeze", choices=["none", "backbone", "dqn"], default="none")
    ap.add_argument("--amp", action="store_true", help="启用 AMP 混合精度（默认关闭，模型含 BN 兼容问题）")
    ap.add_argument("--log_every", type=int, default=50)
    ap.add_argument("--save_every", type=int, default=500)
    ap.add_argument("--keep_checkpoints", type=int, default=5,
                    help="迭代保存时最多保留的 checkpoint 数（旧的自动清理，防磁盘膨胀）")
    ap.add_argument("--out", default=os.path.join(BASE, "out", "mortal_finetuned"))
    ap.add_argument("--name", default="监督训练", help="训练会话名（用于报告文件夹）")
    args = ap.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        args.device = "cpu"
    train(args)


if __name__ == "__main__":
    main()
