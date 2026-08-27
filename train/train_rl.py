"""自对弈强化学习（REINFORCE + 真实计分奖励重塑）。

原理:
    1. 用 libriichi.arena.OneVsThree 让"挑战者"(1) vs "冠军"(3) 对弈
    2. 引擎 hook 记录挑战者每步 (obs, mask, 被选 action)
    3. 每场结束，libriichi 按真实规则结算 → 挑战者名次
    4. 奖励 = rank_to_reward(名次)（真实名次计分）+ reward_shape(点差)
    5. REINFORCE: 对每步按回报加权更新策略（log_prob × advantage）

这正是"自对弈学习模式 + 真实场景计分"：模型通过与自己/旧模型对弈，
学习在真实计分环境下权衡和牌与点差/名次。

用法:
    python train/train_rl.py --base ../models/mortal_582500.pth \
        --opponent ../models/mortal_582500.pth --games 50 --epochs 1 \
        --device cuda --out out/mortal_rl
"""

import argparse
import os
import sys
import time

import torch
import torch.nn.functional as F

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)

from train.reward import score_balance_reward  # noqa: E402


def parse_final_scores(log_dir):
    """从 arena 对局日志解析四家终局分数（最后 start_kyoku scores 近似）。
    每局 start_kyoku 记录该局开始时的四家分数，最后一局即接近终局。"""
    import gzip
    import glob
    import json
    files = glob.glob(os.path.join(str(log_dir), "*.json.gz"))
    if not files:
        return None
    last_scores = None
    try:
        with gzip.open(files[0], "rt", encoding="utf-8", errors="replace") as fh:
            for ln in fh:
                ln = ln.strip()
                if not ln:
                    continue
                try:
                    e = json.loads(ln)
                except Exception:
                    continue
                if e.get("type") == "start_kyoku":
                    sc = e.get("scores")
                    if sc:
                        last_scores = sc
    except Exception:
        return None
    return last_scores


class RLRecorder:
    """包装引擎：记录 (obs, mask, action)，供 REINFORCE 用。"""

    def __init__(self, engine, record, player_id):
        self._e = engine
        self._record = record
        self._player = player_id
        self.name = engine.name

    def __getattr__(self, name):
        return getattr(self._e, name)

    def react_batch(self, obs, masks, invisible_obs):
        actions, q_out, masks_out, is_greedy = self._e.react_batch(obs, masks, invisible_obs)
        for i, a in enumerate(actions):
            self._record.append({
                "obs": obs[i], "mask": masks[i].astype(bool), "action": int(a),
                "player": self._player,
            })
        return actions, q_out, masks_out, is_greedy


def load_engine(model_file, device, boltzmann_epsilon=0.0, boltzmann_temp=1.0, top_p=1.0):
    """加载引擎。boltzmann_epsilon>0 时启用探索采样（对弈碰撞新思维）。
    数学: 以概率 epsilon 按 softmax(q/temp) 采样，否则贪心；
          top_p 截断采样进一步控制多样性。
    """
    from tools.mortal_model import Brain, DQN
    from tools.mortal_engine import MortalEngine

    st = torch.load(model_file, map_location="cpu")
    cfg = st["config"]
    brain = Brain(version=cfg["control"]["version"],
                  conv_channels=cfg["resnet"]["conv_channels"],
                  num_blocks=cfg["resnet"]["num_blocks"]).to(device).eval()
    dqn = DQN(version=cfg["control"]["version"]).to(device).eval()
    brain.load_state_dict(st["mortal"])
    dqn.load_state_dict(st["current_dqn"])
    eng = MortalEngine(brain, dqn, is_oracle=False, device=torch.device(device),
                       enable_amp=False, enable_quick_eval=False,
                       version=cfg["control"]["version"], name="mortal",
                       boltzmann_epsilon=boltzmann_epsilon,
                       boltzmann_temp=boltzmann_temp, top_p=top_p)
    return eng, brain, dqn, cfg, st


def train(args):
    import numpy as np
    import libriichi
    from viz.live import LiveMonitor

    device = torch.device(args.device)
    # 探索参数：对弈时以 epsilon 概率按 softmax(q/temp) 采样，
    # 让模型在自对弈中碰撞新策略（创新力），而非只贪心/只模仿。
    base_eng, brain, dqn, cfg, st = load_engine(
        args.base, device,
        boltzmann_epsilon=args.explore, boltzmann_temp=args.temp, top_p=args.top_p)
    # 🛡 base 模型健康验证（防污染传播）
    from train.safety import check_state_health
    _ok_b, _msg_b = check_state_health(st["mortal"], "mortal")
    _ok_d, _msg_d = check_state_health(st["current_dqn"], "current_dqn")
    if not (_ok_b and _ok_d):
        print(f"❌ base 模型不健康: {_msg_b if not _ok_b else _msg_d}，停止（防止污染）")
        sys.exit(1)
    # 对手池：默认单对手；--opponents 时每局轮流（自对弈=与最近版本模型对弈）
    opp_files = ([f.strip() for f in args.opponents.split(",") if f.strip()]
                 if args.opponents else [args.opponent])
    opp_engs = [load_engine(f, device,
                            boltzmann_epsilon=max(0, args.explore - 0.1),
                            boltzmann_temp=args.temp, top_p=args.top_p)[0]
                for f in opp_files]
    if len(opp_engs) > 1:
        print(f"🎯 自对弈对手池: {len(opp_engs)} 个模型（每局轮流）")
        for f in opp_files:
            print(f"    - {os.path.basename(f)}")
    if args.explore > 0:
        print(f"🔀 探索模式: epsilon={args.explore}, temp={args.temp}, top_p={args.top_p} "
              f"（自对弈碰撞新策略）")
    print("ℹ libriichi 牌局模拟在 CPU 上跑：自对弈时 GPU 只在模型每次决策推理时"
          "短暂工作，利用率低/波动是正常的；REINFORCE 策略更新阶段才真正吃满 GPU", flush=True)

    brain.train()
    optimizer = torch.optim.AdamW(
        [p for p in list(brain.parameters()) + list(dqn.parameters()) if p.requires_grad],
        lr=args.lr, weight_decay=0.01)
    import tempfile
    log_root = tempfile.mkdtemp(prefix="arena_log_")
    arena = libriichi.arena.OneVsThree(disable_progress_bar=True, log_dir=log_root)

    all_samples = []
    all_rewards = []
    last_loss = 0.0            # 最近一次 REINFORCE loss（实时面板显示）
    t0 = time.time()
    # 实时可视化面板：对弈进度条 + loss/reward 指标 + GPU/CPU 资源
    live = LiveMonitor(total_steps=args.games * args.epochs, title="自对弈强化")
    live.start()
    global_gi = 0
    for epoch in range(args.epochs):
        for gi in range(args.games):
            samples = []
            ch_rec = RLRecorder(base_eng, samples, 0)
            ch_rec.name = "CHALLENGER"   # 标记挑战者：用于从日志解析每半庄实际座位
            game_dir = os.path.join(log_root, f"g{gi}")
            try:
                arena = libriichi.arena.OneVsThree(disable_progress_bar=True, log_dir=game_dir)
                opp_eng = opp_engs[gi % len(opp_engs)]   # 每局轮流换对手（自对弈）
                ranks = arena.py_vs_py(ch_rec, opp_eng, (gi, 0), 1)
            except BaseException as e:
                print(f"  对弈 {gi} 失败: {e}")
                continue
            # ★ 得分 + 胡牌平衡奖励 ★ 修复版：py_vs_py 一场固定 4 半庄、挑战者座位轮换
            # [0,1,2,3]。原代码只用第一个半庄日志 + 固定 seat=0 算一个奖励、4 个半庄
            # 所有样本共用 —— 3/4 样本奖励错位（用"别的玩家"的分数），RL 学到错误信号。
            # 修复：解析每个半庄的实际座位 → 各自算 reward → 样本按挑战者决策数比例归属。
            import gzip as _gzip
            import glob as _glob
            _halfs = []
            for _f in sorted(_glob.glob(os.path.join(str(game_dir), "*.json.gz"))):
                _names = None
                try:
                    with _gzip.open(_f, "rt", encoding="utf-8", errors="replace") as fh:
                        for ln in fh:
                            ln = ln.strip()
                            if not ln:
                                continue
                            try:
                                _e = json.loads(ln)
                            except Exception:
                                continue
                            if _e.get("type") == "start_game":
                                _names = _e.get("names")
                                break
                except Exception:
                    continue
                _seat = _names.index("CHALLENGER") if _names and "CHALLENGER" in _names else 0
                _last_start = None
                _dec = 0
                try:
                    with _gzip.open(_f, "rt", encoding="utf-8", errors="replace") as fh:
                        for ln in fh:
                            ln = ln.strip()
                            if not ln:
                                continue
                            try:
                                _e = json.loads(ln)
                            except Exception:
                                continue
                            _t = _e.get("type")
                            if _t == "start_kyoku":
                                _last_start = _e
                            elif _t in ("dahai", "pon", "chi", "kakan", "ankan",
                                        "reach", "hora", "ryukyoku") and _e.get("actor") == _seat:
                                _dec += 1
                except Exception:
                    continue
                _halfs.append({"seat": _seat,
                               "scores": _last_start.get("scores") if _last_start else None,
                               "decisions": _dec})
            _total_dec = sum(h["decisions"] for h in _halfs) if _halfs else 0
            if _total_dec > 0 and samples:
                _split = [max(1, int(len(samples) * h["decisions"] / _total_dec))
                          for h in _halfs]
                _split[-1] += len(samples) - sum(_split)
            elif _halfs:
                _n = len(_halfs)
                _split = [len(samples) // _n] * _n
                _split[-1] += len(samples) - sum(_split)
            else:
                _split = [len(samples)]
            _start = 0
            for _i, _h in enumerate(_halfs):
                _seg = samples[_start:_start + _split[_i]]
                _start += _split[_i]
                if _h["scores"] and len(_h["scores"]) == 4:
                    _reward = score_balance_reward(_h["scores"], _h["seat"])
                else:
                    _reward = 0.0
                all_samples.extend(_seg)
                all_rewards.extend([_reward] * len(_seg))
            # 供进度打印：第一个半庄分数 + 本次平均奖励
            final_scores = _halfs[0]["scores"] if _halfs else None
            _this = all_rewards[-len(samples):] if samples else []
            reward = sum(_this) / max(1, len(_this))
            global_gi += 1
            # 实时面板：每局刷新进度 + 指标（reward 红/紫，loss 红）
            try:
                live.update(step=global_gi, epoch=epoch, metrics={
                    "reward": sum(all_rewards) / max(1, len(all_rewards)),
                    "loss": last_loss,
                })
            except Exception:
                pass   # 可视化异常绝不拖垮训练
            if (gi + 1) % 10 == 0:
                print(f"[{time.time()-t0:6.0f}s] epoch{epoch+1} 对弈 {gi+1}/{args.games} "
                      f"终局分数 {final_scores if final_scores else 'N/A'}, "
                      f"奖励 {reward:.3f}, 累计样本 {len(all_samples)}")

        # ---- PPO 更新（Proximal Policy Optimization + 价值网络）----
        #   AC 验证失败（名次 3.88 / 风格 61.6%）：loss_v 过大主导更新、策略无幅度限制。
        #   PPO 修复：① ratio clip 限制策略单步更新幅度；② value loss 用小权重稳定价值头；
        #   ③ 多轮内循环提高样本利用率。用户目标：最大效果（牌力增强），可接受风格小代价。
        if not all_samples:
            print("无样本，跳过更新")
            continue
        R = torch.tensor(all_rewards, device=device, dtype=torch.float32)  # (N,) 每步回报
        # 打包成张量一次性拷到 GPU，避免逐样本拷贝+forward 的巨大开销
        obs_all = torch.tensor(np.stack([s["obs"] for s in all_samples]),
                               device=device, dtype=torch.float32)
        mask_all = torch.tensor(np.stack([s["mask"] for s in all_samples]),
                                device=device, dtype=torch.bool)
        act_all = torch.tensor([s["action"] for s in all_samples], device=device)
        n = len(all_samples)
        # 采样时的旧策略 logp（更新前固定，no_grad）
        with torch.no_grad():
            _phi = brain(obs_all)
            _, _a = dqn.net(_phi).split((1, libriichi.consts.ACTION_SPACE), dim=-1)
            old_logp = F.log_softmax(_a.masked_fill(~mask_all, -1e9), dim=-1)[
                torch.arange(n, device=device), act_all].detach()
        MB = 512                       # mini-batch（显存安全）
        PPO_EPOCHS = 3                 # 内循环轮数（提高样本利用率）
        CLIP = 0.2                     # PPO ratio clip
        total_loss = 0.0
        n_valid = 0
        t_upd = time.time()
        for _k in range(PPO_EPOCHS):
            for start in range(0, n, MB):
                end = min(n, start + MB)
                try:
                    phi = brain(obs_all[start:end])
                    v, a = dqn.net(phi).split((1, libriichi.consts.ACTION_SPACE), dim=-1)
                    v = v.squeeze(-1)                                  # (B,)
                    # 价值头 loss（小权重，稳定）
                    loss_v = F.mse_loss(v, R[start:end])
                    # Advantage = R - V(s)，标准化防爆炸
                    adv = (R[start:end] - v.detach())
                    adv = (adv - adv.mean()) / (adv.std() + 1e-6)
                    # 策略 loss：PPO ratio clip 限制更新幅度
                    a_logits = a.masked_fill(~mask_all[start:end], -1e9)
                    a_logits = torch.clamp(a_logits, min=-30.0, max=30.0)
                    new_logp = F.log_softmax(a_logits, dim=-1)[
                        torch.arange(end - start, device=device), act_all[start:end]]
                    ratio = torch.exp(new_logp - old_logp[start:end])
                    surr1 = ratio * adv
                    surr2 = torch.clamp(ratio, 1 - CLIP, 1 + CLIP) * adv
                    loss_p = -torch.min(surr1, surr2).mean()
                    loss = loss_p + 0.5 * loss_v
                    optimizer.zero_grad()
                    loss.backward()
                    # ★ 梯度裁剪：限制单步更新幅度，防止权重发散
                    torch.nn.utils.clip_grad_norm_(optimizer.param_groups[0]["params"], 1.0)
                    optimizer.step()
                    total_loss += loss.item() * (end - start)
                    n_valid += end - start
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    print(f"⚠ OOM mini-batch {start}，已清缓存跳过，自动继续", flush=True)
                    continue
                except RuntimeError as e:
                    if device.type == "cuda" and ("cuda" in str(e).lower()
                                                  or "out of memory" in str(e).lower()):
                        torch.cuda.empty_cache()
                        print(f"⚠ CUDA 错误: {str(e)[:50]}，自动跳过恢复", flush=True)
                        continue
                    raise
            # 进度反馈
            el = time.time() - t_upd
            print(f"  [PPO内循环 {_k+1}/{PPO_EPOCHS} {el:5.0f}s] "
                  f"loss={total_loss/max(1,n_valid):.4f}", flush=True)
        print(f"== epoch {epoch+1} PPO 更新完成: loss={total_loss/max(1,n_valid):.4f}, "
              f"样本={n_valid}, 平均回报={sum(all_rewards)/max(1,len(all_rewards)):.3f} ==")
        last_loss = total_loss / max(1, n_valid)
        # 实时面板：REINFORCE 更新后刷新 loss/回报
        try:
            live.log_line(f"epoch {epoch+1} REINFORCE: loss={last_loss:.4f} "
                          f"样本={n_valid} 回报={sum(all_rewards)/max(1,len(all_rewards)):.3f}")
            live.update(step=global_gi, epoch=epoch,
                        metrics={"reward": sum(all_rewards) / max(1, len(all_rewards)),
                                 "loss": last_loss})
        except Exception:
            pass

        # 保存 + 训练报告（工作留痕，报告跟着模型一起走）
        out = f"{args.out}_rl_{epoch+1}.pth"
        os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
        torch.save({"mortal": {k: v.detach().cpu() for k, v in brain.state_dict().items()},
                    "current_dqn": {k: v.detach().cpu() for k, v in dqn.state_dict().items()},
                    "config": cfg, "steps": (epoch + 1) * args.games,
                    "trained_by": "train_rl"}, out)
        print(f"  💾 已保存: {out} ({os.path.getsize(out)/1e6:.1f}MB)")
        # 每 epoch 训练报告（跟随模型文件保存）
        try:
            rep = os.path.join(os.path.dirname(out),
                               f"rl_report_epoch{epoch+1}.md")
            with open(rep, "w", encoding="utf-8") as f:
                f.write(f"# 自对弈强化训练报告 (epoch {epoch+1})\n\n")
                f.write(f"- 训练时间: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
                f.write(f"- 对弈场数: {args.games}\n")
                f.write(f"- REINFORCE 样本数: {n_valid}\n")
                f.write(f"- 训练 loss: {total_loss/max(1,n_valid):.4f}\n")
                f.write(f"- 平均回报(名次/点差奖励): "
                        f"{sum(all_rewards)/max(1,len(all_rewards)):.3f}\n")
                f.write(f"- 探索参数: epsilon={args.explore}, temp={args.temp}, "
                        f"top_p={args.top_p}\n")
                f.write(f"- 基础模型: {args.base}\n")
                f.write(f"- 对手模型: {args.opponent}\n\n")
                f.write("> 自对弈由 libriichi 完整规则引擎真实结算；"
                        "奖励 = 名次 × 0.3 + 终局点差 × 0.7（攻守权衡）。\n")
            print(f"  📄 训练报告: {rep}")
        except Exception:
            pass
        all_samples, all_rewards = [], []
    live.stop()   # 停止实时面板
    print("✅ 自对弈强化训练完成")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--opponent", default=None)
    ap.add_argument("--opponents", default=None,
                    help="对手池（逗号分隔多个模型文件），每局轮流自对弈；默认单对手")
    ap.add_argument("--games", type=int, default=50)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=os.path.join(BASE, "out", "mortal_rl"))
    ap.add_argument("--explore", type=float, default=0.05,
                    help="探索率 epsilon（自对弈采样概率，0=纯贪心）")
    ap.add_argument("--temp", type=float, default=0.5, help="Boltzmann 温度（探索多样性）")
    ap.add_argument("--top_p", type=float, default=0.9, help="top-p 截断采样")
    args = ap.parse_args()
    args.opponent = args.opponent or args.base
    if args.device == "cuda" and not torch.cuda.is_available():
        args.device = "cpu"
    train(args)


if __name__ == "__main__":
    main()
