# MahjongTraining — 麻将 AI 训练系统

对 `mortal_582500`（Mortal v4）麻将 AI 的完整训练/微调/强化学习系统。
数据来自天凤凤凰卓真实牌谱 + 自对弈，计分采用 libriichi 完整规则引擎（真实麻将结算）。

## 🚀 一键训练（正式使用）

```bash
# 完整流程：更新数据 → 采集样本 → 循环训练(监督→自对弈强化) → 评估 → 自动归档
python run.py

# 自定义训练规模
python run.py --sup_epochs 10 --rl_games 200 --rl_epochs 2 --max_rounds 5

# 只更新数据 / 只训练 / 只评估
python run.py --step update
python run.py --step train
python run.py --step eval
```

**每次运行自动完成**：
1. **更新数据**：增量抓取天凤最近 7 天牌谱（跳过已有）
2. **自动采集**：新牌谱 → 训练样本（14 进程并行），未用过的数据才用
3. **循环训练**：监督学习 → 自对弈强化（探索新策略）→ 自动判断收敛
4. **自动评估**：自对弈对比 + 计分验证（真实麻将结算）
5. **自动归档**：每次更好的模型 + 完整报告 + 日志 → 独立文件夹
6. **断点续训**：中断后从 checkpoint 继续，无需重复训练

## 目录结构

```
MahjongTraining/
├── run.py                  # ★ 一键训练入口（推荐）
├── main.py                 # 分阶段入口（fetch/collect/train/eval/rl）
├── logger.py               # 详细日志系统（控制台+文件）
├── monitor.py              # 进度汇报
├── libriichi/              # 麻将规则引擎（Rust，真实计分）
├── data/
│   ├── raw/logs/           # 天凤牌谱（3909 局）
│   ├── samples/            # 训练样本 (obs, mask, action)
│   └── archive/            # 已用数据归档（自动）
├── tools/
│   ├── fetch_tenhou.py     # 牌谱抓取（增量）
│   ├── tenhou_convert.py   # 天凤→mjai 事件流转换
│   ├── collect_mp.py       # 多进程采集（14 进程，增量）
│   ├── data_stats.py       # 数据统计与质量检查
│   └── mortal_model/engine # 模型网络与引擎
├── train/
│   ├── train_loop.py       # 循环训练（监督→RL→评估→早停）
│   ├── train_supervised.py # 监督微调（实时进度+断点续训）
│   ├── train_rl.py         # 自对弈强化（探索+真实计分）
│   └── reward.py           # 得分+胡牌平衡奖励
├── eval/
│   ├── export_model.py     # 模型导出+评估报告（独立文件夹）
│   ├── research_report.py  # 研究级完整报告
│   ├── score_verify.py     # 计分真实性验证
│   └── selfplay_eval.py    # 自对弈评估
├── viz/
│   ├── live.py             # 训练实时面板（彩色进度+资源）
│   ├── report.py           # 全面图表（自动生成）
│   └── session.py          # 训练会话（独立文件夹输出）
├── docs/
│   ├── TRAINING.md         # 训练使用文档
│   ├── 技术详解.md          # 从零教学版
│   └── 得分与胡牌平衡优化设计.md  # 得分优化数学方案
└── out/                    # 产物（报告/模型/日志，正式训练自动生成）
```

## 核心特性

| 特性 | 说明 |
| --- | --- |
| **真实计分** | libriichi 完整规则引擎结算（已验证：初始 25000×4，四家和恒 100000） |
| **得分+胡牌平衡** | 奖励 = 名次×0.3 + 点差×0.7，价值函数学会每步期望得分 |
| **对弈探索** | RL 自对弈用 Boltzmann 采样（epsilon/temp），碰撞新策略 |
| **全流程可视化** | 数据统计图 + 训练实时面板（彩色）+ 全面报告图表 |
| **断点续训** | 从 checkpoint 继续，不重复训练 |
| **工作留痕** | 每次更好模型自动归档（模型+评估报告+日志） |
| **数据生命周期** | 未用数据才训练，用完自动归档 |

## 环境

- Python 3.11（`.venv`，已配置好）
- torch 2.2.1+cu121（GPU：RTX 3090 Ti）
- libriichi（完整版，含真实规则引擎）

## 文档

- [训练使用文档](docs/TRAINING.md)
- [技术详解（从零教学）](docs/技术详解.md)
- [得分与胡牌平衡优化设计](docs/得分与胡牌平衡优化设计.md)
