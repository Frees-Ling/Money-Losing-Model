# MahjongTraining 训练系统使用文档

本系统用于对 `mortal_582500` 麻将 AI 模型进行**继续训练 / 微调 / 强化学习**，
数据来自天凤凤凰卓高段位真实对局（牌谱）与**自对弈**，计分采用 libriichi 完整规则引擎。

---

## 1. 系统架构

```
数据层          训练层          评估层         可视化层
┌─────────┐   ┌──────────┐   ┌──────────┐   ┌────────────┐
│ 天凤牌谱 │──→│ 监督微调  │   │ 自对弈评估 │   │ 实时面板    │
│ 抓取/转换 │  │ (行为克隆) │   │ arena对比 │──→│ (rich 彩色) │
│ 样本采集  │──→│ 强化学习   │   │ 表现分    │   │ 图表报告    │
└─────────┘   │ (REINFORCE│   └──────────┘   │ (matplotlib)│
              │  +真实计分)│                  └────────────┘
              └──────────┘
```

## 2. 环境搭建

```bash
# Python 3.11（完整版 libriichi 需要）
uv venv --python 3.11 .venv
uv pip install torch==2.2.1 numpy requests matplotlib tqdm pandas rich psutil \
    --index-url https://download.pytorch.org/whl/cu121
# libriichi 已放在 libriichi/（3.11 编译完整版）
```

- 硬件：建议 NVIDIA GPU（RTX 3090 Ti 实测：训练 10.8M 参数模型 3 epoch 约 1 分钟）
- 磁盘：牌谱 ~4MB/400局，样本 ~4.5GB/100局

## 3. 数据准备

### 3.1 天凤牌谱抓取（`tools/fetch_tenhou.py`）

天凤公开的凤凰卓（高段位）对局牌谱，通过官方接口抓取：

```bash
python tools/fetch_tenhou.py --hours 12 --limit 400   # 抓最近 12 小时，最多 400 局
```

链路：`list.cgi`（对局列表）→ `scc*` 文件（每局 log id）→ `mjlog2json`（JSON 牌谱）。
已实测：12 小时约 500+ 局凤凰卓对局。

### 3.2 牌谱→样本（`tools/tenhou_convert.py` + `tools/collect.py`）

```bash
# 验证转换器能解析
python tools/tenhou_convert.py --verify
# 采集监督样本 (obs, mask, action)
python tools/collect.py --limit 100 --device cuda --out data/samples/tenhou100.npz
```

- 天凤 JSON → mjai 事件流（转换器，96% 四麻对局通过 libriichi 规则校验）
- 事件流 → 样本：用 `libriichi.mjai.Bot` 逐事件推进状态，决策点用
  `bot.state.encode_obs()` 取 (obs, mask)，天凤实际动作作为监督标签

### 3.3 自对弈数据（`train/train_rl.py`）

模型与自身/旧模型对弈（libriichi.arena 完整规则），生成轨迹 + 终局真实表现分。

## 4. 训练

### 4.1 监督微调（`train/train_supervised.py`）

```bash
python train/train_supervised.py --data data/samples/tenhou100.npz \
    --epochs 5 --device cuda --name "凤凰卓监督训练"
```

- DQN 输出 q(46)，对被选动作交叉熵，非法动作 -inf 屏蔽
- 冻结选项：`--freeze backbone`（只训 DQN）/ `--freeze dqn`（只训 Brain）
- 学习率：warmup + 线性衰减

**实测**：3 epoch / 3.3 万样本，预测凤凰卓玩家动作准确率 48% → 83%，loss 降至 0.45。

### 4.2 强化学习（`train/train_rl.py`）

```bash
python train/train_rl.py --base ../models/mortal_582500.pth \
    --games 50 --epochs 1 --device cuda
```

- 自对弈（挑战者 vs 3 冠军）→ 真实表现分 → REINFORCE 策略梯度
- 奖励 = 表现分 - 基线（真实计分环境）
- 奖励重塑（`train/reward.py`）：名次计分 + 点差敏感度

## 5. 评估（`eval/selfplay_eval.py`）

```bash
python eval/selfplay_eval.py --challenger out/mortal_sup_*.pth \
    --champion ../models/mortal_582500.pth --games 10 --device cuda
```

对比挑战者 vs 冠军的表现分。**实测**：监督微调后表现分 = 基线 2.0（牌力相当，未变弱）。

## 6. 数据标准与质量控制

### 6.1 数据来源标准
- 天凤**凤凰卓**（最高段位房间）对局牌谱，决策质量高
- 已实测：最近 7 天约 3500 局（数据源可持续抓取）

### 6.2 数据增强
- **座位视角**：每局从 4 个玩家视角各采集一次（×4 数据量）
- 每样本含：观测 + 动作掩码 + 天凤实际动作

### 6.3 质量控制（`tools/data_stats.py`）
```bash
python tools/data_stats.py --data data/samples/tenhou100.npz
```
检查：样本总量、NaN/Inf、全零观测、合法动作数、动作分布。
**实测**：3.3 万样本，0 异常，平均 9.9 个合法动作。

## 7. 可视化与报告（`viz/`）

### 7.1 训练过程实时面板（`viz/live.py`）

训练时自动显示：
- **进度条**：epoch / step / 总进度 / 剩余时间
- **指标**：loss（红）、acc（绿）、lr（蓝）——颜色区分
- **资源**：GPU 利用率/显存、CPU、内存——按占用程度变色（绿→黄→红）

### 7.2 全面图表报告（`viz/session.py` + `viz/report.py`）

每次训练**自动生成全部图表**到独立文件夹（带时间戳）：

```
out/reports/<训练名>_<时间戳>/
    ├── train_log.csv        # 全部指标（逐 step）
    ├── resource.csv         # 资源使用（GPU/CPU/内存采样）
    ├── curve_loss.png       # 损失曲线
    ├── curve_acc.png        # 准确率曲线
    ├── curve_lr.png         # 学习率曲线
    ├── resource_usage.png   # 资源使用曲线（GPU利用率/显存/CPU/内存）
    ├── action_distribution.png  # 动作分布直方图
    ├── weight_distribution.png  # 模型权重分布
    ├── layer_sizes.png      # 各层参数量
    ├── summary.md           # 汇总表格（起/止/均值/最值）
    └── full_table.md        # 明细表格
```

- 中文标签（自动检测系统字体）
- **自定义指标**：训练脚本 `metrics={"新指标": 值}` 加入，自动生成对应曲线图
- 手动生成：`python viz/report.py --train out/reports/xxx/train_log.csv --model 模型路径`

## 7. 一键运行（`main.py`）

```bash
python main.py --stage all    # 完整流程（数据→训练→评估→RL）
python main.py --stage train  # 只训练
```

## 8. 常见问题

| 问题 | 解决 |
| --- | --- |
| `import libriichi` 报 python311.dll 冲突 | 用 Python 3.11 环境（本系统 .venv 即 3.11） |
| 牌谱含三麻/异常 | 转换器自动跳过（配牌非 13 张） |
| AMP 报 half/float 不匹配 | 模型含 BN，默认 float32 训练（加 `--amp` 才启用） |
| 内存爆 | 采集器已用 numpy 紧凑存储；样本大时可 `--limit` 减少局数 |
| 中文字体乱码 | 已自动检测 SimHei/微软雅黑；可修改 `viz/report.py` 字体列表 |
