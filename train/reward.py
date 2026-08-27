"""真实计分与奖励重塑。

背景:
    用户反馈原模型"只考虑和牌率、不太考虑分数"。本模块在强化学习中
    用**真实对局结果**（libriichi 完整规则结算）作为奖励来源，并做
    **奖励重塑**增强点差/名次敏感度，引导模型学会权衡攻守。

奖励设计:
    1. 名次奖励（真实麻将名次计分风格）:
       - 四麻 pts = [6, 4, 2, 0]（第1~4名），归一化到约 [-1, 1]
    2. 奖励重塑（可选）: 在名次基础上增加"点差"项，
       让"大胜/大败"比"小胜/小败"更有区分度（需真实终局点数）。

用法:
    from train.reward import rank_to_reward, reward_shape
"""


# 四麻名次得分（天凤/雀魂常用）：第1名6分 ... 第4名0分
PTS_4P = [6.0, 4.0, 2.0, 0.0]


def rank_to_reward(rank: int, n_players: int = 4, shape: str = "points") -> float:
    """把名次转成奖励。

    params:
        rank: 1 = 第1名
        shape: "points"=名次分归一化; "linear"=线性 [-1,1]
    """
    if shape == "points":
        pts = PTS_4P[:n_players]
        base = pts[rank - 1]
        # 归一化到约 [-1, 1]：减去平均分，除以最大差
        mean = sum(pts) / len(pts)
        spread = (pts[0] - pts[-1]) / 2
        return (base - mean) / spread
    else:  # linear
        return 1.0 - 2.0 * (rank - 1) / max(1, n_players - 1)


def reward_shape(points_diff: float, scale: float = 0.01) -> float:
    """奖励重塑：点差项。points_diff 是相对某基准的分数差。

    正的 points_diff（大胜）→ 额外正奖励；负（大败）→ 额外负奖励。
    scale 控制敏感度。配合 rank_to_reward 使用。
    """
    return float(points_diff) * scale


def score_balance_reward(final_scores: list, seat: int,
                         w_rank: float = 0.3, w_point: float = 0.7) -> float:
    """得分 + 胡牌平衡奖励（主推方案）。

    数学（详见 docs/得分与胡牌平衡优化设计.md）:
        最优策略 = 最大化终局得分期望效用，而非和牌率。
        奖励 = w_rank · 名次奖励 + w_point · 点差奖励

    params:
        final_scores: 四家终局分数 [S0,S1,S2,S3]（真实结算，初始 25000）
        seat: 玩家索引
        w_rank: 名次奖励权重
        w_point: 点差奖励权重（主项，强调"得分敏感"）
    """
    my = final_scores[seat]
    # 名次（第1~4）
    rank = 1 + sorted(range(len(final_scores)),
                      key=lambda i: -final_scores[i]).index(seat)
    rank_reward = (PTS_4P[rank - 1] - 3.0) / 3.0        # pts=(6,4,2,0), 平均3 → 约[-1,1]
    # 点差（归一化到约[-1,1]）
    point_reward = (my - 25000.0) / 25000.0
    return w_rank * rank_reward + w_point * point_reward
