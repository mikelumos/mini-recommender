"""全项目共用的配置：改这里，流水线和测试一起跟着改。"""

from dataclasses import dataclass


@dataclass(frozen=True)
class DataConfig:
    """合成数据与划分口径。seed 固定，保证任何人跑出同一批数据。"""

    seed: int = 20261221
    n_users: int = 300
    n_items: int = 200
    n_categories: int = 8
    days: int = 14
    impressions_per_day: int = 2000
    # 时间划分（天序号从 0 起）：训练 [0,10)，验证 [10,12)，测试 [12,14)
    # 按时间切、不随机打乱——随机划分会让模型偷看未来（Day276 实测虚高）。
    train_end_day: int = 10
    val_end_day: int = 12
    # 故意注入的污染量（清洗环节要把它们清掉，数量写死方便验收）
    n_duplicate_reports: int = 900   # 重复上报：同一 event_id 出现两次
    n_bot_rows: int = 800            # 机器人流量：is_bot=1，点击率异常高
    n_dirty_rows: int = 300          # 脏数据：user/item/position 非法


DEFAULT_CONFIG = DataConfig()
