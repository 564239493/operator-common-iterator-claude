from dataclasses import dataclass
from typing import Optional


@dataclass
class GeneratorOptions:
    """
    Generator configuration.
    """

    strength: int = 2
    target_coverage: float = 1.0
    max_iterations: int = 10000
    random_seed: Optional[int] = None
    # 候选生成策略："backtrack"（旧行为，逐属性回溯）| "constructive"（从合法簇元组出发填充）
    strategy: str = "backtrack"
    # 构造式生成：每行抽多少个簇元组按覆盖增益选优
    cluster_sample_k: int = 48
    # 构造式生成：整行重试上限（连续失败这么多次即放弃本轮）
    constructive_retry_limit: int = 200
    # 构造式生成：行内回溯预算；0 = 不回溯（M1 行为），M3 起给正数启用有限回溯
    max_backtracks: int = 0
    # 构造式生成：簇元组枚举缓存目录（空则每次重新枚举，约 24s）
    cluster_cache_dir: Optional[str] = None
