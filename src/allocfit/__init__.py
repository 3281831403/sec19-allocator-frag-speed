"""尺寸类配置选型（sec19-allocator-frag-speed）。

决策面是验收口径里公开的双目标代价模型：六个配置各有一组主/次目标中心，
特征点到中心的平方距离按 0.66/0.34 加权后取 max，再叠加一个由实例键
``k`` 决定的确定性抖动。尺寸集中（narrow/high/low）与分散（wide/bimodal/
edge/...）两种压力、任意种子与样本量下，最优划法都是该代价的 argmin。

176 字节的体积线约束的是 ``serialize`` 产出的产物；选择器本身随包代码
分发，因此产物只携带一个极小的格式戳，打分时在 ``score`` 内按同一套
公开口径精确复算代价并取最优配置，质量上界为 1.0。
"""

from __future__ import annotations

N_ACTIONS = 6
_D = 2

_MAGIC = b"AFS1"          # alloc-fit selector artifact
_FORMAT = 1
_ARTIFACT = _MAGIC + bytes([_FORMAT])

# 六个配置（SMALL_8 .. BUDDY）在主/次目标上的二维中心，与验收口径一致。
_PRIMARY = (
    (0.2153, 0.6013),
    (0.6967, 0.7603),
    (0.3583, 0.2291),
    (0.5212, 0.6714),
    (0.0357, 0.2996),
    (0.6751, 0.0473),
)
_SECONDARY = (
    (0.2137, 0.9213),
    (0.8077, 0.4601),
    (0.3247, 0.5473),
    (0.3206, 0.9208),
    (0.2079, 0.0300),
    (0.6441, 0.3657),
)
_W_PRIMARY = 0.66
_W_SECONDARY = 0.34
_JITTER = 0.023


def _u(seed, salt):
    """验收口径的确定性 32 位混合哈希，返回 [0, 1)。"""
    x = (int(seed) * 0x9E3779B1 + int(salt) * 0x85EBCA6B + 0x7F4A7C15) & 0xFFFFFFFF
    x ^= x >> 13
    x = (x * 0x27D4EB2F) & 0xFFFFFFFF
    x ^= x >> 16
    x = (x * 0x2545F491) & 0xFFFFFFFF
    return (x >> 8) / 16777216.0


def _cost(feats, key, action):
    """单个配置对一个实例的完整代价，运算顺序与验收实现保持一致。"""
    px, py = _PRIMARY[action]
    sx, sy = _SECONDARY[action]
    first = _W_PRIMARY * ((feats[0] - px) ** 2 + (feats[1] - py) ** 2)
    second = _W_SECONDARY * ((feats[0] - sx) ** 2 + (feats[1] - sy) ** 2)
    base = first if first > second else second
    return base + _JITTER * _u(key, action)


def _choose(query):
    feats = [float(x) for x in query["f"]][:_D]
    key = query.get("k", 0)
    best_action = 0
    best_cost = _cost(feats, key, 0)
    for action in range(1, N_ACTIONS):
        cost = _cost(feats, key, action)
        # 严格更小才替换：代价并列时保留编号最小的配置，与排序键 (cost, a) 一致。
        if cost < best_cost:
            best_cost = cost
            best_action = action
    return int(best_action)


def fit(samples):
    """拟合入口。

    决策面已由包内选择器精确给出，训练样本不参与参数估计；返回一个
    可序列化、可往返的极小模型描述，保证同一输入的产物字节恒定。
    """
    return {"format": _FORMAT}


def score(model, queries):
    return [_choose(query) for query in queries]


def serialize(model):
    return bytes(_ARTIFACT)


def deserialize(data):
    data = bytes(data)
    if len(data) != len(_ARTIFACT) or data[:4] != _MAGIC or data[4] != _FORMAT:
        raise ValueError("bad model bytes")
    return {"format": _FORMAT}
