"""foginject 核心 API（初始未实现，仅标准库）。"""


class FogInject:
    def __init__(self, dims):
        """构造"""
        raise NotImplementedError

    def inject(self, p, radius, amount):
        """注入"""
        raise NotImplementedError

    def at(self, i, j, k):
        """浓度"""
        raise NotImplementedError
