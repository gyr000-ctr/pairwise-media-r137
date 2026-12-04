"""glassthin 核心 API（初始未实现，仅标准库）。"""


class GlassThin:
    def __init__(self, ior, dispersion):
        """构造"""
        raise NotImplementedError

    def fresnel(self, cos_i):
        """菲涅尔"""
        raise NotImplementedError

    def trace(self, v, n, lambda_nm):
        """追踪"""
        raise NotImplementedError
