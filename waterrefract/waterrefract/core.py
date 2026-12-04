"""waterrefract 核心 API（初始未实现，仅标准库）。"""


class WaterRefract:
    def __init__(self, ior, depth_scale):
        """构造"""
        raise NotImplementedError

    def refract(self, v, n):
        """折射方向"""
        raise NotImplementedError

    def offset(self, v, n, depth):
        """屏幕偏移"""
        raise NotImplementedError
