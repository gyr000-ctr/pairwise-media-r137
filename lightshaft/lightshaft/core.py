"""lightshaft 核心 API（初始未实现，仅标准库）。"""


class LightShaft:
    def __init__(self, samples):
        """构造"""
        raise NotImplementedError

    def weights(self):
        """采样权重"""
        raise NotImplementedError

    def intensity(self, p, depth):
        """强度"""
        raise NotImplementedError
