"""terrainpaint 核心 API（初始未实现，仅标准库）。"""


class TerrainPaint:
    def __init__(self, layers, tiles):
        """构造"""
        raise NotImplementedError

    def paint(self, x, y, layer, w, r):
        """绘制"""
        raise NotImplementedError

    def weights(self, x, y):
        """权重"""
        raise NotImplementedError
