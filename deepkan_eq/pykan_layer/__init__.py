"""pykan 的 KANLayer 與 B-spline 函式，原樣複製（MIT，見 LICENSE_pykan）。

只改了一處：layer.py 原本 `from .utils import sparse_mask`，這裡把該函式直接貼進 layer.py，
免得把整個 pykan（sympy、symbolic 分支等）一起帶進來。數值行為與 pykan 完全相同。
"""
from .layer import KANLayer
from .spline import B_batch, coef2curve, curve2coef, extend_grid

__all__ = ["KANLayer", "B_batch", "coef2curve", "curve2coef", "extend_grid"]
