"""把訓練好的 DeepKAN-DFE 匯出成「部署形式」，用純 numpy 逐符號推論，並逐項數乘法。

為什麼要有這支：torch 的 KANLayer.forward 跟部署時要做的運算不一樣。
    torch：每條邊算全部 G+k 個 B-spline 基底，再和 G+k 個係數做 einsum，再乘 scale_sp、scale_base、mask；
           被剪掉的邊照樣算完，最後才乘 0。
    部署：參數全部固定。每個輸入先找出落在哪個 grid 區段，只算 k+1 個非零基底；
          scale_sp 先乘進係數；被剪掉的邊不存在。
這裡的 infer() 只做部署形式的運算，並驗證輸出與 torch 版一致（同樣的 test BER）。

乘法分三類計數（每個符號）
    rmps        與學習參數相乘：主幹 tap、回授、每條邊 (k+1) 個係數 + 1 個 scale_base → 本專案的 RMpS
    basis_muls  求基底值的乘法（Cox–de Boor 遞迴，除以常數也算成乘倒數）；只跟輸入有關，
                同一個輸入的所有出邊共用（pykan 的 grid 是每個輸入一組）
    n_exp       SiLU 的 exp，每個存活輸入一次，同樣由出邊共用
另外每個存活輸入需要一次「區段查找」（和 grid 點比大小），不是乘法。
"""
import numpy as np

from . import data as D


def export(net, head, trunk, fb, pool):
    """匯出成純數字：只留存活的邊，scale_sp 折進係數。"""
    nT = len(trunk)
    layers = []
    for L in net.L:
        grid = L.grid.detach().double().numpy()                 # [in, G+2k+1]（含兩端延伸）
        coef = L.coef.detach().double().numpy()                 # [in, out, G+k]
        sp = L.scale_sp.detach().double().numpy()               # [in, out]
        sb = L.scale_base.detach().double().numpy()
        mask = L.mask.detach().numpy()
        edges = []
        for i in range(mask.shape[0]):
            for j in range(mask.shape[1]):
                if mask[i, j]:
                    edges.append({"in": i, "out": j, "coef": coef[i, j] * sp[i, j], "sb": float(sb[i, j])})
        layers.append({"in_dim": mask.shape[0], "out_dim": mask.shape[1], "k": L.k, "grid": grid, "edges": edges})
    return {"trunk": list(trunk), "w_trunk": head[:nT].copy(), "bias": float(head[nT]),
            "fb": fb, "w_fb": head[nT + 1:].copy(), "pool": list(pool), "layers": layers}


class Counter:
    def __init__(self):
        self.rmps = 0
        self.basis_muls = 0
        self.n_exp = 0
        self.lookups = 0


def local_basis(x, t, k, cnt):
    """x 落在 t（延伸後的 grid）的哪一段，以及該段 k+1 個非零基底值。
    與 pykan B_batch 相同的定義：x 超出 [t_0, t_last) 時所有基底為 0。"""
    cnt.lookups += 1
    if not (t[0] <= x < t[-1]):
        return {}
    i = int(np.searchsorted(t, x, side="right")) - 1
    N = {i: 1.0}
    nt = len(t)
    for d in range(1, k + 1):
        new = {}
        for j in range(max(i - d, 0), min(i, nt - 2 - d) + 1):
            v = 0.0
            den = t[j + d] - t[j]
            if j in N and den != 0:
                v += (x - t[j]) / den * N[j]
                cnt.basis_muls += 2
            den = t[j + d + 1] - t[j + 1]
            if j + 1 in N and den != 0:
                v += (t[j + d + 1] - x) / den * N[j + 1]
                cnt.basis_muls += 2
            new[j] = v
        N = new
    return N


def _layer(x, layer, cnt):
    k = layer["k"]
    used = sorted({e["in"] for e in layer["edges"]})
    basis, silu = {}, {}
    for i in used:                                   # 每個存活輸入：一次區段查找 + 基底 + 一次 exp
        basis[i] = local_basis(x[i], layer["grid"][i], k, cnt)
        silu[i] = x[i] / (1.0 + np.exp(-x[i]))
        cnt.n_exp += 1
    out = np.zeros(layer["out_dim"])
    for e in layer["edges"]:                         # 每條邊：k+1 個係數乘法 + 1 個 scale_base 乘法
        v = 0.0
        for m, b in basis[e["in"]].items():
            v += e["coef"][m] * b
        cnt.rmps += k + 1                            # 硬體固定做 k+1 個（超出 grid 時基底為 0，乘法照算）
        v += e["sb"] * silu[e["in"]]
        cnt.rmps += 1
        out[e["out"]] += v                           # 節點輸出 = 進邊相加，沒有額外乘法
    return out


def infer(model, X, n=None):
    """逐符號部署推論（含判決回授）。X：301 點窗矩陣。回傳 (soft 輸出, 每符號平均計數)。"""
    n = len(X) if n is None else min(n, len(X))
    XT, Z = D.taps(X[:n], model["trunk"]), D.taps(X[:n], model["pool"])
    reg = np.zeros(model["fb"])
    out = np.empty(n)
    cnt = Counter()
    for s in range(n):
        v = model["bias"]
        for w, x in zip(model["w_trunk"], XT[s]):    # 主幹：每個 tap 1 個乘法
            v += w * x
            cnt.rmps += 1
        for w, d in zip(model["w_fb"], reg):         # 回授：每個 tap 1 個乘法（d 是自己的判決）
            v += w * d
            cnt.rmps += 1
        h = Z[s]
        for layer in model["layers"]:
            h = _layer(h, layer, cnt)
        v += h[0]
        out[s] = v
        if model["fb"]:
            reg[1:] = reg[:-1]
            reg[0] = D.slicer(v)
    per = {k: getattr(cnt, k) / n for k in ("rmps", "basis_muls", "n_exp", "lookups")}
    return out, per


def theoretical(model):
    """不跑資料，直接由結構算：RMpS、每符號 exp 數、區段查找數。"""
    rmps = len(model["trunk"]) + model["fb"]
    n_exp = 0
    for layer in model["layers"]:
        rmps += (layer["k"] + 2) * len(layer["edges"])
        n_exp += len({e["in"] for e in layer["edges"]})
    return {"rmps": rmps, "n_exp": n_exp, "lookups": n_exp}
