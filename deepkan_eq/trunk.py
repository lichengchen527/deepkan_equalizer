"""線性主幹（linear DFE）的 tap 選擇，以及 KAN 輸入窗的生長順序。

主幹大小 T = 線性 tap 數（含 x0）+ 回授 tap 數 FB，每個都是 1 個乘法，所以主幹佔 T RMpS。
選法（只用 train/val，不碰 test）
    1. 固定 x0 + bias + FB 個回授，在候選 ±span 的線性 tap 中做前向逐步選擇（OLS 正交化後
       挑殘差相關最大者），得到一條 tap 排序。
    2. 每個 FB 都跑一條；給定 T，取「前 T−1−FB 個 tap」組成的純線性 DFE，val MSE 最低的 FB 勝出。
    原始實驗在決策 ROP（56G 4.2 km 為 ROP −2）上選一次，之後所有 ROP 共用同一組 tap（權重每個 ROP 重訓）。
"""
import numpy as np

from . import data as D


def _feats(X, tap_list):
    return D.taps(X, tap_list)


def forward_select(ds, fb, span=81, kmax=45):
    """回傳依加入順序排列的 tap（不含 x0）。"""
    pool = [i for i in range(-span, span + 1) if i != 0]
    Xtr, ytr = ds["Xtr"], ds["ytr"]
    B = np.hstack([_feats(Xtr, [0]), np.ones((len(Xtr), 1)), D.fb_matrix(ytr, fb)])
    Q, _ = np.linalg.qr(B)
    C = _feats(Xtr, pool)
    C -= C.mean(0)
    C /= C.std(0) + 1e-12
    C -= Q @ (Q.T @ C)
    r = ytr - Q @ (Q.T @ ytr)
    order, alive = [], np.ones(len(pool), bool)
    for _ in range(min(kmax, len(pool))):
        nrm = np.einsum("ij,ij->j", C, C)
        sc = np.where(nrm > 1e-8 * len(C), (C.T @ r) ** 2 / np.maximum(nrm, 1e-30), 0.0)
        sc[~alive] = -1
        j = int(sc.argmax())
        order.append(j)
        alive[j] = False
        q = C[:, j] / np.linalg.norm(C[:, j])
        r -= q * (q @ r)
        C -= np.outer(q, q @ C)
    return [pool[j] for j in order]


def linear_dfe(ds, tap_list, fb, parts=("va",)):
    """純線性 DFE（ridge 閉式解），回傳各段 DD MSE 與錯誤數。"""
    add1 = lambda X: np.hstack([_feats(X, tap_list), np.ones((len(X), 1))])
    Ftr = add1(ds["Xtr"])
    w = D.ridge(np.hstack([Ftr, D.fb_matrix(ds["ytr"], fb)]), ds["ytr"])
    wf, wd = w[:Ftr.shape[1]], w[Ftr.shape[1]:]
    out = {}
    for p in parts:
        yh = D.dd_decode(add1(ds["X" + p]) @ wf, wd)
        out["mse_" + p] = float(np.mean((yh - ds["y" + p]) ** 2))
        out["err_" + p] = D.bit_errors(yh, ds["y" + p])
        out["bits_" + p] = 2 * len(yh)
    return out


def select_trunk(ds, T, fbs=(1, 2, 3, 4), span=81, kmax=45, verbose=True):
    """回傳 (FB, 主幹 tap 列表含 x0)。"""
    best = None
    for fb in fbs:
        n = T - 1 - fb
        if n < 0:
            continue
        order = forward_select(ds, fb, span, kmax)
        tr = [0] + order[:n]
        r = linear_dfe(ds, tr, fb)
        if verbose:
            print(f"  T{T} FB{fb}: 純線性 DFE val MSE {r['mse_va']:.4f}", flush=True)
        if best is None or r["mse_va"] < best[0]:
            best = (r["mse_va"], fb, tr)
    return best[1], best[2]          # 照選入順序（x0 在前）；順序不影響解，但影響浮點加總順序


def window_growth(ds, nmax=12, fb=4, span=10):
    """KAN 輸入窗的生長順序：連續 FFE ±span 的 |w|·std 重要度，從 x0 往重要的一側長。
    回傳 tap 順序，前 n 個的 [min, max] 就是長度 n 的窗。"""
    tl = list(range(-span, span + 1))
    F = np.hstack([_feats(ds["Xtr"], tl), np.ones((len(ds["Xtr"]), 1))])
    w = D.ridge(np.hstack([F, D.fb_matrix(ds["ytr"], fb)]), ds["ytr"])
    imp = {t: abs(w[i]) * ds["Xtr"][:, D.C0 + t].std() for i, t in enumerate(tl)}
    lo = hi = 0
    seq = [0]
    while len(seq) < nmax:
        if imp[lo - 1] >= imp[hi + 1]:
            lo -= 1
            seq.append(lo)
        else:
            hi += 1
            seq.append(hi)
    return seq
