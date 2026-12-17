"""資料讀取、切分、DFE 解碼與位元錯誤計數。

切分（b30，照時間順序、不洗牌）
    每個符號取以它為中心的 W_MAX=301 點窗（中心在第 C0=150 點），模型要用哪些 tap 再從窗裡挑欄位。
    train  0 ~ 30%                       訓練、z-score 統計量
    val    30% + W_MAX ~ 37.5%           挑 step（val MSE）、挑架構
    test   37.5% + W_MAX ~ 結尾（約 62%）  只拿來報 BER
    段與段之間空 W_MAX 個符號，避免窗重疊。z-score 只用 train 段。
"""
import numpy as np

W_MAX, C0 = 301, 150
VAL_FRAC, TEST_START = 0.075, 0.375

PAM4 = np.array([-3.0, -1.0, 1.0, 3.0])
_GRAY = np.array([1, 0, 2, 3])        # 電平索引 -> Gray 碼：-3→01, -1→00, +1→10, +3→11
_POP = np.array([0, 1, 1, 2])         # 2 bit 的 popcount
RIDGE_ALPHA = 1e-4


def load_txt(path):
    """一行一個數值的文字檔。"""
    return np.loadtxt(path)


def split(rx, tx, train_frac=0.30):
    """rx：接收端取樣（1 sample/symbol，已與 tx 對齊）；tx：PAM4 電平 {-3,-1,1,3}。"""
    n = min(len(rx), len(tx))
    rx, tx = rx[:n].astype(np.float64), tx[:n].astype(np.float64)
    nw = n - W_MAX + 1
    ntr = int(nw * train_frac)
    mu, sd = rx[C0:C0 + ntr].mean(), max(rx[C0:C0 + ntr].std(), 1e-8)
    rx = (rx - mu) / sd
    X = np.lib.stride_tricks.sliding_window_view(rx, W_MAX)[:nw]
    y = tx[C0:C0 + nw]
    va = slice(ntr + W_MAX, int(nw * (train_frac + VAL_FRAC)))
    te = slice(int(nw * TEST_START) + W_MAX, nw)
    return {"Xtr": X[:ntr], "ytr": y[:ntr], "Xva": X[va], "yva": y[va], "Xte": X[te], "yte": y[te],
            "mu": mu, "sd": sd}


def taps(X, tap_list):
    """從 301 點窗挑出相對中心的 tap（0 = 目前符號，負 = 過去，正 = 未來）。"""
    return np.ascontiguousarray(X[:, [C0 + t for t in tap_list]])


def fb_matrix(y, nfb):
    """回授矩陣：第 j 欄 = y[n-1-j]。訓練時 y 用真值（teacher forcing）。"""
    fb = np.zeros((len(y), nfb))
    for j in range(nfb):
        fb[j + 1:, j] = y[:len(y) - j - 1]
    return fb


def ridge(Phi, y, alpha=RIDGE_ALPHA):
    A = Phi.T @ Phi
    A[np.diag_indices_from(A)] += alpha
    return np.linalg.solve(A, Phi.T @ y)


def slicer(v):
    return -3.0 if v < -2 else (-1.0 if v < 0 else (1.0 if v < 2 else 3.0))


def dd_decode(ff, wd):
    """判決回授：ff = 前饋部分（主幹 + bias + KAN），wd = 回授權重。
    逐符號跑，回授暫存器放的是**自己的判決**，不是真值。回傳 soft 輸出。"""
    nfb = len(wd)
    if nfb == 0:
        return ff
    reg = np.zeros(nfb)
    out = np.empty(len(ff))
    for i in range(len(ff)):
        v = ff[i] + wd @ reg
        out[i] = v
        reg[1:] = reg[:-1]
        reg[0] = slicer(v)
    return out


def bit_errors(yhat, y):
    """切到最近的 PAM4 電平 → Gray 碼 → XOR 後數錯幾個位元。"""
    s = np.abs(yhat[:, None] - PAM4[None, :]).argmin(1)
    t = np.abs(y[:, None] - PAM4[None, :]).argmin(1)
    return int(_POP[_GRAY[s] ^ _GRAY[t]].sum())
