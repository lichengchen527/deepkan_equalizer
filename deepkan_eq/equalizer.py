"""DeepKAN-DFE：線性主幹 + 判決回授 + DeepKAN 非線性部分的訓練與測試。

    y[n] = Σ_{t∈trunk} w_t x[n+t] + c + Σ_{j=1..FB} b_j d[n-j] + DeepKAN(x[n+a], …, x[n+b])

訓練
    1. 主幹權重（w, c, b）用 ridge 閉式解初始化，之後與 KAN 一起用梯度訓練。
    2. 回授 d 在訓練時用真值（teacher forcing），才能整批平行算。
    3. Adam，batch 1024，MSE；KAN lr 1e-2、主幹 lr 1e-3，ExpLR 在整段訓練衰減到 1/200。
    4. 階段 A（steps_a 步）：稠密 KAN + λ·L1 正則；每 200 步 update_grid。
    5. 第 steps_a 步剪枝到 RMpS 預算（= total_rmps − T），固定遮罩，重開 optimizer。
    6. 階段 B（steps_b 步）：固定遮罩微調；update_grid 持續到 steps_a + steps_b/2。
    7. 每 100 步在 val 上評估（回授用**自己的判決**），只在階段 B 挑 val MSE 最低的那一步。
測試
    用挑出的權重，在 test 段跑一次（回授同樣用自己的判決），回傳位元錯誤數。test 不參與任何選擇。
"""
import copy
import math
import time

import numpy as np
import torch
import torch.nn as nn

from . import data as D
from .model import DeepKAN

BATCH, EVAL = 1024, 100
LR_KAN, LR_HEAD = 1e-2, 1e-3
LR_DECAY = 200.0


def predict(net, head, X, trunk, fb, pool):
    """head = [主幹權重 (len(trunk)), bias, 回授權重 (fb)]。回傳 DFE soft 輸出。"""
    nT = len(trunk)
    with torch.no_grad():
        nl = net(torch.tensor(D.taps(X, pool), dtype=torch.float32)).squeeze(-1).double().numpy()
    return D.dd_decode(D.taps(X, trunk) @ head[:nT] + head[nT] + nl, head[nT + 1:])


def train(ds, trunk, fb, pool, H=2, k=1, G=8, lam=1e-2, total_rmps=50, seed=42,
          steps_a=3000, steps_b=7000, verbose=True):
    """回傳 (結果 dict, 最佳 DeepKAN, 主幹權重 head)。"""
    torch.manual_seed(seed)
    budget = total_rmps - (len(trunk) + fb)
    t = lambda a: torch.tensor(np.ascontiguousarray(a), dtype=torch.float32)
    XT = D.taps(ds["Xtr"], trunk)
    FBtr = D.fb_matrix(ds["ytr"], fb)
    XTt, FBt, Zt, Yt = t(XT), t(FBtr), t(D.taps(ds["Xtr"], pool)), t(ds["ytr"])
    nT = len(trunk)
    w0 = D.ridge(np.hstack([XT, np.ones((len(XT), 1)), FBtr]), ds["ytr"])
    head = nn.Parameter(torch.tensor(w0, dtype=torch.float32))
    net = DeepKAN(len(pool), H, k, G, seed)
    steps = steps_a + steps_b
    gamma = LR_DECAY ** (-1.0 / steps)
    grid_until = steps_a + steps_b // 2
    sub = lambda: Zt[torch.randperm(len(Zt))[:BATCH * 4]]
    net.update_grid(sub())

    def new_opt(step):
        o = torch.optim.Adam([{"params": list(net.parameters()), "lr": LR_KAN * gamma ** step},
                              {"params": [head], "lr": LR_HEAD * gamma ** step}])
        return o, torch.optim.lr_scheduler.ExponentialLR(o, gamma)

    opt, sch = new_opt(0)
    best = (float("inf"), 0, None, None, None)
    curve, run_loss, nan_step = [], [], None
    t0 = time.perf_counter()
    for step in range(steps):
        if step == steps_a:
            net.prune_to_budget(sub(), budget)
            opt, sch = new_opt(step)
        if step % 200 == 0 and 0 < step < grid_until:
            net.update_grid(sub())
        idx = torch.randint(0, len(Yt), (BATCH,))
        lin = XTt[idx] @ head[:nT] + head[nT] + FBt[idx] @ head[nT + 1:]
        if step < steps_a:
            y, posts = net(Zt[idx], ret_post=True)
            loss = torch.mean((lin + y.squeeze(-1) - Yt[idx]) ** 2) + lam * net.l1(posts)
        else:
            loss = torch.mean((lin + net(Zt[idx]).squeeze(-1) - Yt[idx]) ** 2)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sch.step()
        run_loss.append(loss.item())
        if (step + 1) % EVAL == 0:
            hw = head.detach().double().numpy()
            yh = predict(net, hw, ds["Xva"], trunk, fb, pool)
            vm, ve = float(np.mean((yh - ds["yva"]) ** 2)), D.bit_errors(yh, ds["yva"])
            curve.append({"step": step + 1, "train": float(np.mean(run_loss)), "val_mse": vm, "val_err": ve})
            run_loss = []
            if verbose and (step + 1) % 1000 == 0:
                print(f"  step {step + 1:5d}  train {curve[-1]['train']:.4f}  val MSE {vm:.4f}  val err {ve}", flush=True)
            if not math.isfinite(vm):
                nan_step = step + 1
                break
            if step + 1 > steps_a and vm < best[0]:
                best = (vm, step + 1, copy.deepcopy(net), hw.copy(), ve)
    vm, bstep, bnet, hw, ve = best
    if bnet is None:
        return {"fail": True, "nan_step": nan_step, "curve": curve}, None, None
    res = test(bnet, hw, ds, trunk, fb, pool)
    res.update({"val_mse": vm, "val_err": ve, "bits_val": 2 * len(ds["yva"]), "best_step": bstep,
                "train_s": time.perf_counter() - t0, "curve": curve,
                "trunk_rmps": len(trunk) + fb, "kan_rmps": bnet.cost(), "rmps": len(trunk) + fb + bnet.cost(),
                "edges": bnet.n_edges(), "masks": [m.int().tolist() for m in bnet.masks()]})
    return res, bnet, hw


def test(net, head, ds, trunk, fb, pool):
    yh = predict(net, head, ds["Xte"], trunk, fb, pool)
    err, bits = D.bit_errors(yh, ds["yte"]), 2 * len(ds["yte"])
    return {"test_err": err, "bits_test": bits, "test_ber": err / bits}
