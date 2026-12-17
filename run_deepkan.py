"""DeepKAN-DFE：選主幹 → 訓練 → test → 部署形式驗證，一支跑完。

範例（56G 4.2 km 的定案設定，主幹在 ROP −2 選一次，所有 ROP 共用）：
    python run_deepkan.py --rx ROPm2.txt --tx target.txt --T 24 --pool -3 2 --H 2 --k 1 --G 8 --seeds 42 43 44

    # 跳過主幹選擇，直接指定 tap（例如套用到其他 ROP）
    python run_deepkan.py --rx ROPm5.txt --tx target.txt --fb 1 \
        --trunk-taps 0 1 -3 2 -7 -1 -2 -4 -15 -12 3 -10 -5 -6 -28 -19 -33 -8 -74 -25 -22 -61 -38 \
        --pool -3 2 --H 2 --k 1 --G 8

    # 主幹在別的檔（決策 ROP）上選，套到這個檔
    python run_deepkan.py --rx ROPm5.txt --select-rx ROPm2.txt --tx target.txt --T 24 --pool -3 2
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from deepkan_eq import data as D, trunk as TR, equalizer as EQ, deploy as DP


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rx", required=True, help="接收端取樣，一行一個值，1 sample/symbol，已與 tx 對齊")
    ap.add_argument("--tx", required=True, help="傳送端 PAM4 電平 {-3,-1,1,3}，一行一個值")
    ap.add_argument("--select-rx", help="選主幹用的 rx 檔（預設 = --rx）")
    ap.add_argument("--T", type=int, default=24, help="主幹 RMpS = 線性 tap 數(含 x0) + FB")
    ap.add_argument("--fbs", type=int, nargs="+", default=[1, 2, 3, 4], help="選主幹時試的回授長度")
    ap.add_argument("--span", type=int, default=81, help="主幹候選 tap 範圍 ±span")
    ap.add_argument("--trunk-taps", type=int, nargs="+", help="直接指定主幹 tap（含 0），跳過選擇")
    ap.add_argument("--fb", type=int, help="搭配 --trunk-taps 的回授長度")
    ap.add_argument("--pool", type=int, nargs=2, default=[-3, 2], metavar=("A", "B"), help="KAN 輸入窗 x[n+A]..x[n+B]")
    ap.add_argument("--H", type=int, default=2)
    ap.add_argument("--k", type=int, default=1)
    ap.add_argument("--G", type=int, default=8)
    ap.add_argument("--lam", type=float, default=1e-2)
    ap.add_argument("--total-rmps", type=int, default=50, help="總預算；KAN 預算 = total − T")
    ap.add_argument("--steps-a", type=int, default=3000)
    ap.add_argument("--steps-b", type=int, default=7000)
    ap.add_argument("--seeds", type=int, nargs="+", default=[42])
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--deploy-n", type=int, default=3000, help="逐符號計數驗證用的 test 符號數（全部比對另用向量版）")
    ap.add_argument("--out", default="outputs", help="輸出資料夾")
    a = ap.parse_args()

    torch.set_num_threads(a.threads)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tx = D.load_txt(a.tx)
    ds = D.split(D.load_txt(a.rx), tx)
    print(f"切分 b30：train {len(ds['ytr'])}  val {len(ds['yva'])}  test {len(ds['yte'])} 符號", flush=True)

    if a.trunk_taps:
        assert a.fb is not None, "--trunk-taps 需要搭配 --fb"
        fb, trunk = a.fb, list(a.trunk_taps)
        assert 0 in trunk, "主幹要含 x0（tap 0）"
    else:
        sel = ds if not a.select_rx else D.split(D.load_txt(a.select_rx), tx)
        print(f"選主幹 T={a.T}（候選 ±{a.span}，只看 val）", flush=True)
        fb, trunk = TR.select_trunk(sel, a.T, a.fbs, a.span)
    pool = list(range(a.pool[0], a.pool[1] + 1))
    lin = TR.linear_dfe(ds, trunk, fb, parts=("va", "te"))
    print(f"主幹 FB{fb} + {len(trunk)} tap = {len(trunk) + fb} RMpS: {trunk}", flush=True)
    print(f"  只用主幹（純線性 DFE）test BER {lin['err_te'] / lin['bits_te']:.3e}", flush=True)

    runs = []
    for seed in a.seeds:
        print(f"\n== seed {seed}：DeepKAN [{a.pool[0]:+d}..{a.pool[1]:+d}, {a.H}, 1] k{a.k} G{a.G} λ{a.lam}", flush=True)
        r, net, head = EQ.train(ds, trunk, fb, pool, a.H, a.k, a.G, a.lam, a.total_rmps, seed, a.steps_a, a.steps_b)
        if r.get("fail"):
            print("  訓練發散（NaN）", flush=True)
            runs.append({"seed": seed, **r})
            continue
        model = DP.export(net, head, trunk, fb, pool)
        # 部署形式：先拿全部 test 比對 torch 輸出，再拿前 deploy_n 個逐項數乘法
        y_torch = EQ.predict(net, head, ds["Xte"], trunk, fb, pool)
        y_dep, per = DP.infer(model, ds["Xte"], a.deploy_n)
        dev = float(np.max(np.abs(y_dep - y_torch[:len(y_dep)])))
        theo = DP.theoretical(model)
        print(f"  best step {r['best_step']}  val MSE {r['val_mse']:.4f}  "
              f"test BER {r['test_ber']:.3e} ({r['test_err']}/{r['bits_test']} bits)", flush=True)
        print(f"  RMpS {r['rmps']} = 主幹 {r['trunk_rmps']} + KAN {r['edges']} 邊 × {a.k + 2}；"
              f"部署計數 {per['rmps']:.1f} RMpS、基底 {per['basis_muls']:.1f} 乘、{per['n_exp']:.0f} exp、"
              f"{per['lookups']:.0f} 次區段查找", flush=True)
        print(f"  部署形式 vs torch：前 {len(y_dep)} 符號最大差 {dev:.2e}", flush=True)
        r.update({"seed": seed, "deploy_counts": per, "deploy_theory": theo, "deploy_max_abs_diff": dev})
        runs.append(r)
        torch.save({"net": net.state_dict(), "head": head, "cfg": vars(a), "trunk": trunk, "fb": fb, "pool": pool},
                   out / f"deepkan_s{seed}.pt")

    ok = [r for r in runs if not r.get("fail")]
    if ok:
        err, bits = sum(r["test_err"] for r in ok), sum(r["bits_test"] for r in ok)
        print(f"\n{len(ok)} seed 合併 test BER {err / bits:.3e}（Σ錯誤 / Σ位元 = 逐 seed 算術平均）", flush=True)
    summary = {"args": vars(a), "trunk": trunk, "fb": fb, "pool": pool, "linear_dfe": lin,
               "runs": [{k: v for k, v in r.items() if k != "curve"} for r in runs],
               "curves": {r["seed"]: r.get("curve") for r in runs}}
    name = Path(a.rx).stem
    (out / f"summary_{name}.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"結果寫到 {out / f'summary_{name}.json'}", flush=True)


if __name__ == "__main__":
    main()
