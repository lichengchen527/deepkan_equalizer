"""DeepKAN 非線性部分：KANLayer(n→H) → KANLayer(H→1)，只用 pykan 的 KANLayer。

不用 pykan 的 MultKAN，因為 MultKAN 每個節點還有 node_scale / node_bias / subnode_scale /
subnode_bias 這些 affine，會多出乘法。這裡第一層各節點的輸出就是「進來的邊直接相加」。

每條邊   φ(x) = scale_sp · Σ_m c_m B_m(x) + scale_base · SiLU(x)
成本     B-spline 在任一點只有 k+1 個基底非零；scale_sp 是常數，推論前乘進係數
         → 每條邊 (k+1) 個係數乘法 + 1 個 scale_base 乘法 = k+2 RMpS
         基底值本身怎麼求（查區段 + 多項式）與 SiLU 的 exp 另計，不折進 RMpS（見 deploy.py）
剪枝     稠密訓練一段後，依各邊平均 |φ| 由大到小貪婪挑邊，直到 RMpS 預算用完；
         清掉死節點（沒有進邊或沒有出邊的隱藏節點）後補位，最後固定遮罩。
"""
import torch
import torch.nn as nn

from .pykan_layer import KANLayer


def edge_cost(k):
    return k + 2


class DeepKAN(nn.Module):
    def __init__(self, n_in, H, k, G, seed):
        super().__init__()
        torch.manual_seed(seed)
        self.k = k
        mk = lambda i, o: KANLayer(i, o, num=G, k=k, grid_range=[-3.5, 3.5], save_plot_data=False)
        self.L = nn.ModuleList([mk(n_in, H), mk(H, 1)])

    def forward(self, x, ret_post=False):
        posts = []
        h, _, p, _ = self.L[0](x)
        posts.append(p)
        y, _, p, _ = self.L[1](h)
        posts.append(p)
        return (y, posts) if ret_post else y

    def update_grid(self, x):
        """依樣本分位數重排每個輸入的 grid（pykan 的 update_grid_from_samples），並重新擬合係數。"""
        with torch.no_grad():
            self.L[0].update_grid_from_samples(x)
            h, _, _, _ = self.L[0](x)
            h = h + 1e-3 * torch.randn_like(h)    # 剪枝後死節點輸出為常數 → grid 退化成 NaN；它的出邊已遮罩
            self.L[1].update_grid_from_samples(h)

    # ---------------------------------------------------------------- 遮罩與成本
    def masks(self):
        return [l.mask.data for l in self.L]           # 每層 [in, out]

    def n_edges(self, ms=None):
        ms = ms or self.masks()
        return int(sum(float(m.sum()) for m in ms))

    def cost(self, ms=None):
        """非線性部分的 RMpS = 存活邊數 × (k+2)。"""
        return edge_cost(self.k) * self.n_edges(ms)

    @staticmethod
    def cleanup(ms):
        """移除不影響輸出的邊：沒有進邊的隱藏節點，其出邊也刪；沒有出邊的，其進邊也刪。"""
        ms = [m.clone() for m in ms]
        for _ in range(3):
            for j in range(ms[0].shape[1]):
                if ms[0][:, j].sum() == 0:
                    ms[1][j, :] = 0
                if ms[1][j, :].sum() == 0:
                    ms[0][:, j] = 0
        return ms

    def prune_to_budget(self, x, budget):
        with torch.no_grad():
            _, posts = self.forward(x, ret_post=True)
        sc = [p.abs().mean(0).T.clone() for p in posts]          # posts[l]: [batch, out, in] → [in, out]
        edges = sorted(((float(sc[l][i, j]), l, i, j) for l in range(len(sc))
                        for i in range(sc[l].shape[0]) for j in range(sc[l].shape[1])), reverse=True)
        ms = [torch.zeros_like(m) for m in self.masks()]
        for _ in range(4):
            for _, l, i, j in edges:
                if ms[l][i, j]:
                    continue
                ms[l][i, j] = 1
                if self.cost(ms) > budget:
                    ms[l][i, j] = 0
            new = self.cleanup(ms)
            if all(torch.equal(a, b) for a, b in zip(new, ms)):
                break
            ms = new
        ms = self.cleanup(ms)
        for l, m in zip(self.L, ms):
            l.mask.data.copy_(m)
            l.scale_sp.data *= m
            l.scale_base.data *= m

    @staticmethod
    def l1(posts):
        """稀疏正則：各邊輸出 |φ| 的平均，全部加總。"""
        return sum(p.abs().mean(0).sum() for p in posts)
