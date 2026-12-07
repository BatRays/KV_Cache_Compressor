from transformers import DynamicCache

from kvc.quant import comp_k, comp_v


class KVCCache(DynamicCache):
    def __init__(self, cfg, pca=None):
        super().__init__()
        self.cfg = cfg
        self.pca = pca
        self.done = {}
        self.calls = 0

    def update(self, k, v, li, *args, **kwargs):
        self.calls += 1
        c = self.cfg
        if c.name == "fp":
            return super().update(k, v, li, *args, **kwargs)
        v = comp_v(v, c, self.pca, li)
        if c.ktok:
            k = comp_k(k, c, self.pca, li)
            return super().update(k, v, li, *args, **kwargs)
        ks, vs = super().update(k, v, li, *args, **kwargs)
        n = self.done.get(li, 0)
        t = ks.shape[2]
        m = (t - n) // c.gk * c.gk
        if m > 0:
            ks[:, :, n:n + m] = comp_k(ks[:, :, n:n + m], c, self.pca, li)
            n += m
        self.done[li] = n
        return ks, vs
