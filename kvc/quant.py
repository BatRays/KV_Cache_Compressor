import torch


def quant(xs, b, sym, p2):
    # xs [..., g]: one group per last-dim row; returns integer codes q, scale s, zero z
    if sym:
        m = 2 ** (b - 1) - 1
        s = xs.abs().amax(-1, keepdim=True) / m
    else:
        m = 2 ** b - 1
        mn = xs.amin(-1, keepdim=True)
        s = (xs.amax(-1, keepdim=True) - mn) / m
    s = s.clamp(min=1e-8)
    if p2:
        s = torch.exp2(torch.ceil(torch.log2(s)))
    if sym:
        q = torch.round(xs / s).clamp(-m, m)
        return q, s, torch.zeros_like(s)
    z = torch.round(-mn / s)
    q = (torch.round(xs / s) + z).clamp(0, m)
    return q, s, z


def qdq_last(xs, b, sym, p2):
    q, s, z = quant(xs, b, sym, p2)
    return (q - z) * s


def qdq(x, b, dim, g, sym, p2):
    # groups of g consecutive entries along `dim` share one scale (same math as spec 5.7, vectorized)
    if b is None:
        return x
    n = x.shape[dim]
    xt = x.movedim(dim, -1)
    full = n // g * g
    parts = []
    if full > 0:
        a = xt[..., :full]
        sh = a.shape
        a = a.reshape(*sh[:-1], full // g, g)
        parts.append(qdq_last(a, b, sym, p2).reshape(sh))
    if full < n:
        parts.append(qdq_last(xt[..., full:], b, sym, p2))
    y = parts[0] if len(parts) == 1 else torch.cat(parts, -1)
    return y.movedim(-1, dim).contiguous()


def qdq_ref(x, b, dim, g, sym, p2):
    if b is None:
        return x
    n = x.shape[dim]
    out = torch.empty_like(x)
    i = 0
    while i < n:
        j = min(i + g, n)
        xs = x.narrow(dim, i, j - i)
        if sym:
            m = 2 ** (b - 1) - 1
            s = xs.abs().amax(dim=dim, keepdim=True) / m
        else:
            m = 2 ** b - 1
            mn = xs.amin(dim=dim, keepdim=True)
            s = (xs.amax(dim=dim, keepdim=True) - mn) / m
        s = s.clamp(min=1e-8)
        if p2:
            s = torch.exp2(torch.ceil(torch.log2(s)))
        if sym:
            y = torch.round(xs / s).clamp(-m, m) * s
        else:
            z = torch.round(-mn / s)
            y = ((torch.round(xs / s) + z).clamp(0, m) - z) * s
        out.narrow(dim, i, j - i).copy_(y)
        i = j
    return out


def basis(pca, li, kind, r):
    if pca is None or r >= 64:
        return None
    return pca[kind][li][:, :, :r].contiguous()


def comp_k(x, cfg, pca, li):
    if cfg.kb is None and cfg.kr >= 64:
        return x
    p = basis(pca, li, "K", cfg.kr)
    c = x if p is None else torch.einsum("bhtd,hdr->bhtr", x, p)
    if cfg.ktok:
        c = qdq(c, cfg.kb, 3, min(cfg.gv, cfg.kr), cfg.sym, cfg.p2)
    else:
        c = qdq(c, cfg.kb, 2, cfg.gk, cfg.sym, cfg.p2)
    if p is None:
        return c
    return torch.einsum("bhtr,hdr->bhtd", c, p)


def comp_v(x, cfg, pca, li):
    if cfg.vb is None and cfg.vr >= 64:
        return x
    p = basis(pca, li, "V", cfg.vr)
    c = x if p is None else torch.einsum("bhtd,hdr->bhtr", x, p)
    c = qdq(c, cfg.vb, 3, min(cfg.gv, cfg.vr), cfg.sym, cfg.p2)
    if p is None:
        return c
    return torch.einsum("bhtr,hdr->bhtd", c, p)
