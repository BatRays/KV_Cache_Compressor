import importlib.util
import math

import pytest
import torch

from conftest import ROOT
from kvc import cost
from kvc.cache import KVCCache
from kvc.configs import GRID, get
from kvc.evaluate import ppl_item, ref_lp, retrieval_item
from kvc.pca import fit
from kvc.quant import comp_k, qdq, qdq_ref, quant


def test1_hook_once_per_layer(mt, text_ids):
    model, tok, dev = mt
    c = KVCCache(get("int16"))
    with torch.no_grad():
        model(input_ids=text_ids[:, :64], past_key_values=c, use_cache=True)
    assert c.calls == model.config.num_hidden_layers
    with torch.no_grad():
        model(input_ids=text_ids[:, 64:65], past_key_values=c, use_cache=True)
    assert c.calls == 2 * model.config.num_hidden_layers


def test2_fp_matches_plain(mt, text_ids):
    model, tok, dev = mt
    ids = text_ids[:, :256]
    with torch.no_grad():
        a = model(input_ids=ids, use_cache=False).logits
        b = model(input_ids=ids, past_key_values=KVCCache(get("fp")), use_cache=True).logits
    assert (a - b).abs().max().item() < 1e-4


def test3_key_buffer(mt, text_ids):
    model, tok, dev = mt
    cfg = get("k4v4_asym_pow2")
    ids = text_ids[:, :128]
    raw = KVCCache(get("fp"))
    with torch.no_grad():
        model(input_ids=ids, past_key_values=raw, use_cache=True)
    rk = raw.layers[0].keys
    c = KVCCache(cfg)
    with torch.no_grad():
        model(input_ids=ids[:, :100], past_key_values=c, use_cache=True)
    k = c.layers[0].keys
    diff = (k - rk[:, :, :100]).abs().amax(dim=(0, 1, 3))
    assert bool((diff[:96] > 0).all())
    assert bool((diff[96:100] == 0).all())
    i = 100
    while i < 128:
        with torch.no_grad():
            model(input_ids=ids[:, i:i + 1], past_key_values=c, use_cache=True)
        i += 1
    k = c.layers[0].keys
    assert k.shape[2] == 128
    want = comp_k(rk[:, :, 96:128], cfg, None, 0)
    assert torch.allclose(k[:, :, 96:128], want, atol=1e-6)
    assert bool(((k[:, :, 96:128] - rk[:, :, 96:128]).abs().amax(dim=(0, 1, 3)) > 0).all())


def test4_quantizer():
    torch.manual_seed(0)
    x = torch.randn(2, 2, 100, 64) * 3 + 1
    for dim, g in [(2, 32), (3, 32), (3, 48)]:
        for sym in [True, False]:
            for p2 in [True, False]:
                errs = []
                for b in [4, 8, 16]:
                    y = qdq(x, b, dim, g, sym, p2)
                    assert y.shape == x.shape
                    assert torch.equal(y, qdq_ref(x, b, dim, g, sym, p2))
                    errs.append((y - x).pow(2).mean().item())
                assert errs[0] > errs[1] > errs[2]
    for b in [4, 8]:
        for sym in [True, False]:
            e = qdq(x, b, 2, 32, sym, False)
            p = qdq(x, b, 2, 32, sym, True)
            assert (p - x).pow(2).mean() >= (e - x).pow(2).mean()
    for t in [torch.zeros(1, 1, 64, 64), torch.full((1, 1, 64, 64), 2.5)]:
        for sym in [True, False]:
            for p2 in [True, False]:
                assert not torch.isnan(qdq(t, 4, 2, 32, sym, p2)).any()
    g = x[0, 0, :32, :32]
    for b in [4, 8]:
        m = 2 ** (b - 1) - 1
        q, s, z = quant(g, b, True, False)
        y = q * s
        assert bool((y <= m * s + 1e-6).all()) and bool((y >= -m * s - 1e-6).all())
        q, s, z = quant(g, b, False, True)
        assert q.min() >= 0 and q.max() <= 2 ** b - 1


EXPECT = {
    "int16": (2080, 1.000, 0.0),
    "k8v8_asym_exact": (1120, 1.857, 46.2),
    "k4v4_sym_pow2": (544, 3.824, 73.8),
    "k8v4_asym_pow2": (832, 2.500, 60.0),
    "r48": (1564, 1.330, 24.8),
    "r32_k8v8_asym_pow2": (544, 3.824, 73.8),
    "r32_k4v4_asym_pow2": (288, 7.222, 86.2),
}
COMP = {"int16": 1.000, "k8v8_asym_exact": 1.143, "k4v4_sym_exact": 1.143, "k8v8_sym_pow2": 1.000,
        "k4v4_asym_pow2": 1.000, "r48": 0.763, "r32": 0.509, "r32_k4v4_asym_pow2": 0.509,
        "r48_k8v8_asym_exact": 0.871}


def test5_memory_compute():
    for n, (b, r, m) in EXPECT.items():
        c = get(n)
        assert cost.bits(c) == b
        assert round(cost.ratio(c), 3) == r
        assert round(cost.mem_saved(c) * 100, 1) == m
    for n, v in COMP.items():
        assert round(cost.compute_rel(get(n)), 3) == v
    assert cost.bits(get("fp")) == 2080
    for c in GRID:
        if not c.p2 and c.kr == 64 and c.vr == 64:
            assert round(cost.compute_rel(c), 3) == 1.143
        if c.p2 and c.kr == 64 and c.vr == 64:
            assert round(cost.compute_rel(c), 3) == 1.000


def test6_pca(pca):
    torch.manual_seed(0)
    x = torch.randn(2, 500, 64) + 0.5
    v, e = fit(x)
    eye = torch.eye(64).expand(2, 64, 64)
    assert (v.transpose(1, 2) @ v - eye).abs().max() < 1e-4
    rec = torch.einsum("hnr,hdr->hnd", torch.einsum("hnd,hdr->hnr", x, v), v)
    assert (rec - x).abs().max() < 1e-4
    p = pca["K"][3].cpu()
    assert (p.transpose(1, 2) @ p - eye).abs().max() < 1e-4
    assert bool((e[:, :-1] >= e[:, 1:]).all())


def test7_smoke(mt, pca, text_ids):
    model, tok, dev = mt
    ids = text_ids[:, :1024]
    ref = ref_lp(model, ids, 1, get("int16"), pca)
    for n in ["int16", "k4v4_asym_pow2", "r32"]:
        r = ppl_item(model, ids, 1, get(n), pca, ref)
        assert math.isfinite(r["nll_sum"]) and r["n"] == 1023
        assert math.isfinite(r["kl_sum"])
        t = 0
        while t < 3:
            out = retrieval_item(model, tok, "passkey", 1024, 0.5, t, "sel", get(n), pca, dev)
            assert out["correct"] in (0, 1)
            t += 1
    assert abs(ppl_item(model, ids, 1, get("int16"), pca, ref)["kl_sum"]) < 1e-3


def load_alg(fname):
    spec = importlib.util.spec_from_file_location(fname[:-3], ROOT / "algorithms" / fname)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


ALGS = ["alg1_int16_reference.py", "alg2_uniform_symmetric.py", "alg3_uniform_asymmetric.py",
        "alg4_pow2_shift.py", "alg5_mixed_kv_precision.py", "alg6_headdim_reduction.py",
        "alg7_headdim_plus_quant.py"]


def test8_algorithm_files_match(mt, pca, text_ids):
    model, tok, dev = mt
    ids = text_ids[:, :256]
    seen = set()
    for f in ALGS:
        m = load_alg(f)
        for n in m.CONFIGS:
            seen.add(n)
            with torch.no_grad():
                a = model(input_ids=ids, past_key_values=KVCCache(get(n), pca), use_cache=True).logits
                b = model(input_ids=ids, past_key_values=m.make_cache(n, dev, pca), use_cache=True).logits
            d = (a - b).abs().max().item()
            assert d <= 1e-5, (f, n, d)
    assert seen == set(c.name for c in GRID)


def test9_alg8_matches_winners(mt, pca, text_ids):
    fa_path = ROOT / "results" / "final_algorithm.json"
    if not fa_path.exists() or not (ROOT / "algorithms" / "alg8_final_context_aware.py").exists():
        pytest.skip("alg8 is written in Phase 8")
    model, tok, dev = mt
    m = load_alg("alg8_final_context_aware.py")
    fa = m.load_final()
    ids = text_ids[:, :256]
    names = set(m.settings_by_name(fa))
    assert names
    for n in names:
        with torch.no_grad():
            a = model(input_ids=ids, past_key_values=KVCCache(get(n), pca), use_cache=True).logits
            b = model(input_ids=ids, past_key_values=m.make_cache(n, dev), use_cache=True).logits
        assert (a - b).abs().max().item() <= 1e-5, n


def test10_alg9_dynamic(mt, pca, text_ids):
    if not (ROOT / "results" / "dynamic_algorithm.json").exists():
        pytest.skip("run run_dynamic.py first")
    model, tok, dev = mt
    m = load_alg("alg9_dynamic_context_aware.py")
    fa = m.load_final()
    ids = text_ids[:, :256]
    for n in set(m.settings_by_name(fa)):
        with torch.no_grad():
            a = model(input_ids=ids, past_key_values=KVCCache(get(n), pca), use_cache=True).logits
            b = model(input_ids=ids, past_key_values=m.make_cache(n, dev), use_cache=True).logits
        assert (a - b).abs().max().item() <= 1e-5, n
    from run_dynamic import detect, rep_frac
    from kvc.decide import text_feats
    th = fa["detector"]["thresholds"]
    for s in ["def f(x):\n    return [x[i] for i in range(3)]\n" * 5, "The cat sat on the mat. It was warm. " * 2,
              "Key: 4f9a2c -> Value: 73915\nKey: 11aa22 -> Value: 55555\n", "The sky is blue today. " * 30]:
        f = text_feats(s, 10)
        f["rep"] = rep_frac(s)
        assert m.detect(m.features(s, 10), th) == detect(f, th)
