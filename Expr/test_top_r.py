"""Checks for the top-r key transform (LinearAttn/key_centering.py). Needs CUDA for the mixer part.

  PYTHONPATH=RecurrentMemory/src python Expr/test_top_r.py
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "RecurrentMemory" / "src"))

from LinearAttn.key_centering import KeyTransform, center_keys, past_chunk_basis  # noqa: E402

torch.manual_seed(0)
device = "cuda" if torch.cuda.is_available() else "cpu"


def check_basis():
    # Keys with a few strong shared directions, so the top-4 eigenvalues are well separated.
    B, T, H, D, r, C = 2, 200, 3, 64, 4, 64
    strong = torch.randn(H, 4, D, device=device) * torch.tensor([6.0, 4.0, 3.0, 2.0], device=device)[:, None]
    keys = torch.randn(B, T, H, D, device=device) + torch.einsum("bthi,hid->bthd", torch.randn(B, T, H, 4, device=device), strong)
    basis = past_chunk_basis(keys, r, C)
    assert basis.shape == (B, 4, H, D, r), basis.shape
    assert torch.allclose(past_chunk_basis(keys, r, C, exact=True).abs(), basis.abs(), atol=2e-3), "fast != exact"
    assert basis[:, 0].abs().max() == 0, "chunk 0 must have no basis"
    for n in range(1, 4):
        past = keys[:, : n * C].double()
        moment = torch.einsum("bthd,bthe->bhde", past, past)
        _, vectors = torch.linalg.eigh(moment)
        exact = vectors[..., -r:].flip(-1).float()
        overlap = (exact * basis[:, n]).sum(-2).abs()  # |u_i . v_i|
        assert overlap.min() > 0.999, f"chunk {n}: overlap {overlap.min():.4f}"
    print("basis matches the exact top-4 eigenvectors of the past keys")


def check_modes():
    B, T, H, D, C = 2, 150, 2, 64, 64
    k = torch.randn(B, T, H, D, device=device) + 2.0 * torch.randn(1, 1, H, D, device=device)
    centered = center_keys(k)
    basis = past_chunk_basis(centered, 4, C)
    per_token = basis.repeat_interleave(C, dim=1)[:, :T]  # [B, T, H, D, r]

    def along(x):  # coefficients on U_r, [B, T, H, r]
        return torch.einsum("bthd,bthdr->bthr", x.float(), per_token)

    assert torch.allclose(KeyTransform(H, D, None).to(device)(k), centered, atol=1e-6)
    removed = KeyTransform(H, D, "remove").to(device)(k)
    assert along(removed)[:, C:].abs().max() < 1e-4, "remove left a component on U_r"
    assert torch.allclose(removed[:, :C], centered[:, :C], atol=1e-6), "first chunk must be unchanged"
    shrunk = KeyTransform(H, D, "shrink", x=2.0).to(device)(k)
    assert torch.allclose(along(shrunk), 0.5 * along(centered), atol=1e-4), "shrink is not D = I/2"
    residual = lambda x: x.float() - torch.einsum("bthr,bthdr->bthd", along(x), per_token)
    assert torch.allclose(residual(shrunk), residual(centered), atol=1e-4), "shrink changed the residual"
    damp = KeyTransform(H, D, "damp", x=2.0).to(device)
    assert torch.allclose(damp(k), centered, atol=1e-5), "damp must start at D = I"
    with torch.no_grad():
        damp.damp_theta.fill_(-50.0)  # tanh -> -1, D -> 1/x
    assert torch.allclose(damp(k), shrunk, atol=1e-4), "damp at its lower bound must equal shrink"
    d = damp.diagonal()
    assert d.min() >= 0.5 - 1e-6 and d.max() <= 2.0 + 1e-6
    suppress = KeyTransform(H, D, "suppress").to(device)
    d = suppress.diagonal()
    assert torch.allclose(d, torch.full_like(d, 0.98), atol=1e-4), "suppress must start at alpha = 0.02"
    with torch.no_grad():
        suppress.suppress_theta.fill_(0.0)  # alpha = 0.5 -> D = 0.5 = shrink
    assert torch.allclose(suppress(k), shrunk, atol=1e-4), "suppress at alpha = 0.5 must equal shrink"
    with torch.no_grad():
        suppress.suppress_theta.fill_(50.0)  # alpha -> 1 -> remove
    assert torch.allclose(suppress(k), removed, atol=1e-4), "suppress at alpha = 1 must equal remove"
    print("center / remove / shrink / damp / suppress behave as defined")


def check_causal():
    B, T, H, D = 1, 200, 2, 64
    k = torch.randn(B, T, H, D, device=device, requires_grad=True)
    for mode in ("remove", "damp"):
        out = KeyTransform(H, D, mode).to(device)(k)
        t = 100
        (grad,) = torch.autograd.grad(out[:, t].sum(), k)
        assert grad[:, t + 1:].abs().max() == 0, f"{mode}: output at {t} depends on later keys"
        later = k.detach().clone()
        later[:, t + 1:] += torch.randn_like(later[:, t + 1:])
        assert torch.allclose(KeyTransform(H, D, mode).to(device)(later)[:, : t + 1], out[:, : t + 1].detach(), atol=1e-5)
    print("transform is causal (values and gradients)")


def check_mixers():
    if device != "cuda":
        print("SKIP mixer checks: no CUDA")
        return
    import zoology_mixers as zm

    classes = {"iso_kdn": zm.IsoKDNMixer, "diag_kdn": zm.DiagKDNMixer, "gdn2": zm.GDN2Mixer, "mesa_net": zm.MesaNetMixer}
    for name, cls in classes.items():
        heads = 4 if name == "mesa_net" else 8
        for head_dim in (64, 128):
            for mode in (None, "remove", "shrink", "damp", "suppress"):
                torch.manual_seed(0)
                kwargs = {"center_keys": True, "top_r_mode": mode} if mode else {"center_keys": True}
                mixer = cls(d_model=heads * head_dim, num_heads=heads, head_dim=head_dim, layer_idx=1, **kwargs).cuda()
                x = torch.randn(4, 256, heads * head_dim, device="cuda", requires_grad=True)
                out = mixer(x)
                out.square().mean().backward()
                assert torch.isfinite(out).all() and torch.isfinite(x.grad).all(), (name, head_dim, mode)
                if mode in ("damp", "suppress"):
                    grad = getattr(mixer.mixer.key_transform, f"{mode}_theta").grad
                    assert grad is not None and grad.abs().sum() > 0, (name, head_dim, "no damp gradient")
        print(f"{name}: forward/backward finite for centering and all three arms, d64 and d128")


def check_real_keys():
    """Fast vs exact basis on centered keys of the trained iso_kdn + C checkpoint (d128), 1024:256."""
    if device != "cuda":
        return
    from state_geometry import build_model
    from zoology.data.multiquery_ar import MQARConfig

    path = "/work/hdd/bgly/vwilliam/mqar-checkpoints/3581192-164304/iso_kdn-h8-d128-m131072-ck-lr4.0e-04.pt"
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    model = build_model(checkpoint)
    captured = []
    for module in model.modules():
        if getattr(module, "key_transform", None) is not None:
            module.key_transform.register_forward_hook(lambda m, i, o: captured.append(o.float()))
    data = MQARConfig(vocab_size=checkpoint["config"]["model"]["vocab_size"], input_seq_len=1024,
                      num_examples=32, num_kv_pairs=256).build(seed=1234)
    with torch.no_grad():
        model(data.inputs.cuda())
    keys = captured[0]
    exact = past_chunk_basis(keys, 4, 64, exact=True)[:, 1:]
    fast = past_chunk_basis(keys, 4, 64)[:, 1:]
    chunks = keys.shape[1] // 64
    x = keys.view(keys.shape[0], chunks, 64, *keys.shape[2:])[:, :-1]
    moment = torch.einsum("bnchd,bnche->bnhde", x, x).cumsum(1)
    captured_energy = lambda u: torch.einsum("bnhdr,bnhde,bnher->bnh", u, moment, u)
    ratio = captured_energy(fast) / captured_energy(exact)
    overlap = (fast * exact).sum(-2).abs()
    values = torch.linalg.eigvalsh(moment).flip(-1)
    share = values[..., :4].sum(-1) / values.sum(-1)
    print(f"real keys: top-4 energy captured fast/exact min {ratio.min():.5f}, mean {ratio.mean():.5f}; "
          f"per-direction overlap min {overlap.min():.4f}, median {overlap.median():.4f}; "
          f"top-4 share of centered-key energy {share.mean():.3f}")
    assert ratio.min() > 0.999, "fast estimator misses top-4 energy"


def time_training_step():
    if device != "cuda":
        return
    import zoology_mixers as zm

    heads, head_dim = 8, 128
    x = torch.randn(256, 256, heads * head_dim, device="cuda", requires_grad=True)  # training batch, longest train length
    for mode in (None, "remove", "damp"):
        kwargs = {"center_keys": True, "top_r_mode": mode} if mode else {"center_keys": True}
        mixer = zm.IsoKDNMixer(d_model=heads * head_dim, num_heads=heads, head_dim=head_dim, layer_idx=1, **kwargs).cuda()
        for step in range(4):
            if step == 1:
                torch.cuda.synchronize(); start = time.time()
            mixer(x).square().mean().backward()
        torch.cuda.synchronize()
        print(f"iso_kdn d128, B256 T256, {mode or 'center'}: {(time.time() - start) / 3 * 1000:.0f} ms per fwd+bwd, "
              f"peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB")
        torch.cuda.reset_peak_memory_stats()


if __name__ == "__main__":
    check_basis()
    check_modes()
    check_causal()
    check_mixers()
    check_real_keys()
    time_training_step()
    print("ALL OK")
