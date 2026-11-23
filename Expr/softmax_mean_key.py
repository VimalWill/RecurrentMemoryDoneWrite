"""Mean-key experiments E1 and E2 on pretrained softmax transformers (Llama, Mistral).

For every layer and query head, on held-out text:

E1  Shared-direction share of the logits
        sum_{i,j} (q_i^T kbar_i)^2 / sum_{i,j} (q_i^T k_j)^2      over causal pairs j <= i
    kbar_i is the mean of the keys query i can see, so q_i^T kbar_i is the mean of
    row i's logits. Then sum_j (q_i^T k_j)^2 = n_i (q_i^T kbar_i)^2 + sum_j (q_i^T (k_j - kbar_i))^2
    exactly, and E1 is the share of raw query-key energy in the shared direction:
    the part softmax discards, because it adds the same amount to every logit in a row.

E2  Softmax output change when the key mean is removed
    post_rope  subtract the sequence mean of the rotated keys (the ones that enter
               q^T k). Every logit in row i moves by the same q_i^T kbar, so softmax
               is unchanged; this should be zero up to rounding.
    pre_rope   subtract the mean of the projected keys before RoPE, then rotate.
               Rotation makes the removed part position dependent, so this can
               change attention; it measures what softmax does NOT discard.
    Reported per head: the largest change in any attention probability
    (*_prob_max) and ||P V - P' V|| / ||P V|| for the head's output (*_out_rel).

Queries and keys are taken from the q/k/v projections with forward hooks, and
rotated with the model's own rotary embedding. As a check, softmax(QK^T/sqrt(d))V
is rebuilt and compared with the actual input to o_proj (replay_rel_error).
Grouped-query attention is handled by sharing each key head across its query
heads. Mistral's sliding window is ignored, so keep --seq-len within it (4096
for Mistral-7B-v0.1).

Usage:
  python Expr/softmax_mean_key.py --model meta-llama/Llama-3.1-8B --out Expr/results/softmax_mean_key
  python Expr/softmax_mean_key.py --model mistralai/Mistral-7B-v0.1 --out Expr/results/softmax_mean_key
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch

METRICS = ("e1_shared_share", "e2_post_rope_prob_max", "e2_post_rope_out_rel",
           "e2_pre_rope_prob_max", "e2_pre_rope_out_rel", "replay_rel_error")


def load_sequences(tokenizer, args) -> list[torch.Tensor]:
    """num_seqs chunks of seq_len tokens, each starting with BOS like a fresh document."""
    if args.text_file:
        text = Path(args.text_file).read_text()
    else:
        from datasets import load_dataset
        text = "\n\n".join(load_dataset("wikitext", "wikitext-2-raw-v1", split="test")["text"])
    ids = tokenizer(text, add_special_tokens=False, return_tensors="pt").input_ids[0]
    bos = tokenizer.bos_token_id
    body = args.seq_len - (bos is not None)
    if len(ids) < args.num_seqs * body:
        raise ValueError(f"text has {len(ids)} tokens, need {args.num_seqs * body}")
    sequences = []
    for index in range(args.num_seqs):
        chunk = ids[index * body:(index + 1) * body]
        if bos is not None:
            chunk = torch.cat([torch.tensor([bos]), chunk])
        sequences.append(chunk)
    return sequences


class Capture:
    """Forward hooks on every layer's q/k/v projections and o_proj input."""

    def __init__(self, model):
        self.store, self.handles = {}, []
        for index, layer in enumerate(model.model.layers):
            attention = layer.self_attn
            for name in ("q_proj", "k_proj", "v_proj"):
                self.handles.append(getattr(attention, name).register_forward_hook(
                    lambda module, inputs, output, key=(index, name): self.store.__setitem__(key, output.detach())))
            self.handles.append(attention.o_proj.register_forward_pre_hook(
                lambda module, inputs, key=(index, "o_in"): self.store.__setitem__(key, inputs[0].detach())))

    def remove(self):
        for handle in self.handles:
            handle.remove()


def rotate(x, cos, sin):
    """RoPE as in transformers' Llama/Mistral (rotate_half convention); x [H, T, d], cos/sin [T, d]."""
    half = x.shape[-1] // 2
    rotated = torch.cat((-x[..., half:], x[..., :half]), dim=-1)
    return x * cos + rotated * sin


def masked_softmax(logits, mask):
    return torch.softmax(logits.masked_fill(~mask, -math.inf), dim=-1)


def analyse_layer(q_raw, k_raw, v_raw, o_in, cos, sin, heads, kv_heads, head_dim, skip_first, head_chunk):
    """Per-head sums for one layer of one sequence. Inputs are [T, *] for a single sequence."""
    length = q_raw.shape[0]
    q_pre = q_raw.float().view(length, heads, head_dim).transpose(0, 1)       # [H, T, d]
    k_pre = k_raw.float().view(length, kv_heads, head_dim).transpose(0, 1)    # [Hkv, T, d]
    v = v_raw.float().view(length, kv_heads, head_dim).transpose(0, 1)
    q, k = rotate(q_pre, cos, sin), rotate(k_pre, cos, sin)
    group = heads // kv_heads
    scale = head_dim ** -0.5

    causal = torch.ones(length, length, dtype=torch.bool, device=q.device).tril()
    measured = causal.clone()  # pairs counted by E1; softmax itself always uses every causal key
    first = 1 if skip_first else 0
    measured[:first] = False
    measured[:, :first] = False
    keys_for_mean = slice(first, None)
    k_mean_post = k[:, keys_for_mean].mean(1, keepdim=True)                   # [Hkv, 1, d]
    k_centered_pre = rotate(k_pre - k_pre[:, keys_for_mean].mean(1, keepdim=True), cos, sin)

    out = {name: torch.zeros(heads, device=q.device) for name in
           ("e1_num", "e1_den", "e2_post_rope_prob_max", "e2_pre_rope_prob_max",
            "e2_post_rope_out_rel", "e2_pre_rope_out_rel")}
    replay = torch.empty(heads, length, head_dim, device=q.device)
    for start in range(0, heads, head_chunk):
        h = slice(start, min(start + head_chunk, heads))
        kv = torch.arange(h.start, h.stop, device=q.device) // group
        qh, kh, vh = q[h], k[kv], v[kv]
        logits = qh @ kh.mT                                                    # [h, T, T], unscaled
        m = measured.expand_as(logits)
        count = measured.sum(-1).clamp_min(1)
        row_mean = (logits * m).sum(-1) / count                                # q_i^T kbar_i
        out["e1_num"][h] = (count * row_mean.square()).sum(-1)
        out["e1_den"][h] = (logits.square() * m).sum((-2, -1))

        probs = masked_softmax(logits * scale, causal)
        output = probs @ vh
        replay[h] = output
        # Row-constant shift q_i^T kbar: softmax is invariant to it.
        probs_post = masked_softmax((logits - qh @ k_mean_post[kv].mT) * scale, causal)
        probs_pre = masked_softmax((qh @ k_centered_pre[kv].mT) * scale, causal)
        norm = output.norm(dim=(-2, -1)).clamp_min(1e-12)
        for name, changed in (("post_rope", probs_post), ("pre_rope", probs_pre)):
            out[f"e2_{name}_prob_max"][h] = (changed - probs).abs().amax((-2, -1))
            out[f"e2_{name}_out_rel"][h] = (changed @ vh - output).norm(dim=(-2, -1)) / norm

    reference = o_in.float().view(length, heads, head_dim).transpose(0, 1)
    out["replay_rel_error"] = (replay - reference).norm(dim=(-2, -1)) / reference.norm(dim=(-2, -1)).clamp_min(1e-12)
    return out


def run(args) -> dict:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=getattr(torch, args.dtype),
                                                 device_map=args.device)
    model.eval()
    config = model.config
    heads, kv_heads = config.num_attention_heads, getattr(config, "num_key_value_heads", config.num_attention_heads)
    head_dim = getattr(config, "head_dim", None) or config.hidden_size // heads
    layers = len(model.model.layers)
    device = next(model.parameters()).device
    sliding = getattr(config, "sliding_window", None)
    if sliding is not None and args.seq_len > sliding:
        raise ValueError(f"--seq-len {args.seq_len} exceeds the sliding window {sliding}")

    sequences = load_sequences(tokenizer, args)
    totals = {name: torch.zeros(layers, heads, device=device) for name in
              ("e1_num", "e1_den", "e2_post_rope_out_rel", "e2_pre_rope_out_rel", "replay_rel_error")}
    maxima = {name: torch.zeros(layers, heads, device=device) for name in
              ("e2_post_rope_prob_max", "e2_pre_rope_prob_max")}
    capture = Capture(model)
    try:
        for number, ids in enumerate(sequences):
            capture.store.clear()
            input_ids = ids[None].to(device)
            positions = torch.arange(input_ids.shape[1], device=device)[None]
            with torch.no_grad():
                model(input_ids, use_cache=False)
                probe = torch.zeros(1, input_ids.shape[1], head_dim, device=device, dtype=torch.float32)
                cos, sin = model.model.rotary_emb(probe, positions)
            cos, sin = cos[0].float(), sin[0].float()
            for layer in range(layers):
                with torch.no_grad():
                    result = analyse_layer(*(capture.store[(layer, name)][0] for name in ("q_proj", "k_proj", "v_proj", "o_in")),
                                           cos, sin, heads, kv_heads, head_dim, args.skip_first, args.head_chunk)
                for name in totals:
                    totals[name][layer] += result[name]
                for name in maxima:
                    maxima[name][layer] = torch.maximum(maxima[name][layer], result[name])
            print(f"sequence {number + 1}/{len(sequences)} done", flush=True)
    finally:
        capture.remove()

    count = len(sequences)
    per_head = {
        "e1_shared_share": (totals["e1_num"] / totals["e1_den"].clamp_min(1e-30)),  # pooled over sequences
        "e2_post_rope_prob_max": maxima["e2_post_rope_prob_max"],
        "e2_post_rope_out_rel": totals["e2_post_rope_out_rel"] / count,
        "e2_pre_rope_prob_max": maxima["e2_pre_rope_prob_max"],
        "e2_pre_rope_out_rel": totals["e2_pre_rope_out_rel"] / count,
        "replay_rel_error": totals["replay_rel_error"] / count,
    }
    return {
        "model": args.model, "dtype": args.dtype, "seq_len": args.seq_len, "num_seqs": count,
        "skip_first": args.skip_first, "text": args.text_file or "wikitext-2-raw-v1 test",
        "layers": layers, "heads": heads, "kv_heads": kv_heads, "head_dim": head_dim,
        "per_head": {name: value.tolist() for name, value in per_head.items()},
    }


def print_summary(result: dict) -> None:
    print(f"\n{result['model']}: {result['layers']} layers x {result['heads']} heads, "
          f"{result['num_seqs']} x {result['seq_len']} tokens, skip_first={result['skip_first']}")
    labels = ("E1 mean", "E1 min", "E1 max", "post max", "post out", "pre max", "pre out", "replay")
    print(f"{'layer':>5}" + "".join(f"{label:>10}" for label in labels))
    data = {name: torch.tensor(value) for name, value in result["per_head"].items()}
    for layer in range(result["layers"]):
        e1 = data["e1_shared_share"][layer]
        cells = (e1.mean(), e1.min(), e1.max(), data["e2_post_rope_prob_max"][layer].max(),
                 data["e2_post_rope_out_rel"][layer].mean(), data["e2_pre_rope_prob_max"][layer].max(),
                 data["e2_pre_rope_out_rel"][layer].mean(), data["replay_rel_error"][layer].max())
        print(f"{layer:>5}" + "".join(f"{float(c):>10.3g}" for c in cells))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--model", required=True, help="Hugging Face id or local path (Llama or Mistral)")
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "results" / "softmax_mean_key")
    parser.add_argument("--seq-len", type=int, default=2048)
    parser.add_argument("--num-seqs", type=int, default=8)
    parser.add_argument("--text-file", help="plain text to use instead of wikitext-2 test")
    parser.add_argument("--skip-first", action="store_true",
                        help="leave the first (BOS / attention-sink) token out of E1 and of the key mean")
    parser.add_argument("--dtype", default="bfloat16", choices=("bfloat16", "float16", "float32"))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--head-chunk", type=int, default=8, help="query heads per logits block (memory)")
    args = parser.parse_args()

    result = run(args)
    args.out.mkdir(parents=True, exist_ok=True)
    stem = args.model.rstrip("/").split("/")[-1] + ("-skipfirst" if args.skip_first else "")
    destination = args.out / f"{stem}.json"
    destination.write_text(json.dumps(result))
    print_summary(result)
    print(f"Saved {destination}")


if __name__ == "__main__":
    main()
