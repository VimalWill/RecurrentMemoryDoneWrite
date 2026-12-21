"""Checks for the LoLCATs GDN-2 hybrid (RecurrentMemory/src/lolcats_gdn2) on tiny random Llamas.

CPU tests use the reference GDN-2 recurrence; the CUDA test compares it with the
Triton kernel. Needs transformers 4.46 (Liger's pin).
"""
import sys
import tempfile
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "RecurrentMemory" / "src"))
from transformers import LlamaConfig, LlamaForCausalLM  # noqa: E402
from transformers.models.llama.modeling_llama import LlamaRMSNorm, apply_rotary_pos_emb, repeat_kv  # noqa: E402

from lolcats_gdn2 import LolcatsGDN2Config, LolcatsGDN2ForCausalLM, gdn2_reference  # noqa: E402
from lolcats_gdn2.modeling import GDN2HybridAttention, l2norm, precondition_keys  # noqa: E402

TINY = dict(vocab_size=97, hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4,
            num_key_value_heads=2, max_position_embeddings=256, rope_theta=500000.0)


def tiny_pair(window=8, **extra):
    torch.manual_seed(0)
    llama = LlamaForCausalLM(LlamaConfig(**TINY, attn_implementation="eager")).eval()
    hybrid = LolcatsGDN2ForCausalLM(LolcatsGDN2Config(**TINY, window_size=window, **extra)).eval()
    missing, unexpected = hybrid.load_state_dict(llama.state_dict(), strict=False)
    return llama, hybrid, missing, unexpected


def classic_gdn(q, k, v, g, beta, scale):
    """Gated DeltaNet as written in its paper: S = a (I - beta k k^T) S + beta k v^T, g = log a [B, T, H]."""
    state = q.new_zeros(q.shape[0], q.shape[2], q.shape[3], v.shape[3])
    outputs = []
    for t in range(q.shape[1]):
        kt, bt = k[:, t], beta[:, t, :, None]
        erased = state - bt[..., None] * kt[..., None] * torch.einsum("bhk,bhkv->bhv", kt, state)[..., None, :]
        state = g[:, t].exp()[..., None, None] * erased + bt[..., None] * kt[..., None] * v[:, t, :, None, :]
        outputs.append(scale * torch.einsum("bhk,bhkv->bhv", q[:, t], state))
    return torch.stack(outputs, 1)


def classic_gla(q, k, v, g):
    """GLA: S = Diag(exp g) S + k v^T, o = q^T S, g [B, T, H, K]."""
    state = q.new_zeros(q.shape[0], q.shape[2], q.shape[3], v.shape[3])
    outputs = []
    for t in range(q.shape[1]):
        state = g[:, t].exp()[..., None] * state + k[:, t, ..., None] * v[:, t, :, None, :]
        outputs.append(torch.einsum("bhk,bhkv->bhv", q[:, t], state))
    return torch.stack(outputs, 1)


def classic_branch(kind, layer, hidden, q, k, v):
    """The linear branch from its paper's formula, q, k, v [B, T, H, D] without RoPE."""
    gates = layer.gates(hidden)
    if kind == "gla":
        return classic_gla(q.softmax(-1), k.softmax(-1), v, *gates)
    if kind == "gdn":
        return classic_gdn(l2norm(q), l2norm(k), v, *gates, q.shape[-1] ** -0.5)
    return gdn2_reference(l2norm(q), l2norm(k), v, *gates, q.shape[-1] ** -0.5)


class ReferenceRecurrence(unittest.TestCase):
    def test_no_decay_no_erase_is_linear_attention(self):
        torch.manual_seed(1)
        q, k = l2norm(torch.randn(2, 9, 3, 4)), l2norm(torch.randn(2, 9, 3, 4))
        v = torch.randn(2, 9, 3, 5)
        zeros = torch.zeros_like(q)
        out = gdn2_reference(q, k, v, zeros, zeros, torch.ones_like(v), 0.5)
        scores = torch.einsum("bihd,bjhd->bhij", q, k).tril()
        expected = 0.5 * torch.einsum("bhij,bjhv->bihv", scores, v)
        torch.testing.assert_close(out, expected)

    def test_full_erase_stores_last_value_for_repeated_key(self):
        k = l2norm(torch.ones(1, 3, 1, 4))
        v = torch.tensor([1.0, 5.0, -2.0]).view(1, 3, 1, 1).expand(1, 3, 1, 2).contiguous()
        out = gdn2_reference(k, k, v, torch.zeros_like(k), torch.ones_like(k), torch.ones_like(v), 1.0)
        torch.testing.assert_close(out[0, :, 0, 0], torch.tensor([1.0, 5.0, -2.0]), atol=1e-5, rtol=0)


class HybridModel(unittest.TestCase):
    def test_only_gdn2_parameters_are_new(self):
        _, _, missing, unexpected = tiny_pair()
        self.assertEqual(unexpected, [])
        self.assertTrue(missing and all(".gdn2_" in name for name in missing), missing)

    def test_softmax_only_full_window_reproduces_llama(self):
        llama, hybrid, _, _ = tiny_pair(window=64)
        for module in hybrid.modules():
            if isinstance(module, GDN2HybridAttention):
                module.gdn2_mix.data.fill_(100.0)  # sigmoid -> 1: window softmax only
        ids = torch.randint(0, 97, (2, 20))
        with torch.no_grad():
            torch.testing.assert_close(hybrid(ids).logits, llama(ids).logits, atol=1e-4, rtol=1e-4)

    def test_stage1_targets_are_llama_attention_and_shapes_match(self):
        llama, hybrid, _, _ = tiny_pair()
        ids = torch.randint(0, 97, (1, 16))
        captured = []
        handle = llama.model.layers[0].self_attn.o_proj.register_forward_pre_hook(
            lambda module, inputs: captured.append(inputs[0]))
        with torch.no_grad():
            llama(ids)
            attentions = hybrid(ids, output_attentions=True).attentions
        handle.remove()
        y_true, y_pred = attentions[0]
        self.assertEqual(y_true.shape, y_pred.shape)
        torch.testing.assert_close(y_true.transpose(1, 2).reshape(1, 16, -1), captured[0], atol=1e-5, rtol=1e-5)

    def test_stage1_passes_teacher_output_forward(self):
        """As in LoLCATs: with output_attentions=True every layer's target is the teacher's own
        attention output (not one computed on the hybrid's drifted hidden states), and the
        model's output is the teacher's."""
        for extra in ({}, {"use_sinks": True, "sink_size": 2}):
            llama, hybrid, _, _ = tiny_pair(**extra)
            ids = torch.randint(0, 97, (2, 24))
            captured = []
            handles = [layer.self_attn.o_proj.register_forward_pre_hook(
                lambda module, inputs: captured.append(inputs[0])) for layer in llama.model.layers]
            with torch.no_grad():
                expected = llama(ids).logits
                outputs = hybrid(ids, output_attentions=True)
            for handle in handles:
                handle.remove()
            self.assertEqual(len(outputs.attentions), TINY["num_hidden_layers"])
            for layer, (y_true, _) in enumerate(outputs.attentions):
                torch.testing.assert_close(y_true.transpose(1, 2).reshape(2, 24, -1), captured[layer],
                                           atol=1e-5, rtol=1e-5, msg=f"layer {layer} {extra}")
            torch.testing.assert_close(outputs.logits, expected, atol=1e-4, rtol=1e-4)
            with torch.no_grad():  # without output_attentions the hybrid runs its own attention
                self.assertFalse(torch.allclose(hybrid(ids).logits, expected, atol=1e-4))

    def test_stage1_loss_trains_every_gdn2_parameter_and_nothing_else(self):
        _, hybrid, _, _ = tiny_pair()
        hybrid.train()
        for name, parameter in hybrid.named_parameters():
            parameter.requires_grad = ".gdn2_" in name
        attentions = hybrid(torch.randint(0, 97, (2, 24)), output_attentions=True).attentions
        loss = sum(torch.nn.functional.mse_loss(true, pred) for true, pred in attentions)
        loss.backward()
        for name, parameter in hybrid.named_parameters():
            if ".gdn2_" in name:
                self.assertIsNotNone(parameter.grad, name)
                self.assertTrue(torch.isfinite(parameter.grad).all(), name)
                self.assertGreater(parameter.grad.abs().sum().item(), 0, name)
            else:
                self.assertIsNone(parameter.grad, name)

    def test_causal(self):
        _, hybrid, _, _ = tiny_pair()
        ids = torch.randint(0, 97, (1, 20))
        changed = ids.clone()
        changed[:, 12:] = (changed[:, 12:] + 1) % 97
        with torch.no_grad():
            torch.testing.assert_close(hybrid(ids).logits[:, :12], hybrid(changed).logits[:, :12])

    def test_left_padding_matches_unpadded(self):
        _, hybrid, _, _ = tiny_pair()
        ids = torch.randint(1, 97, (1, 14))
        padded = torch.cat([torch.zeros(1, 5, dtype=torch.long), ids], 1)
        mask = torch.cat([torch.zeros(1, 5, dtype=torch.long), torch.ones(1, 14, dtype=torch.long)], 1)
        with torch.no_grad():
            plain = hybrid(ids).logits
            with_pad = hybrid(padded, attention_mask=mask).logits[:, 5:]
        torch.testing.assert_close(with_pad, plain, atol=1e-4, rtol=1e-4)

    def test_save_load_round_trip_and_init_of_missing_parameters(self):
        llama, hybrid, _, _ = tiny_pair()
        with tempfile.TemporaryDirectory() as directory:
            llama.save_pretrained(directory)
            loaded, info = LolcatsGDN2ForCausalLM.from_pretrained(
                directory, config=LolcatsGDN2Config.from_pretrained(directory), output_loading_info=True)
            self.assertTrue(all(".gdn2_" in name for name in info["missing_keys"]))
            for module in loaded.modules():
                if isinstance(module, GDN2HybridAttention):
                    self.assertTrue(torch.isfinite(module.gdn2_A_log).all())
                    self.assertTrue(((module.gdn2_A_log.exp() >= 1 - 1e-4) & (module.gdn2_A_log.exp() <= 16 + 1e-3)).all())
                    torch.testing.assert_close(module.gdn2_mix, torch.zeros_like(module.gdn2_mix))
            loaded.save_pretrained(directory + "/hybrid")
            again = LolcatsGDN2ForCausalLM.from_pretrained(directory + "/hybrid")
        ids = torch.randint(0, 97, (1, 10))
        with torch.no_grad():
            torch.testing.assert_close(again(ids).logits, loaded(ids).logits)

    def test_trained_checkpoint_loads_with_empty_weight_init(self):
        """train_lolcats (device_map=...) and lm-eval load with low_cpu_mem_usage, where accelerate
        re-creates every parameter on the meta device; stage 2 crashed here once (job 3746094)."""
        for kind in ("gdn2", "gdn", "gla"):
            for sinks in (False, True):
                _, hybrid, _, _ = tiny_pair(linear_attn=kind, use_sinks=sinks)
                with tempfile.TemporaryDirectory() as directory:
                    hybrid.save_pretrained(directory)
                    loaded = LolcatsGDN2ForCausalLM.from_pretrained(directory, low_cpu_mem_usage=True)
                for (name, expected), (_, got) in zip(hybrid.named_parameters(), loaded.named_parameters()):
                    torch.testing.assert_close(got, expected, msg=f"{kind} sinks={sinks} {name}")


class SinkLayout(unittest.TestCase):
    """use_sinks=True: the paper's Eq. 14 (arXiv 2607.07706)."""
    SINKS, WINDOW = 3, 4

    def pair(self):
        return tiny_pair(window=self.WINDOW, use_sinks=True, sink_size=self.SINKS)

    def brute_force(self, ablate_sinks=False, ablate_gdn2=False, length=15, kind="gdn2"):
        """(layer output y_pred, Eq. 14 computed token by token), with the eval ablations."""
        _, hybrid, _, _ = tiny_pair(window=self.WINDOW, use_sinks=True, sink_size=self.SINKS,
                                    ablate_sinks=ablate_sinks, ablate_gdn2=ablate_gdn2, linear_attn=kind)
        layer = hybrid.model.layers[0].self_attn
        sinks = 0 if ablate_sinks else self.SINKS  # without sinks they are ordinary GDN-2 tokens
        torch.manual_seed(3)
        hidden = torch.randn(2, length, TINY["hidden_size"])
        positions = torch.arange(length)[None]
        cos, sin = layer.rotary_emb(hidden, positions)
        with torch.no_grad():
            attentions = layer(hidden, position_ids=positions, position_embeddings=(cos, sin),
                               output_attentions=True)[1]
            y_pred = attentions[1]  # [B, H, T, D]
            heads, dim = layer.num_heads, layer.head_dim
            q = layer.q_proj(hidden).view(2, length, heads, dim)
            k = repeat_kv(layer.k_proj(hidden).view(2, length, -1, dim).transpose(1, 2), layer.num_key_value_groups)
            v = repeat_kv(layer.v_proj(hidden).view(2, length, -1, dim).transpose(1, 2), layer.num_key_value_groups)
            q_rope, k_rope = apply_rotary_pos_emb(q.transpose(1, 2), k, cos, sin)
            k_lin, v_lin = k.transpose(1, 2), v.transpose(1, 2)
            expected = torch.zeros_like(y_pred)
            for t in range(length):
                visible = [j for j in range(t + 1) if j < sinks or j > t - self.WINDOW]
                logits = torch.einsum("bhd,bhjd->bhj", q_rope[:, :, t], k_rope[:, :, visible]) * dim ** -0.5
                expected[:, :, t] = torch.einsum("bhj,bhjd->bhd", logits.softmax(-1), v[:, :, visible])
                last = t - self.WINDOW  # state S_{s : t-W}
                if not ablate_gdn2 and last >= sinks:
                    # the state written by tokens sinks..t-W, read by q_t: run the branch over
                    # that span with q_t as the query at its last position
                    span = list(range(sinks, last + 1))
                    read = q[:, span].clone()
                    read[:, -1] = q[:, t]
                    out = classic_branch(kind, layer, hidden[:, span], read, k_lin[:, span], v_lin[:, span])
                    expected[:, :, t] += out[:, -1]
        return y_pred, expected

    def test_layer_matches_brute_force_eq14(self):
        torch.testing.assert_close(*self.brute_force(), atol=1e-5, rtol=1e-4)

    def test_sequences_up_to_the_window_long(self):
        """Shorter than or equal to the window (piqa has 42-token items, W = 56): no GDN-2 read."""
        for length in (1, self.WINDOW - 1, self.WINDOW, self.WINDOW + 1):
            for ablate_sinks in (False, True):
                with self.subTest(length=length, ablate_sinks=ablate_sinks):
                    torch.testing.assert_close(*self.brute_force(ablate_sinks, length=length), atol=1e-5, rtol=1e-4)

    def test_ablations_match_brute_force(self):
        for ablate_sinks in (False, True):
            for ablate_gdn2 in (False, True):
                with self.subTest(ablate_sinks=ablate_sinks, ablate_gdn2=ablate_gdn2):
                    torch.testing.assert_close(*self.brute_force(ablate_sinks, ablate_gdn2), atol=1e-5, rtol=1e-4)

    def test_ablation_flags_load_through_from_pretrained(self):
        """lm-eval passes model_args to from_pretrained; the flags must reach every layer."""
        _, hybrid, _, _ = self.pair()
        ids = torch.randint(0, 97, (1, 20))
        with tempfile.TemporaryDirectory() as directory:
            hybrid.save_pretrained(directory)
            plain = LolcatsGDN2ForCausalLM.from_pretrained(directory)
            ablated = LolcatsGDN2ForCausalLM.from_pretrained(directory, ablate_sinks=True, ablate_gdn2=True)
        self.assertFalse(plain.config.ablate_sinks or plain.config.ablate_gdn2)
        self.assertTrue(ablated.config.ablate_sinks and ablated.config.ablate_gdn2)
        self.assertTrue(all(layer.self_attn.config.ablate_gdn2 for layer in ablated.model.layers))
        with torch.no_grad():
            torch.testing.assert_close(plain(ids).logits, hybrid(ids).logits)
            self.assertFalse(torch.allclose(ablated(ids).logits, hybrid(ids).logits))

    def test_no_mix_parameter_and_every_gdn2_parameter_trains(self):
        _, hybrid, _, _ = self.pair()
        self.assertFalse(any("gdn2_mix" in name for name, _ in hybrid.named_parameters()))
        hybrid.train()
        for name, parameter in hybrid.named_parameters():
            parameter.requires_grad = ".gdn2_" in name
        attentions = hybrid(torch.randint(0, 97, (2, 24)), output_attentions=True).attentions
        sum(torch.nn.functional.mse_loss(true, pred) for true, pred in attentions).backward()
        for name, parameter in hybrid.named_parameters():
            if ".gdn2_" in name:
                self.assertGreater(parameter.grad.abs().sum().item(), 0, name)
            else:
                self.assertIsNone(parameter.grad, name)

    def test_causal(self):
        _, hybrid, _, _ = self.pair()
        ids = torch.randint(0, 97, (1, 20))
        changed = ids.clone()
        changed[:, 12:] = (changed[:, 12:] + 1) % 97
        with torch.no_grad():
            torch.testing.assert_close(hybrid(ids).logits[:, :12], hybrid(changed).logits[:, :12])

    def test_left_padding_keeps_first_real_tokens_as_sinks(self):
        _, hybrid, _, _ = self.pair()
        ids = torch.randint(1, 97, (1, 14))
        padded = torch.cat([torch.zeros(1, 5, dtype=torch.long), ids], 1)
        mask = torch.cat([torch.zeros(1, 5, dtype=torch.long), torch.ones(1, 14, dtype=torch.long)], 1)
        with torch.no_grad():
            torch.testing.assert_close(hybrid(padded, attention_mask=mask).logits[:, 5:], hybrid(ids).logits,
                                       atol=1e-4, rtol=1e-4)

    def test_flag_round_trips_through_save(self):
        _, hybrid, _, _ = self.pair()
        with tempfile.TemporaryDirectory() as directory:
            hybrid.save_pretrained(directory)
            again = LolcatsGDN2ForCausalLM.from_pretrained(directory)
        self.assertTrue(again.config.use_sinks)
        self.assertEqual((again.config.sink_size, again.config.window_size), (self.SINKS, self.WINDOW))
        ids = torch.randint(0, 97, (1, 12))
        with torch.no_grad():
            torch.testing.assert_close(again(ids).logits, hybrid(ids).logits)


class OtherLinearBranches(unittest.TestCase):
    """linear_attn = gdn and gla: same hybrid, different linear branch."""
    KINDS = ("gdn", "gla")

    def test_only_prefixed_parameters_are_new(self):
        for kind in self.KINDS:
            with self.subTest(kind=kind):
                _, hybrid, missing, unexpected = tiny_pair(linear_attn=kind)
                self.assertEqual(unexpected, [])
                self.assertTrue(missing and all(f".{kind}_" in name for name in missing), missing)
                self.assertFalse(any(".gdn2_" in name for name, _ in hybrid.named_parameters()))

    def test_branch_matches_paper_recurrence(self):
        for kind in self.KINDS:
            with self.subTest(kind=kind):
                _, hybrid, _, _ = tiny_pair(linear_attn=kind)
                layer = hybrid.model.layers[0].self_attn
                torch.manual_seed(4)
                hidden = torch.randn(2, 11, TINY["hidden_size"])
                q, k, v = (torch.randn(2, 11, layer.num_heads, layer.head_dim) for _ in range(3))
                with torch.no_grad():
                    out = layer.linear_attention(hidden, q, k, v, torch.ones(2, 11, dtype=torch.bool))
                    torch.testing.assert_close(out, classic_branch(kind, layer, hidden, q, k, v), atol=1e-5, rtol=1e-4)

    def test_sink_layout_matches_brute_force_eq14(self):
        sinks = SinkLayout()
        for kind in self.KINDS:
            for ablate_sinks in (False, True):
                with self.subTest(kind=kind, ablate_sinks=ablate_sinks):
                    torch.testing.assert_close(*sinks.brute_force(ablate_sinks, kind=kind), atol=1e-5, rtol=1e-4)

    def test_stage1_trains_every_new_parameter_and_nothing_else(self):
        for kind in self.KINDS:
            for use_sinks in (False, True):
                with self.subTest(kind=kind, use_sinks=use_sinks):
                    _, hybrid, _, _ = tiny_pair(linear_attn=kind, use_sinks=use_sinks, sink_size=2, window=4)
                    hybrid.train()
                    for name, parameter in hybrid.named_parameters():
                        parameter.requires_grad = f".{kind}_" in name
                    attentions = hybrid(torch.randint(0, 97, (2, 24)), output_attentions=True).attentions
                    sum(torch.nn.functional.mse_loss(true, pred) for true, pred in attentions).backward()
                    for name, parameter in hybrid.named_parameters():
                        if f".{kind}_" in name:
                            self.assertTrue(torch.isfinite(parameter.grad).all(), name)
                            self.assertGreater(parameter.grad.abs().sum().item(), 0, name)
                        else:
                            self.assertIsNone(parameter.grad, name)

    def test_causal_and_left_padding(self):
        for kind in self.KINDS:
            for use_sinks in (False, True):
                with self.subTest(kind=kind, use_sinks=use_sinks):
                    _, hybrid, _, _ = tiny_pair(linear_attn=kind, use_sinks=use_sinks, sink_size=2, window=4)
                    ids = torch.randint(1, 97, (1, 20))
                    changed = ids.clone()
                    changed[:, 12:] = (changed[:, 12:] + 1) % 97
                    padded = torch.cat([torch.zeros(1, 5, dtype=torch.long), ids], 1)
                    mask = torch.cat([torch.zeros(1, 5, dtype=torch.long), torch.ones(1, 20, dtype=torch.long)], 1)
                    with torch.no_grad():
                        plain = hybrid(ids).logits
                        torch.testing.assert_close(hybrid(changed).logits[:, :12], plain[:, :12])
                        torch.testing.assert_close(hybrid(padded, attention_mask=mask).logits[:, 5:], plain,
                                                   atol=1e-4, rtol=1e-4)

    def test_kind_round_trips_through_save_and_init(self):
        for kind in self.KINDS:
            with self.subTest(kind=kind):
                llama, hybrid, _, _ = tiny_pair(linear_attn=kind)
                with tempfile.TemporaryDirectory() as directory:
                    llama.save_pretrained(directory)
                    config = LolcatsGDN2Config.from_pretrained(directory, linear_attn=kind)
                    loaded, info = LolcatsGDN2ForCausalLM.from_pretrained(directory, config=config,
                                                                          output_loading_info=True)
                    self.assertTrue(all(f".{kind}_" in name for name in info["missing_keys"]))
                    loaded.save_pretrained(directory + "/hybrid")
                    again = LolcatsGDN2ForCausalLM.from_pretrained(directory + "/hybrid")
                self.assertEqual(again.config.linear_attn, kind)
                ids = torch.randint(0, 97, (1, 10))
                with torch.no_grad():
                    torch.testing.assert_close(again(ids).logits, loaded(ids).logits)

    def test_unknown_kind_is_rejected(self):
        with self.assertRaises(ValueError):
            LolcatsGDN2Config(**TINY, linear_attn="mamba")


class Qwen3QKNorm(unittest.TestCase):
    """qk_norm=True: Qwen3 = Llama + RMSNorm over each head of q and k before RoPE."""

    @staticmethod
    def qwen3_pair(**extra):
        """A tiny Llama turned into a Qwen3 by wrapping q_proj/k_proj with per-head norms, and the hybrid."""
        torch.manual_seed(0)
        llama = LlamaForCausalLM(LlamaConfig(**TINY, attn_implementation="eager")).eval()
        dim = TINY["hidden_size"] // TINY["num_attention_heads"]
        norms = {}
        for index, layer in enumerate(llama.model.layers):
            attention = layer.self_attn
            for name in ("q", "k"):
                norm = LlamaRMSNorm(dim, eps=llama.config.rms_norm_eps)
                norm.weight.data = 1 + 0.5 * torch.randn(dim)  # not ones, so a missing norm shows
                norms[f"model.layers.{index}.self_attn.{name}_norm.weight"] = norm.weight.data.clone()
                projection = getattr(attention, f"{name}_proj")
                setattr(attention, f"{name}_proj", torch.nn.Sequential(
                    projection, torch.nn.Unflatten(-1, (-1, dim)), norm, torch.nn.Flatten(-2)))
        state = {name.replace("_proj.0.", "_proj."): value for name, value in llama.state_dict().items()
                 if "_proj.2." not in name}
        state.update(norms)
        hybrid = LolcatsGDN2ForCausalLM(LolcatsGDN2Config(**TINY, qk_norm=True, **extra)).eval()
        missing, unexpected = hybrid.load_state_dict(state, strict=False)
        return llama, hybrid, state, missing, unexpected

    def test_norm_weights_load_and_only_branch_parameters_are_new(self):
        _, _, _, missing, unexpected = self.qwen3_pair()
        self.assertEqual(unexpected, [])
        self.assertTrue(missing and all(".gdn2_" in name for name in missing), missing)

    def test_without_qk_norm_the_norm_weights_are_unexpected(self):
        _, _, state, _, _ = self.qwen3_pair()
        plain = LolcatsGDN2ForCausalLM(LolcatsGDN2Config(**TINY))
        _, unexpected = plain.load_state_dict(state, strict=False)
        self.assertTrue(unexpected and all("_norm." in name for name in unexpected))

    def test_softmax_only_reproduces_qwen3_and_stage1_targets(self):
        qwen3, hybrid, _, _, _ = self.qwen3_pair(window_size=64)
        for module in hybrid.modules():
            if isinstance(module, GDN2HybridAttention):
                module.gdn2_mix.data.fill_(100.0)
        ids = torch.randint(0, 97, (2, 20))
        captured = []
        handles = [layer.self_attn.o_proj.register_forward_pre_hook(
            lambda module, inputs: captured.append(inputs[0])) for layer in qwen3.model.layers]
        with torch.no_grad():
            expected = qwen3(ids).logits
            torch.testing.assert_close(hybrid(ids).logits, expected, atol=1e-4, rtol=1e-4)
            attentions = hybrid(ids, output_attentions=True).attentions
        for handle in handles:
            handle.remove()
        self.assertEqual(len(captured), len(attentions))
        for (y_true, _), target in zip(attentions, captured):
            torch.testing.assert_close(y_true.transpose(1, 2).reshape(2, 20, -1), target, atol=1e-5, rtol=1e-5)

    def test_every_branch_and_layout_trains_only_its_parameters(self):
        for kind in ("gdn2", "gdn", "gla"):
            for use_sinks in (False, True):
                with self.subTest(kind=kind, use_sinks=use_sinks):
                    _, hybrid, _, _, _ = self.qwen3_pair(linear_attn=kind, use_sinks=use_sinks, sink_size=2, window_size=4)
                    hybrid.train()
                    for name, parameter in hybrid.named_parameters():
                        parameter.requires_grad = f".{kind}_" in name
                    attentions = hybrid(torch.randint(0, 97, (2, 24)), output_attentions=True).attentions
                    sum(torch.nn.functional.mse_loss(true, pred) for true, pred in attentions).backward()
                    for name, parameter in hybrid.named_parameters():
                        if f".{kind}_" in name:
                            self.assertGreater(parameter.grad.abs().sum().item(), 0, name)
                        else:
                            self.assertIsNone(parameter.grad, name)


class KeyPreconditioning(unittest.TestCase):
    """key_precond=True: k_hat ∝ (I - U_r diag(alpha) U_r^T)(k - k*), fed to the delta rule."""

    @staticmethod
    def per_token(k, written, alpha, chunk):
        """The definition, one token at a time: mean of earlier written unit keys; U_r from the
        centered covariance of the written keys in completed chunks before this token's chunk."""
        batch, length, heads, dim = k.shape
        unit = l2norm(k.double())
        expected = k.double().clone()
        for b in range(batch):
            order = [t for t in range(length) if written[b, t]]
            for position, t in enumerate(order):
                earlier = unit[b, order[:position]]  # [n, H, K]
                centered = unit[b, t] - (earlier.mean(0) if position else 0)
                done = order[:(position // chunk) * chunk]  # tokens of completed earlier chunks
                for h in range(heads):
                    d = centered[h]
                    if len(done) >= 2 and alpha.shape[-1]:
                        x = unit[b, done, h]
                        covariance = (x.T @ x) / len(done) - torch.outer(x.mean(0), x.mean(0))
                        values, vectors = torch.linalg.eigh(covariance)
                        values, vectors = values.flip(0), vectors.flip(1)
                        for j in range(alpha.shape[-1]):
                            if values[j] > max(values[0].item(), 1e-12) * 1e-6:
                                u = vectors[:, j]
                                d = d - alpha[h, j] * u * (u @ centered[h])
                    expected[b, t, h] = d / torch.sqrt((d * d).sum() + 1e-6)
        return expected

    def test_batched_matches_per_token_definition(self):
        torch.manual_seed(6)
        k = torch.randn(2, 37, 3, 8) + 0.8  # shared mean, so centering matters
        written = torch.rand(2, 37) > 0.2  # gaps play padding and sinks
        written[1, :5] = False
        alpha = torch.rand(3, 2)
        for chunk in (4, 7, 64):
            with self.subTest(chunk=chunk):
                out = precondition_keys(k, written, alpha, chunk)
                expected = self.per_token(k, written, alpha, chunk).float()
                torch.testing.assert_close(out[written], expected[written], atol=1e-4, rtol=1e-4)
                torch.testing.assert_close(out[~written], k[~written])  # untouched, zeroed later

    def test_subspace_iteration_matches_eigh_above_32_dims(self):
        from lolcats_gdn2.modeling import top_eigenvectors
        torch.manual_seed(8)
        rotation = torch.linalg.qr(torch.randn(6, 64, 64))[0]
        x = (torch.randn(6, 300, 64) * torch.arange(1, 65.0) ** -1.0) @ rotation.mT
        covariance = (x.mT @ x / 300).view(2, 3, 64, 64)
        values, vectors = top_eigenvectors(covariance, 4)
        exact_values, exact = torch.linalg.eigh(covariance.double())
        exact_values, exact = exact_values.flip(-1)[..., :4].float(), exact.flip(-1)[..., :4].float()
        self.assertEqual(vectors.shape, (2, 3, 64, 4))
        torch.testing.assert_close(values, exact_values, atol=1e-6, rtol=1e-4)
        torch.testing.assert_close(vectors @ vectors.mT, exact @ exact.mT, atol=1e-4, rtol=0)

    def test_rank_zero_is_centering_only_and_first_chunk_is_not_projected(self):
        torch.manual_seed(7)
        k = torch.randn(1, 10, 2, 8) + 1.0
        written = torch.ones(1, 10, dtype=torch.bool)
        unit = l2norm(k)
        mean = torch.cat([torch.zeros(1, 1, 2, 8), unit.cumsum(1)[:, :-1] / torch.arange(1, 10)[None, :, None, None]], 1)
        centered_only = l2norm(unit - mean)
        torch.testing.assert_close(precondition_keys(k, written, torch.zeros(2, 0), 4), centered_only,
                                   atol=1e-5, rtol=1e-5)
        with_basis = precondition_keys(k, written, torch.full((2, 2), 0.5), 4)
        torch.testing.assert_close(with_basis[:, :4], centered_only[:, :4], atol=1e-5, rtol=1e-5)
        self.assertFalse(torch.allclose(with_basis[:, 4:], centered_only[:, 4:], atol=1e-3))

    def test_alpha_starts_at_half_and_trains_in_stage1(self):
        for kind in ("gdn2", "gdn"):
            for use_sinks in (False, True):
                with self.subTest(kind=kind, use_sinks=use_sinks):
                    _, hybrid, _, _ = tiny_pair(linear_attn=kind, use_sinks=use_sinks, sink_size=2, window=4,
                                                key_precond=True, key_precond_chunk=4)
                    logits = [m.new("precond_logit") for m in hybrid.modules() if isinstance(m, GDN2HybridAttention)]
                    self.assertTrue(logits and all(torch.equal(x, torch.zeros_like(x)) for x in logits))
                    hybrid.train()
                    for name, parameter in hybrid.named_parameters():
                        parameter.requires_grad = f".{kind}_" in name
                    attentions = hybrid(torch.randint(0, 97, (2, 24)), output_attentions=True).attentions
                    sum(torch.nn.functional.mse_loss(true, pred) for true, pred in attentions).backward()
                    for name, parameter in hybrid.named_parameters():
                        if f".{kind}_" in name:
                            self.assertTrue(torch.isfinite(parameter.grad).all(), name)
                            self.assertGreater(parameter.grad.abs().sum().item(), 0, name)
                        else:
                            self.assertIsNone(parameter.grad, name)

    def test_causal_and_left_padding(self):
        for use_sinks in (False, True):
            with self.subTest(use_sinks=use_sinks):
                _, hybrid, _, _ = tiny_pair(use_sinks=use_sinks, sink_size=2, window=4,
                                            key_precond=True, key_precond_chunk=4)
                ids = torch.randint(1, 97, (1, 20))
                changed = ids.clone()
                changed[:, 12:] = (changed[:, 12:] + 1) % 97
                padded = torch.cat([torch.zeros(1, 5, dtype=torch.long), ids], 1)
                mask = torch.cat([torch.zeros(1, 5, dtype=torch.long), torch.ones(1, 20, dtype=torch.long)], 1)
                with torch.no_grad():
                    plain = hybrid(ids).logits
                    torch.testing.assert_close(hybrid(changed).logits[:, :12], plain[:, :12])
                    torch.testing.assert_close(hybrid(padded, attention_mask=mask).logits[:, 5:], plain,
                                               atol=1e-4, rtol=1e-4)

    def test_flags_round_trip_and_gla_is_rejected(self):
        _, hybrid, _, _ = tiny_pair(key_precond=True, key_precond_rank=1, key_precond_chunk=4)
        ids = torch.randint(0, 97, (1, 16))
        with tempfile.TemporaryDirectory() as directory:
            hybrid.save_pretrained(directory)
            again = LolcatsGDN2ForCausalLM.from_pretrained(directory)
        self.assertEqual((again.config.key_precond, again.config.key_precond_rank, again.config.key_precond_chunk),
                         (True, 1, 4))
        with torch.no_grad():
            torch.testing.assert_close(again(ids).logits, hybrid(ids).logits)
        with self.assertRaises(ValueError):
            LolcatsGDN2Config(**TINY, linear_attn="gla", key_precond=True)


class GatedWindow(unittest.TestCase):
    """swa_gate=True: y = sigmoid(W x + c) * window softmax + memory read of S_{: t-W}; no sinks, no mix."""
    WINDOW = 4

    def brute_force(self, kind, length=15, ablate_gdn2=False):
        _, hybrid, _, _ = tiny_pair(window=self.WINDOW, swa_gate=True, linear_attn=kind, ablate_gdn2=ablate_gdn2)
        layer = hybrid.model.layers[0].self_attn
        torch.manual_seed(9)
        with torch.no_grad():  # a gate that varies per token and head
            layer.new("swa_gate").weight.normal_(std=0.3)
        hidden = torch.randn(2, length, TINY["hidden_size"])
        positions = torch.arange(length)[None]
        cos, sin = layer.rotary_emb(hidden, positions)
        with torch.no_grad():
            y_pred = layer(hidden, position_ids=positions, position_embeddings=(cos, sin), output_attentions=True)[1][1]
            heads, dim = layer.num_heads, layer.head_dim
            q = layer.q_proj(hidden).view(2, length, heads, dim)
            k = repeat_kv(layer.k_proj(hidden).view(2, length, -1, dim).transpose(1, 2), layer.num_key_value_groups)
            v = repeat_kv(layer.v_proj(hidden).view(2, length, -1, dim).transpose(1, 2), layer.num_key_value_groups)
            q_rope, k_rope = apply_rotary_pos_emb(q.transpose(1, 2), k, cos, sin)
            gate = torch.sigmoid(hidden @ layer.new("swa_gate").weight.T + layer.new("swa_gate").bias)  # [B, T, H]
            expected = torch.zeros_like(y_pred)
            for t in range(length):
                visible = list(range(max(0, t - self.WINDOW + 1), t + 1))
                logits = torch.einsum("bhd,bhjd->bhj", q_rope[:, :, t], k_rope[:, :, visible]) * dim ** -0.5
                expected[:, :, t] = gate[:, t, :, None] * torch.einsum("bhj,bhjd->bhd", logits.softmax(-1), v[:, :, visible])
                last = t - self.WINDOW
                if not ablate_gdn2 and last >= 0:
                    span = list(range(0, last + 1))
                    read = q[:, span].clone()
                    read[:, -1] = q[:, t]
                    out = classic_branch(kind, layer, hidden[:, span], read, k.transpose(1, 2)[:, span],
                                         v.transpose(1, 2)[:, span])
                    expected[:, :, t] += out[:, -1]
        return y_pred, expected

    def test_matches_brute_force(self):
        for kind in ("gdn2", "gdn", "gla"):
            for ablate_gdn2 in (False, True):
                with self.subTest(kind=kind, ablate_gdn2=ablate_gdn2):
                    torch.testing.assert_close(*self.brute_force(kind, ablate_gdn2=ablate_gdn2), atol=1e-5, rtol=1e-4)

    def test_fresh_model_keeps_new_parameter_initialization(self):
        """Llama's init (normal 0.02, zero bias) must not overwrite the new projections."""
        hybrid = LolcatsGDN2ForCausalLM(LolcatsGDN2Config(**TINY, swa_gate=True, key_precond=True))
        for layer in hybrid.model.layers:
            attention = layer.self_attn
            torch.testing.assert_close(attention.new("swa_gate").bias, torch.full((TINY["num_attention_heads"],), 3.0))
            self.assertEqual(attention.new("swa_gate").weight.abs().max().item(), 0.0)
            torch.testing.assert_close(attention.new("precond_logit"), torch.zeros_like(attention.new("precond_logit")))
            first = attention.new("f_proj")[0].weight  # xavier, gain 2^-2.5: bound = gain * sqrt(6 / (fan_in + fan_out))
            bound = 2 ** -2.5 * (6 / sum(first.shape)) ** 0.5
            self.assertLessEqual(first.abs().max().item(), bound + 1e-6)
            self.assertGreater(first.abs().max().item(), 0.5 * bound)

    def test_gate_starts_at_init_and_there_is_no_mix(self):
        _, hybrid, _, _ = tiny_pair(swa_gate=True)
        self.assertFalse(any("_mix" in name for name, _ in hybrid.named_parameters()))
        layer = hybrid.model.layers[0].self_attn
        gate = layer.new("swa_gate")(torch.randn(2, 5, TINY["hidden_size"])).sigmoid()
        torch.testing.assert_close(gate, torch.full_like(gate, torch.sigmoid(torch.tensor(3.0)).item()))

    def test_gate_and_preconditioned_memory_train_in_stage1(self):
        for kind in ("gdn2", "gdn"):
            with self.subTest(kind=kind):
                _, hybrid, _, _ = tiny_pair(linear_attn=kind, swa_gate=True, window=4, key_precond=True,
                                            key_precond_chunk=4)
                hybrid.train()
                for name, parameter in hybrid.named_parameters():
                    parameter.requires_grad = f".{kind}_" in name
                attentions = hybrid(torch.randint(0, 97, (2, 24)), output_attentions=True).attentions
                sum(torch.nn.functional.mse_loss(true, pred) for true, pred in attentions).backward()
                names = [name for name, _ in hybrid.named_parameters()]
                self.assertTrue(any("swa_gate" in name for name in names) and any("precond_logit" in name for name in names))
                for name, parameter in hybrid.named_parameters():
                    if f".{kind}_" in name:
                        self.assertTrue(torch.isfinite(parameter.grad).all(), name)
                        self.assertGreater(parameter.grad.abs().sum().item(), 0, name)
                    else:
                        self.assertIsNone(parameter.grad, name)

    def test_causal_left_padding_and_round_trip(self):
        _, hybrid, _, _ = tiny_pair(swa_gate=True, window=4, key_precond=True, key_precond_chunk=4)
        with torch.no_grad():
            for layer in hybrid.model.layers:
                layer.self_attn.new("swa_gate").weight.normal_(std=0.3)
        ids = torch.randint(1, 97, (1, 20))
        changed = ids.clone()
        changed[:, 12:] = (changed[:, 12:] + 1) % 97
        padded = torch.cat([torch.zeros(1, 5, dtype=torch.long), ids], 1)
        mask = torch.cat([torch.zeros(1, 5, dtype=torch.long), torch.ones(1, 20, dtype=torch.long)], 1)
        with torch.no_grad(), tempfile.TemporaryDirectory() as directory:
            plain = hybrid(ids).logits
            torch.testing.assert_close(hybrid(changed).logits[:, :12], plain[:, :12])
            torch.testing.assert_close(hybrid(padded, attention_mask=mask).logits[:, 5:], plain, atol=1e-4, rtol=1e-4)
            hybrid.save_pretrained(directory)
            again = LolcatsGDN2ForCausalLM.from_pretrained(directory)
            self.assertTrue(again.config.swa_gate)
            torch.testing.assert_close(again(ids).logits, plain)


class SinkAndBlend(unittest.TestCase):
    """attn_sink=True: a learned logit in the window softmax's denominator. blend_gate=True:
    y = g * memory read of S_{: t} + (1 - g) * window, g = sigmoid(W x + c) headwise; no mix."""
    WINDOW = 4

    def brute_force(self, kind, attn_sink=True, ablate_gdn2=False, length=13):
        _, hybrid, _, _ = tiny_pair(window=self.WINDOW, linear_attn=kind, attn_sink=attn_sink, blend_gate=True,
                                    ablate_gdn2=ablate_gdn2)
        layer = hybrid.model.layers[0].self_attn
        torch.manual_seed(11)
        with torch.no_grad():
            layer.new("blend_gate").weight.normal_(std=0.3)
            if attn_sink:
                layer.new("attn_sink").copy_(torch.tensor([-2.0, 0.0, 1.0, 3.0]))
        hidden = torch.randn(2, length, TINY["hidden_size"])
        positions = torch.arange(length)[None]
        cos, sin = layer.rotary_emb(hidden, positions)
        with torch.no_grad():
            y_pred = layer(hidden, position_ids=positions, position_embeddings=(cos, sin), output_attentions=True)[1][1]
            heads, dim = layer.num_heads, layer.head_dim
            q = layer.q_proj(hidden).view(2, length, heads, dim)
            k = repeat_kv(layer.k_proj(hidden).view(2, length, -1, dim).transpose(1, 2), layer.num_key_value_groups)
            v = repeat_kv(layer.v_proj(hidden).view(2, length, -1, dim).transpose(1, 2), layer.num_key_value_groups)
            q_rope, k_rope = apply_rotary_pos_emb(q.transpose(1, 2), k, cos, sin)
            gate = torch.sigmoid(hidden @ layer.new("blend_gate").weight.T + layer.new("blend_gate").bias)
            memory = classic_branch(kind, layer, hidden, q, k.transpose(1, 2), v.transpose(1, 2))
            expected = torch.zeros_like(y_pred)
            for t in range(length):
                visible = list(range(max(0, t - self.WINDOW + 1), t + 1))
                scores = torch.einsum("bhd,bhjd->bhj", q_rope[:, :, t], k_rope[:, :, visible]).mul(dim ** -0.5).exp()
                denominator = scores.sum(-1, keepdim=True)
                if attn_sink:
                    denominator = denominator + layer.new("attn_sink").exp()[None, :, None]
                window = torch.einsum("bhj,bhjd->bhd", scores / denominator, v[:, :, visible])
                read = torch.zeros_like(window) if ablate_gdn2 else memory[:, t]
                expected[:, :, t] = gate[:, t, :, None] * read + (1 - gate[:, t, :, None]) * window
        return y_pred, expected

    def test_matches_brute_force(self):
        for kind in ("gdn2", "gdn", "gla"):
            for attn_sink in (True, False):
                with self.subTest(kind=kind, attn_sink=attn_sink):
                    torch.testing.assert_close(*self.brute_force(kind, attn_sink), atol=1e-5, rtol=1e-4)
        torch.testing.assert_close(*self.brute_force("gdn2", ablate_gdn2=True), atol=1e-5, rtol=1e-4)

    def test_sink_lowers_the_window_weights_and_works_with_token_sinks(self):
        from lolcats_gdn2.modeling import softmax_attention
        torch.manual_seed(12)
        q, k, v = (torch.randn(1, 2, 6, 4) for _ in range(3))
        plain = softmax_attention(q, k, torch.eye(6).expand(1, 2, 6, 6), None)
        sunk = softmax_attention(q, k, torch.eye(6).expand(1, 2, 6, 6), None, sink=torch.tensor([0.0, -50.0]))
        torch.testing.assert_close(plain.sum(-1), torch.ones(1, 2, 6))
        self.assertTrue((sunk[:, 0].sum(-1) < 1 - 1e-3).all())
        torch.testing.assert_close(sunk[:, 1], plain[:, 1])
        _, hybrid, _, _ = tiny_pair(window=4, use_sinks=True, sink_size=2, attn_sink=True)
        names = [name for name, _ in hybrid.named_parameters()]
        self.assertTrue(any("attn_sink" in name for name in names) and not any("_mix" in name for name in names))
        self.assertTrue(torch.isfinite(hybrid(torch.randint(0, 97, (1, 12))).logits).all())

    def test_initialization_and_no_mix(self):
        hybrid = LolcatsGDN2ForCausalLM(LolcatsGDN2Config(**TINY, attn_sink=True, blend_gate=True))
        self.assertFalse(any("_mix" in name for name, _ in hybrid.named_parameters()))
        layer = hybrid.model.layers[0].self_attn
        torch.testing.assert_close(layer.new("attn_sink"), torch.zeros(TINY["num_attention_heads"]))
        self.assertEqual(layer.new("blend_gate").weight.abs().max().item(), 0.0)
        gate = layer.new("blend_gate")(torch.randn(2, 5, TINY["hidden_size"])).sigmoid()
        torch.testing.assert_close(gate, torch.full_like(gate, 0.5))
        with self.assertRaises(ValueError):
            LolcatsGDN2Config(**TINY, blend_gate=True, swa_gate=True)
        with self.assertRaises(ValueError):
            LolcatsGDN2Config(**TINY, blend_gate=True, use_sinks=True)

    def test_sink_and_gate_train_in_stage1(self):
        for kind in ("gdn2", "gdn", "gla"):
            with self.subTest(kind=kind):
                _, hybrid, _, _ = tiny_pair(linear_attn=kind, window=4, attn_sink=True, blend_gate=True)
                hybrid.train()
                for name, parameter in hybrid.named_parameters():
                    parameter.requires_grad = f".{kind}_" in name
                attentions = hybrid(torch.randint(0, 97, (2, 16)), output_attentions=True).attentions
                sum(torch.nn.functional.mse_loss(true, pred) for true, pred in attentions).backward()
                names = [name for name, _ in hybrid.named_parameters()]
                self.assertTrue(any("attn_sink" in name for name in names) and any("blend_gate" in name for name in names))
                for name, parameter in hybrid.named_parameters():
                    if f".{kind}_" in name:
                        self.assertTrue(torch.isfinite(parameter.grad).all(), name)
                        self.assertGreater(parameter.grad.abs().sum().item(), 0, name)
                    else:
                        self.assertIsNone(parameter.grad, name)

    def test_causal_left_padding_and_round_trip(self):
        _, hybrid, _, _ = tiny_pair(window=4, attn_sink=True, blend_gate=True)
        with torch.no_grad():
            for layer in hybrid.model.layers:
                layer.self_attn.new("blend_gate").weight.normal_(std=0.3)
                layer.self_attn.new("attn_sink").normal_()
        ids = torch.randint(1, 97, (1, 20))
        changed = ids.clone()
        changed[:, 12:] = (changed[:, 12:] + 1) % 97
        padded = torch.cat([torch.zeros(1, 5, dtype=torch.long), ids], 1)
        mask = torch.cat([torch.zeros(1, 5, dtype=torch.long), torch.ones(1, 20, dtype=torch.long)], 1)
        with torch.no_grad(), tempfile.TemporaryDirectory() as directory:
            plain = hybrid(ids).logits
            torch.testing.assert_close(hybrid(changed).logits[:, :12], plain[:, :12])
            torch.testing.assert_close(hybrid(padded, attention_mask=mask).logits[:, 5:], plain, atol=1e-4, rtol=1e-4)
            hybrid.save_pretrained(directory)
            again = LolcatsGDN2ForCausalLM.from_pretrained(directory)
            self.assertTrue(again.config.attn_sink and again.config.blend_gate)
            torch.testing.assert_close(again(ids).logits, plain)


@unittest.skipUnless(torch.cuda.is_available(), "needs CUDA and Triton")
class FusedPreconditioning(unittest.TestCase):
    """fused_kernel.py against precondition_keys' PyTorch path with exact eigh."""

    def test_matches_pytorch_path_with_exact_eigh(self):
        from unittest import mock

        import lolcats_gdn2.modeling as modeling
        from lolcats_gdn2.fused_kernel import precondition_keys_fused

        def exact(covariance, rank, iterations=None):
            values, vectors = torch.linalg.eigh(covariance.double())
            return values.flip(-1)[..., :rank].float(), vectors.flip(-1)[..., :rank].float()

        torch.manual_seed(13)
        for dim, rank, chunk in ((64, 4, 32), (128, 4, 64)):
            with self.subTest(dim=dim):
                rotation = torch.linalg.qr(torch.randn(4, dim, dim))[0]
                k = torch.einsum("bthk,hlk->bthl", torch.randn(2, 300, 4, dim) * torch.arange(1, dim + 1.0) ** -1.0,
                                 rotation).cuda()
                written = torch.rand(2, 300, device="cuda") > 0.1
                written[1, :8] = False
                alpha = torch.rand(4, rank, device="cuda", requires_grad=True)
                fused = precondition_keys_fused(k.transpose(1, 2).contiguous().transpose(1, 2), written, alpha, chunk)
                with mock.patch.object(modeling, "top_eigenvectors", exact):
                    reference = modeling.precondition_keys(k.cpu(), written.cpu(), alpha.detach().cpu(), chunk)
                torch.testing.assert_close(fused.cpu(), reference, atol=1e-4, rtol=1e-4)
                fused.square().sum().backward()
                self.assertTrue(torch.isfinite(alpha.grad).all() and alpha.grad.abs().sum() > 0)


@unittest.skipUnless(torch.cuda.is_available(), "needs CUDA and the GDN-2 Triton kernel")
class KernelParity(unittest.TestCase):
    def test_kernel_matches_reference(self):
        from LinearAttn.gdn2_ops.chunk_gdn2 import chunk_gdn2
        torch.manual_seed(2)
        shape = (2, 200, 4, 128)
        q, k, v = (torch.randn(shape, device="cuda", dtype=torch.bfloat16) for _ in range(3))
        g = -torch.rand(shape, device="cuda") * 0.1
        b, w = (torch.rand(shape, device="cuda", dtype=torch.bfloat16) for _ in range(2))
        kernel, _ = chunk_gdn2(q=q, k=k, v=v, g=g, b=b, w=w, scale=128 ** -0.5,
                               use_qk_l2norm_in_kernel=True, use_gate_in_kernel=False)
        reference = gdn2_reference(l2norm(q.float()), l2norm(k.float()), v, g, b, w, 128 ** -0.5)
        error = (kernel.float() - reference).norm() / reference.norm()
        self.assertLess(error.item(), 2e-2)

    def test_fla_gdn_and_gla_match_their_recurrences(self):
        from lolcats_gdn2.modeling import gdn, gla
        torch.manual_seed(5)
        shape = (2, 200, 4, 128)
        q, k, v = (torch.randn(shape, device="cuda", dtype=torch.bfloat16) for _ in range(3))
        g_head = -torch.rand(shape[:3], device="cuda") * 0.1
        beta = torch.rand(shape[:3], device="cuda", dtype=torch.bfloat16)
        g_channel = -torch.rand(shape, device="cuda") * 0.1
        cases = {
            "gdn": (gdn(q, k, v, g_head, beta),
                    classic_gdn(l2norm(q.float()), l2norm(k.float()), v.float(), g_head, beta.float(), 128 ** -0.5)),
            "gla": (gla(q.float().softmax(-1).to(q.dtype), k.float().softmax(-1).to(k.dtype), v, g_channel),
                    classic_gla(q.float().softmax(-1), k.float().softmax(-1), v.float(), g_channel)),
        }
        for kind, (kernel, reference) in cases.items():
            with self.subTest(kind=kind):
                error = (kernel.float() - reference).norm() / reference.norm()
                self.assertLess(error.item(), 2e-2)


if __name__ == "__main__":
    unittest.main()
