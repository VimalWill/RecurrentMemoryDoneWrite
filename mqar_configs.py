"""MQAR recall sweep for GDN-2, KDN and MesaNet, following BASED Figure 2.

Data, depth, block layout and learning rates match zoology's
experiments/paper_configs/arxiv24_based_figure2/configs.py, except that the test
batch size is written as an integer.

The number of heads H is fixed within a sweep and d_model grows, so the head
size d_k = d_model / H grows with it and each head's state (d_k x d_k) grows.
The KDN kernels accept only d_k in {64, 128}, so each H gives two memory sizes.

Environment: MQAR_MIXERS, MQAR_EPOCHS, MQAR_LRS, MQAR_HEADS, MQAR_HEAD_DIMS
(comma-separated filters), MQAR_CACHE_DIR, WANDB_PROJECT, WANDB_ENTITY.
Key transform: MQAR_CENTER_KEYS=1, then optionally MQAR_TOPR=remove|shrink|damp|suppress
with MQAR_TOPR_RANK (4), MQAR_TOPR_X (2) and MQAR_TOPR_CHUNK (64).
"""
import os
import uuid

import numpy as np
from zoology.config import DataConfig, LoggerConfig, ModelConfig, ModuleConfig, TrainConfig
from zoology.data.multiquery_ar import MQARConfig

VOCAB_SIZE = 8_192
N_LAYERS = 2  # Hybrid alternates by layer: layer 0 is BaseConv, layer 1 is the memory mixer.

HEADS = (1,)  # fixed number of heads; set MQAR_HEADS=2 or 4 for other sweeps
HEAD_DIMS = (64, 128)  # d_k = d_model / H; the only sizes the KDN kernels support
MIXERS = {
    "gdn2": "zoology_mixers.GDN2Mixer",
    "iso_kdn": "zoology_mixers.IsoKDNMixer",
    "diag_kdn": "zoology_mixers.DiagKDNMixer",
    "mesa_net": "zoology_mixers.MesaNetMixer",
}


def _env_list(name, default, cast=str):
    value = os.environ.get(name)
    return [cast(item) for item in value.split(",")] if value else list(default)


def _make_data():
    train = [(64, 100_000, 4), (128, 20_000, 8), (256, 20_000, 16), (256, 20_000, 32), (256, 20_000, 64)]
    test = [(64, 4), (64, 8), (64, 16), (128, 32), (256, 64), (512, 128), (1024, 256)]
    return DataConfig(
        train_configs=[
            MQARConfig(vocab_size=VOCAB_SIZE, input_seq_len=length, num_examples=examples, num_kv_pairs=pairs)
            for length, examples, pairs in train
        ],
        test_configs=[
            MQARConfig(vocab_size=VOCAB_SIZE, input_seq_len=length, num_examples=1_000, num_kv_pairs=pairs)
            for length, pairs in test
        ],
        batch_size=(256, 32),
        **({"cache_dir": os.environ["MQAR_CACHE_DIR"]} if os.environ.get("MQAR_CACHE_DIR") else {}),
    )


def _make_model(mixer_name, heads, head_dim):
    d_model = heads * head_dim
    memory = heads * head_dim * head_dim
    if mixer_name == "mesa_net":
        # MesaNet stores two matrices per head, so half the heads gives the same memory.
        if heads % 2:
            return None
        heads //= 2
    conv = dict(
        name="zoology.mixers.base_conv.BaseConv",
        kwargs={"l_max": 1024, "kernel_size": 3, "implicit_long_conv": True},
    )
    mixer_kwargs = {"num_heads": heads, "head_dim": head_dim}
    center = os.environ.get("MQAR_CENTER_KEYS") == "1"
    suffix = ""
    if center:
        mixer_kwargs["center_keys"] = True
        suffix = "-ck"
    # Top-r arm on top of centering (LinearAttn/key_centering.py): remove (D=0),
    # shrink (D=I/x) or damp (learned D in [1/x, x]).
    top_r = os.environ.get("MQAR_TOPR")
    if top_r:
        if not center:
            raise ValueError("MQAR_TOPR requires MQAR_CENTER_KEYS=1")
        rank = int(os.environ.get("MQAR_TOPR_RANK", 4))
        bound = float(os.environ.get("MQAR_TOPR_X", 2.0))
        chunk = int(os.environ.get("MQAR_TOPR_CHUNK", 64))
        mixer_kwargs.update(top_r_mode=top_r, top_r_rank=rank, top_r_x=bound, top_r_chunk=chunk)
        suffix += f"-{top_r}{rank}" + (f"x{bound:g}" if top_r in ("shrink", "damp") else "")
        # Learned suppression (Eq. 6): starting alpha; the default 0.02 keeps the old run names.
        alpha0 = os.environ.get("MQAR_TOPR_ALPHA0")
        if top_r == "suppress" and alpha0 is not None:
            mixer_kwargs.update(top_r_alpha0=float(alpha0))
            suffix += f"a{float(alpha0):g}"
    mixer = dict(name=MIXERS[mixer_name], kwargs=mixer_kwargs)
    return ModelConfig(
        block_type="TransformerBlock",
        d_model=d_model,
        n_layers=N_LAYERS,
        sequence_mixer=ModuleConfig(name="zoology.mixers.hybrid.Hybrid", kwargs={"configs": [conv, mixer]}),
        state_mixer=ModuleConfig(name="torch.nn.Identity", kwargs={}),
        vocab_size=VOCAB_SIZE,
        max_position_embeddings=0,
        name=f"{mixer_name}-h{heads}-d{head_dim}-m{memory}{suffix}",
    )


sweep_name = f"mqar-recall-{uuid.uuid4().hex[:6]}"
logger = (
    LoggerConfig(project_name=os.environ["WANDB_PROJECT"], entity=os.environ["WANDB_ENTITY"])
    if os.environ.get("WANDB_PROJECT") and os.environ.get("WANDB_ENTITY")
    else LoggerConfig()
)
data = _make_data()

configs = []
for mixer_name in _env_list("MQAR_MIXERS", MIXERS):
    for heads in _env_list("MQAR_HEADS", HEADS, int):
        for head_dim in _env_list("MQAR_HEAD_DIMS", HEAD_DIMS, int):
            model = _make_model(mixer_name, heads, head_dim)
            if model is None:
                continue
            for lr in _env_list("MQAR_LRS", np.logspace(-3, -1.5, 4), float):
                configs.append(
                    TrainConfig(
                        model=model,
                        data=data,
                        learning_rate=float(lr),
                        max_epochs=int(os.environ.get("MQAR_EPOCHS", 32)),
                        logger=logger,
                        slice_keys=["num_kv_pairs"],
                        sweep_id=sweep_name,
                        run_id=f"{model.name}-lr{lr:.1e}",
                    )
                )
