"""LoLCATs linearization of Llama-3-8B or Qwen3-8B: Hedgehog (Liger), GDN-2, GDN or GLA.

  --attn hedgehog  Liger's LoLCATs model: sliding-window softmax + Hedgehog linear attention
  --attn gdn2      RecurrentMemory/src/lolcats_gdn2: sliding-window softmax + GDN-2
  --attn gdn       the same hybrid with Gated DeltaNet (fla's chunk_gated_delta_rule)
  --attn gla       the same hybrid with GLA (fla's chunk_gla)

  stage_1  attention transfer (configs/lolcats_at.yaml): only the new attention
           parameters train (Hedgehog feature maps, or the <attn>_* gates and mix),
           matching each layer's softmax attention output with MSE
  stage_2  LoRA finetune of q/k/v (configs/lolcats_ar.yaml), starting from stage 1

Usage:
  python train_lolcats.py --attn gdn2 --cfg stage_1 --base /path/to/lolcats_base --output-dir /path/to/out
  python train_lolcats.py --attn gdn2 --cfg stage_2 --output-dir /path/to/out
  python train_lolcats.py --model qwen3 --attn gdn2 --sinks --cfg stage_1 --base /path/to/Qwen3-8B --output-dir /path/to/out

Hybrid layout (--attn gdn2, gdn or gla):
  default   softmax over the last 64 tokens, mixed with the linear branch by a learned per-head weight
  --sinks   arXiv 2607.07706, Eq. 14: softmax over the first 8 tokens (sinks) and the
            last 56, plus the linear branch on the tokens between them, summed.
            --sink-size and --window change the 8 and 56.
  --swa-gate  window output scaled by a headwise sigmoid gate of the layer input (starts
            ≈ 0.95), added to the memory, which reads S_{t-W}; no mix. Without --sinks the
            window keeps all 64 tokens. Trained in stage 1, frozen in stage 2 unless --train-gate.
  --attn-sink  a learned logit per head in the window softmax's denominator (a key with a
            zero value; starts at 0), with any layout. Trained in stage 1, frozen in stage 2.
  --blend-gate  y = g * memory + (1 - g) * window with g = sigmoid(W x + c) headwise (starts
            at 0.5) in place of the fixed mix; not with --sinks or --swa-gate. With
            --attn-sink: o = g o_mem + (1 - g) o_swa+sink. Trained in stage 1, frozen in stage 2.
  --train-gate  (stage_2 with --swa-gate) keep training the window gate next to the LoRA, in
            fp32 (at lr 1e-4 most bf16 updates round to nothing). The gate is saved inside the
            LoRA adapter, and the run goes to <config name>-gate/.
  --key-precond   (gdn2, gdn) delta-rule keys k_hat ∝ (I - U_r diag(alpha) U_r^T)(k - k*):
            causally centered, top-r covariance directions suppressed by a learned
            alpha (starts at 0.5). --precond-rank (default 4, as in the MQAR runs; 0 = centering only) and
            --precond-chunk (default 64 written tokens) set r and the chunk size.
Each layout gets its own folder: <output-dir>/<variant>/<config name>/, with variant
e.g. gdn2, gdn2-sink8-w56, gla-sink8-w56, hedgehog. stage_2 starts from
<output-dir>/<variant>/lolcats_at/best unless --base is given; pass the same --attn and
layout flags as in stage 1.
--base holds the base model's weights and tokenizer. For hedgehog its config.json must
be Liger's checkpoints/lolcats_base/config.json; for the hybrids any Llama config works,
or a Qwen3 dense model (e.g. Qwen3-8B) with --model qwen3. Qwen3 runs go to
<output-dir>/qwen3-<variant>/, so they never mix with the Llama runs; --model must match
the base model (checked) and is needed in stage 2 too, to find the stage-1 folder.

This replaces Liger's training/train.py, which loads the model with LolcatsConfig()
defaults (Llama-2 sizes) instead of the checkpoint's config, and caches data in
/root/.cache. Everything else (data, trainers, losses, settings) is Liger's, except
three fixes to its trainer that do not change the optimization:
  - each new best eval saved a full model copy (16 GB for 8B) and never deleted the
    older ones; only the current best is kept, and there are no periodic saves
    (they also overwrote the trainer's best path)
  - every backward ran under torch.autograd.set_detect_anomaly(True), a slow debug mode
  - load_best_model_at_end discarded the loaded model, so the final model was saved
    as "best"; the best-eval checkpoint is now moved to <run>/best
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
LIGER = ROOT / "third_party" / "Liger"
STAGES = {"stage_1": "lolcats_at.yaml", "stage_2": "lolcats_ar.yaml"}
HYBRIDS = ("gdn2", "gdn", "gla")  # linear branches of RecurrentMemory/src/lolcats_gdn2


def load_model(attn: str, base: str, layout: dict | None = None):
    import torch

    if attn in HYBRIDS:
        sys.path.insert(0, str(ROOT / "RecurrentMemory" / "src"))
        from lolcats_gdn2 import LolcatsGDN2Config, LolcatsGDN2ForCausalLM

        model_config = LolcatsGDN2Config.from_pretrained(base)
        trained = json.loads(Path(base, "config.json").read_text()).get("model_type") == "lolcats_gdn2"
        if trained:
            # A stage-1 hybrid: its layout is fixed, and the flags must agree with it.
            saved = {name: getattr(model_config, name) for name in layout}
            ignored = set() if layout["use_sinks"] else {"sink_size"}
            if not layout["key_precond"]:
                ignored |= {"key_precond_rank", "key_precond_chunk"}
            relevant = [name for name in layout if name not in ignored]
            if any(saved[name] != layout[name] for name in relevant):
                raise ValueError(f"{base} was trained with {saved}, but the flags ask for {layout}")
        else:
            for name, value in layout.items():
                setattr(model_config, name, value)
        print(f"hybrid layout: linear_attn={model_config.linear_attn}, use_sinks={model_config.use_sinks}, "
              f"sink_size={model_config.sink_size}, "
              f"window={model_config.window_size}")
        model, info = LolcatsGDN2ForCausalLM.from_pretrained(
            base, config=model_config, torch_dtype=torch.bfloat16,
            device_map="cuda", output_loading_info=True)
        missing = info["missing_keys"]
        unexpected = [name for name in missing if f".{attn}_" not in name]
        if unexpected or info["unexpected_keys"]:
            raise RuntimeError(f"checkpoint does not match the model: missing {unexpected}, "
                               f"unexpected {info['unexpected_keys']}")
        if missing:  # starting from plain Llama: give the new parameters their own initialization
            model.reset_new_parameters()
            print(f"initialized {len(missing)} new {attn} tensors")
        return model

    import lolcats  # noqa: F401  registers Liger's LolcatsConfig with AutoModel
    from transformers import AutoModelForCausalLM

    return AutoModelForCausalLM.from_pretrained(base, torch_dtype=torch.bfloat16, device_map="cuda")


def select_trainable(model, attn: str, config, train_gate: bool = False):
    """Liger's parameter selection; stage 1 trains only the new attention parameters.
    train_gate: stage 2 also trains the window gate, continuing from its stage-1 values."""
    from peft import LoraConfig, TaskType, get_peft_model

    train = config.train
    if config.model.name == "lolcats_at":
        marker = f".{attn}_" if attn in HYBRIDS else "feature_map"
        for name, parameter in model.named_parameters():
            parameter.requires_grad = marker in name
        return model

    for name, parameter in model.named_parameters():
        parameter.requires_grad = bool(
            (train.get("train_qk") and ("self_attn.q_proj" in name or "self_attn.k_proj" in name))
            or (train.get("train_v") and "self_attn.v_proj" in name)
            or (train.get("train_o") and "self_attn.o_proj" in name))
    targets = []
    if train.get("train_qk") and train.get("train_qk_lora"):
        targets += ["self_attn.q_proj", "self_attn.k_proj"]
    if train.get("train_v") and train.get("train_v_lora"):
        targets.append("self_attn.v_proj")
    if train.get("train_o") and train.get("train_o_lora"):
        targets.append("self_attn.o_proj")
    if train_gate and not targets:
        raise ValueError("train_gate needs a LoRA stage: the gate is saved in the adapter")
    if targets:
        # modules_to_save trains a copy of the gate and stores it in the adapter checkpoint,
        # so loading the adapter (lm-eval's peft=) restores the trained gate too.
        gate = f"{attn}_swa_gate"
        model = get_peft_model(model, peft_config=LoraConfig(
            task_type=TaskType.CAUSAL_LM, r=8, target_modules=targets, modules_to_save=[gate] if train_gate else None))
        if train_gate:
            for name, module in model.named_modules():
                if name.endswith(f".{gate}"):
                    module.modules_to_save.float()
    return model


def load_data(config, cache_dir: str):
    """Liger's loader, with its hard-coded /root/.cache replaced by cache_dir."""
    import training.dataloader as dataloader

    load_dataset, convert = dataloader.load_dataset, dataloader.convert_to_hf_dataset
    dataloader.load_dataset = lambda **kwargs: load_dataset(**{**kwargs, "cache_dir": cache_dir})
    dataloader.convert_to_hf_dataset = lambda data, _cache_dir: convert(data, cache_dir)
    try:
        return dataloader.load_data(config)
    finally:
        dataloader.load_dataset, dataloader.convert_to_hf_dataset = load_dataset, convert


def keep_best_only(trainer_class):
    """Liger's trainer, deleting the previous best checkpoint whenever a new best is saved."""
    class KeepBest(trainer_class):
        def eval_step(self, model, step=None, **kwargs):
            previous = self.best_val_checkpoint_path
            metrics = super().eval_step(model, step=step, **kwargs)
            if self.best_val_checkpoint_path != previous and previous != self.save_path:
                shutil.rmtree(previous, ignore_errors=True)
            return metrics
    return KeepBest


def train(config, attn: str, cache_dir: str, layout: dict | None = None,
          max_steps: int = -1, eval_steps: int = 200, train_gate: bool = False) -> None:
    import contextlib

    import torch
    from transformers import AutoTokenizer, TrainingArguments
    from training.trainer import DefaultTrainer, FinetuneTrainer
    from training.utils import count_model_params

    # Liger's train_step wraps every backward in anomaly detection (debug only, slow).
    torch.autograd.set_detect_anomaly = lambda *args, **kwargs: contextlib.nullcontext()

    base = config.model.pretrained_model_name_or_path
    model = select_trainable(load_model(attn, base, layout), attn, config, train_gate)
    trainable = count_model_params(model, requires_grad=True)
    total = count_model_params(model, requires_grad=False)
    print(f"trainable params {trainable} of {total} ({trainable / total:.4%})")
    if trainable == 0:
        raise RuntimeError("no trainable parameters selected")

    tokenizer = AutoTokenizer.from_pretrained(base)
    tokenizer.pad_token_id = tokenizer.eos_token_id
    tokenizer.padding_side = "left"
    loaders = load_data(config, cache_dir)

    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=config.train.lr, fused=True)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.1, patience=10, min_lr=1e-5)
    validate = config.data.val_set_size > 0
    arguments = TrainingArguments(
        per_device_train_batch_size=config.data.micro_batch_size,
        gradient_accumulation_steps=config.data.batch_size // config.data.micro_batch_size,
        warmup_steps=0, num_train_epochs=config.train.epochs, max_steps=max_steps,
        learning_rate=config.train.lr, bf16=True,
        max_grad_norm=config.train.max_grad_norm, logging_steps=1, optim=config.train.optim,
        eval_strategy="steps" if validate else "no", save_strategy="steps",
        eval_steps=eval_steps if validate else None, save_steps=10**9,  # best-eval saves only
        logging_dir=config.train.output_dir, output_dir=config.train.output_dir, save_total_limit=3,
        # Liger's reload of the best checkpoint is broken (it discards the result, and raises
        # for a PEFT model); train() below moves the best checkpoint to <run>/best instead.
        load_best_model_at_end=False, greater_is_better=False, metric_for_best_model="eval/loss",
        report_to="none")
    trainer_class = keep_best_only(DefaultTrainer if config.model.name == "lolcats_at" else FinetuneTrainer)
    trainer = trainer_class(model=model, train_loader=loaders["train"], eval_loader=loaders["validation"],
                            args=arguments, optimizers=(optimizer, scheduler), tokenizer=tokenizer, config=config)
    final_model = trainer.train()
    best = Path(trainer.save_path) / "best"
    shutil.rmtree(best, ignore_errors=True)
    source = Path(trainer.best_val_checkpoint_path)
    if source != Path(trainer.save_path) and source.is_dir():
        source.rename(best)  # holds the model (or LoRA adapter) and tokenizer of the best eval
        print(f"best eval loss {trainer.best_val_metric} at step {trainer.best_val_metric_step}: {best}")
    else:  # no eval ran
        final_model.save_pretrained(best)
        tokenizer.save_pretrained(best)  # stage 2 loads its tokenizer from here
        print(f"no eval checkpoint; saved the final model to {best}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--attn", choices=("hedgehog",) + HYBRIDS, default="hedgehog")
    parser.add_argument("--model", choices=("llama3", "qwen3"), default="llama3",
                        help="base model family; qwen3 needs a hybrid --attn (adds Qwen3's q/k norms)")
    parser.add_argument("--cfg", required=True, help="stage_1, stage_2, or a path to a Liger yaml")
    parser.add_argument("--base", type=Path, help="model to start from (overrides the yaml's placeholder path)")
    parser.add_argument("--output-dir", type=Path, default=LIGER / "checkpoints",
                        help="checkpoints go to <output-dir>/<attn>/<config name>/")
    parser.add_argument("--sinks", action="store_true",
                        help="hybrids: arXiv 2607.07706 layout (sinks + window under softmax, linear branch between, summed)")
    parser.add_argument("--sink-size", type=int, default=8, help="hybrids with --sinks: number of sink tokens")
    parser.add_argument("--window", type=int, help="hybrids: softmax window (default 56 with --sinks, else 64)")
    parser.add_argument("--max-steps", type=int, default=-1,
                        help="stop after this many optimizer steps (smoke runs); -1 runs the yaml's epochs")
    parser.add_argument("--eval-steps", type=int, default=200, help="validate every this many optimizer steps")
    parser.add_argument("--swa-gate", action="store_true",
                        help="hybrids: gate the window output headwise and add the memory (read at t-W); no mix")
    parser.add_argument("--attn-sink", action="store_true",
                        help="hybrids: learned per-head sink logit in the window softmax's denominator")
    parser.add_argument("--blend-gate", action="store_true",
                        help="hybrids: y = g * memory + (1 - g) * window, g headwise from the input; replaces the mix")
    parser.add_argument("--train-gate", action="store_true",
                        help="stage_2 with --swa-gate: also train the window gate (fp32, saved in the adapter)")
    parser.add_argument("--key-precond", action="store_true",
                        help="gdn2/gdn: precondition the delta-rule keys (center + suppress top-r directions)")
    parser.add_argument("--precond-rank", type=int, default=4, help="--key-precond: r (0 = centering only)")
    parser.add_argument("--precond-chunk", type=int, default=64, help="--key-precond: chunk size in written tokens")
    parser.add_argument("--data-cache", type=Path,
                        default=Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")) / "datasets")
    args = parser.parse_args()

    cfg = Path(args.cfg) if args.cfg not in STAGES else LIGER / "configs" / STAGES[args.cfg]
    if not cfg.is_file():
        parser.error(f"config not found: {cfg}")
    layout, variant = None, args.attn
    if args.attn in HYBRIDS:
        window = args.window or (56 if args.sinks else 64)
        if window < 1 or args.sink_size < 1:
            parser.error("--window and --sink-size must be positive")
        if args.key_precond and args.attn == "gla":
            parser.error("--key-precond applies to the delta-rule branches (gdn2, gdn), not gla")
        if args.blend_gate and (args.sinks or args.swa_gate):
            parser.error("--blend-gate replaces the mix; --sinks and --swa-gate add the branches instead")
        if args.precond_rank < 0 or args.precond_chunk < 1:
            parser.error("--precond-rank must be >= 0 and --precond-chunk >= 1")
        layout = {"linear_attn": args.attn, "qk_norm": args.model == "qwen3", "use_sinks": args.sinks,
                  "sink_size": args.sink_size, "window_size": window, "key_precond": args.key_precond,
                  "key_precond_rank": args.precond_rank, "key_precond_chunk": args.precond_chunk,
                  "swa_gate": args.swa_gate, "attn_sink": args.attn_sink, "blend_gate": args.blend_gate}
        variant = (f"{args.attn}-sink{args.sink_size}-w{window}" if args.sinks
                   else (args.attn if window == 64 else f"{args.attn}-w{window}"))
        if args.swa_gate:
            variant += "-og"
        if args.attn_sink:
            variant += "-as"
        if args.blend_gate:
            variant += "-bg"
        if args.key_precond:
            variant += f"-kp{args.precond_rank}c{args.precond_chunk}"
    elif (args.sinks or args.window or args.model != "llama3" or args.key_precond or args.swa_gate
          or args.attn_sink or args.blend_gate):
        parser.error("--sinks, --window, --swa-gate, --attn-sink, --blend-gate, --key-precond and --model qwen3 "
                     "apply to --attn gdn2, gdn or gla only")
    if args.train_gate and not (args.swa_gate and cfg.stem == "lolcats_ar"):
        parser.error("--train-gate needs --cfg stage_2 and --swa-gate")
    if args.model != "llama3":
        variant = f"{args.model}-{variant}"
    output_dir = args.output_dir.resolve() / variant
    base = args.base
    if base is None and args.cfg == "stage_2":
        base = output_dir / "lolcats_at" / "best"
    if base is None and args.cfg == "stage_1" and args.attn == "hedgehog":
        base = LIGER / "checkpoints" / "lolcats_base"
    if base is None:
        parser.error("--base is required")
    base = base.resolve()
    for required in ("config.json", "tokenizer_config.json"):
        if not (base / required).is_file():
            parser.error(f"{base} has no {required}; see the docstring for what --base needs")
    if not any(base.glob("*.safetensors")) and not any(base.glob("*.bin")):
        parser.error(f"{base} has no model weights (*.safetensors or *.bin)")
    if args.attn in HYBRIDS:
        base_config = json.loads((base / "config.json").read_text())
        kind = base_config.get("model_type")
        family = ("qwen3" if base_config.get("qk_norm") else "llama3") if kind == "lolcats_gdn2" else \
            {"llama": "llama3", "qwen3": "qwen3"}.get(kind)
        if family is None:
            parser.error(f"{base} is a {kind!r} model; the hybrids support llama and qwen3 bases")
        if family != args.model:
            parser.error(f"{base} is a {family} model but --model is {args.model}")
        if base_config.get("use_sliding_window"):
            parser.error(f"{base} uses sliding-window attention layers, which the hybrid does not support")

    # Liger imports its packages (training, lolcats) from its own root.
    os.chdir(LIGER)
    sys.path.insert(0, str(LIGER))
    import random

    import numpy as np
    import torch
    from omegaconf import OmegaConf

    # Liger's run.set_random_seed(0), without importing run.py (it loads all of Liger's models).
    os.environ["PYTHONHASHSEED"] = "0"
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    config = OmegaConf.load(cfg)
    config.model.pretrained_model_name_or_path = str(base)
    # Its own folder, so it never replaces the frozen-gate run's checkpoint.
    config.train.output_dir = str(output_dir / (cfg.stem + ("-gate" if args.train_gate else "")))
    print(f"attention {variant}, config {cfg}\nstarting from {base}\nsaving to {config.train.output_dir}", flush=True)
    train(config, args.attn, str(args.data_cache), layout, args.max_steps, args.eval_steps, args.train_gate)


if __name__ == "__main__":
    main()
