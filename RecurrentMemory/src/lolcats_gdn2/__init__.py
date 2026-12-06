"""LoLCATs-style hybrid (sliding-window softmax + GDN-2) for Llama; see modeling.py."""
from transformers import AutoConfig, AutoModelForCausalLM

from .modeling import GDN2HybridAttention, LolcatsGDN2Config, LolcatsGDN2ForCausalLM, gdn2_reference

AutoConfig.register(LolcatsGDN2Config.model_type, LolcatsGDN2Config)
AutoModelForCausalLM.register(LolcatsGDN2Config, LolcatsGDN2ForCausalLM)

__all__ = ["GDN2HybridAttention", "LolcatsGDN2Config", "LolcatsGDN2ForCausalLM", "gdn2_reference"]
