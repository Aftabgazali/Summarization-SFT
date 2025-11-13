# Phase III — Step 1: QLoRA design & wrapping
import torch, re
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from pathlib import Path
out_dir = Path("models/adapters/adapters_phi3_r4_alpha16_attn_mlp_cfg_only")
out_dir.mkdir(parents=True, exist_ok=True)

MODEL = "microsoft/Phi-3-mini-4k-instruct"

# 4-bit load (QLoRA style) for your RTX 3050 (fp16 compute)
bnb = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16
)

tok = AutoTokenizer.from_pretrained(MODEL, use_fast=True)
base = AutoModelForCausalLM.from_pretrained(
    MODEL,
    device_map="auto",
    quantization_config=bnb,
    dtype=torch.float16
)

# --- Detect target module names robustly (model-family agnostic) ---
# We'll look for typical projection names in attention & MLP and ensure they're linear layers.
CANDIDATE_PATTERNS = [
    r"\bq_proj\b", r"\bk_proj\b", r"\bv_proj\b", r"\bo_proj\b",        # attention projections
    r"\bup_proj\b", r"\bdown_proj\b", r"\bgate_proj\b",                 # llama-style MLP
    r"\bfc1\b", r"\bfc2\b", r"\bout_proj\b", r"\bwqkv\b"               # alt naming in some models
]

def is_linear_like(mod):
    cname = mod.__class__.__name__.lower()
    # match torch.nn.Linear, and bitsandbytes 4-bit linear wrappers
    return ("linear" in cname) or ("linear4bit" in cname)

def detect_targets(model):
    names = []
    #What are n and m?
    # n = string path to the submodule, e.g.
    # "model.layers.0.self_attn.q_proj"
    # m = the module object itself (the layer).
    # so we take the last module name [-1] -> q_proj 
    for n, m in model.named_modules():
        if not is_linear_like(m): 
            continue
        for pat in CANDIDATE_PATTERNS:
            if re.search(pat, n):
                names.append(n.split(".")[-1])  # module short name within the block
                break
    # keep unique short names, preserve order preference
    seen, uniq = set(), []
    for s in names:
        if s not in seen:
            seen.add(s); uniq.append(s)
    return uniq

target_modules = detect_targets(base)

# If detection ever returns empty (unlikely), fall back to a safe default:
if not target_modules:
    target_modules = ["q_proj","k_proj","v_proj","o_proj","up_proj","down_proj","gate_proj"]

print("Target modules (unique, short names):", target_modules)

# --- LoRA config for 4 GB card (safe start) ---
lora_cfg = LoraConfig(
    r=4,                 # safe on 4GB; try 8 later if memory allows
    lora_alpha=16,
    lora_dropout=0.05,
    target_modules=target_modules,
    bias="none",
    task_type="CAUSAL_LM"
)

# Prepare the model for k-bit training (handles norm casting, use_cache toggle, etc.)
base = prepare_model_for_kbit_training(base, use_gradient_checkpointing=True)

# Wrap with PEFT (this attaches trainable LoRA adapters)
model = get_peft_model(base, lora_cfg)

# Print trainable vs total params (sanity)
def count_params(m):
    trainable = sum(p.numel() for p in m.parameters() if p.requires_grad)
    total     = sum(p.numel() for p in m.parameters())
    return trainable, total

t_train, t_total = count_params(model)
print(f"Trainable params: {t_train:,} / {t_total:,} "
      f"({100.0*t_train/t_total:.3f}% are trainable via LoRA)")

# Small quality-of-life: ensure tokenizer has a pad token id if needed
if tok.pad_token_id is None and tok.eos_token_id is not None:
    tok.pad_token = tok.eos_token

# Save the adapter config
model.save_pretrained(out_dir.as_posix())