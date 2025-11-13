# scripts/04_train.py
import os, math, re, random
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from datasets import load_from_disk
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig,
    Trainer,
    TrainingArguments,
    DataCollatorWithPadding,
)

from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

# ----------------------- config (4GB-safe) -----------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data" / "processed" / "dolly_sum_tok512_v1_minhash85_split5"
ADAPTER_OUT = PROJECT_ROOT / "models" / "adapters" / "phi3mini_r4a16_tok512_run1"

MODEL_NAME = "microsoft/Phi-3-mini-4k-instruct"
SYSTEM = "You are a helpful friend. Answer in 1–3 clear sentences."

SEED = 42
MAX_SEQ_LEN = 512            # total sequence cap
MAX_ANS_TOKENS = 160         # target cap; already used during curation

LR = 2e-4
WARMUP_RATIO = 0.05
NUM_EPOCHS = 1
PER_DEVICE_BATCH = 1
GRAD_ACCUM = 32              # effective batch size = 32
LOG_STEPS = 25
SAVE_STEPS = 200
EVAL_STEPS = 200

# ----------------------- seeding -----------------------
def set_seed(seed: int):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)

set_seed(SEED)

# ----------------------- load dataset -----------------------
dd = load_from_disk(DATA_DIR.as_posix())
train_ds = dd["train"]
val_ds   = dd["validation"]
print(f"Loaded dataset — train: {len(train_ds)}  val: {len(val_ds)}")

# ----------------------- tokenizer -----------------------
tok = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=True)
# pad safety
if tok.pad_token_id is None and tok.eos_token_id is not None:
    tok.pad_token = tok.eos_token
tok.padding_side = "right"

# utility: get prompt-only and full ids using chat template
def chat_ids(messages: List[Dict], add_gen: bool):
    return tok.apply_chat_template(messages, tokenize=True, add_generation_prompt=add_gen)

# ----------------------- model (4-bit base) -----------------------
bnb = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16
)

base = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    device_map="auto",
    quantization_config=bnb,
    dtype=torch.float16
)

# LoRA config for 4GB
lora_cfg = LoraConfig(
    r=4, lora_alpha=16, lora_dropout=0.05,
    target_modules=["o_proj","down_proj"],   # from your detection result
    bias="none", task_type="CAUSAL_LM"
)

# prepare and wrap
base = prepare_model_for_kbit_training(base, use_gradient_checkpointing=True)
model = get_peft_model(base, lora_cfg)
model.config.use_cache = False  # important with grad checkpointing

# ----------------------- preprocessing → input_ids/labels -----------------------
def build_features(example: Dict):
    """
    example["messages"] = [system, user, assistant]
    We create:
      - input_ids = full conversation (system+user+assistant) truncated to MAX_SEQ_LEN
      - labels    = same length, but prompt tokens masked to -100 so loss only on assistant
    """
    msgs = example["messages"]
    # sanity: ensure roles are present
    assert len(msgs) >= 3 and msgs[0]["role"] == "system" and msgs[1]["role"] == "user" and msgs[2]["role"] == "assistant"

    # prompt-only (model's turn to speak next)
    prompt_ids = chat_ids(msgs[:2], add_gen=True)
    # full (with assistant text included)
    full_ids   = chat_ids(msgs, add_gen=False)

    # truncate if needed (should already be <=512 from curation)
    full_ids = full_ids[:MAX_SEQ_LEN]
    prompt_len = min(len(prompt_ids), len(full_ids))  # guard

    labels = full_ids.copy()
    # mask prompt part
    labels[:prompt_len] = [-100] * prompt_len

    attention_mask = [1] * len(full_ids)

    return {
        "input_ids": full_ids,
        "labels": labels,
        "attention_mask": attention_mask,
    }

def to_features(ds):
    return ds.map(build_features, remove_columns=ds.column_names, desc="Tokenizing & masking")

train_tok = to_features(train_ds)
val_tok   = to_features(val_ds)

# ----------------------- collator (pad to batch max) -----------------------
# replace your collate with this
def collate(batch):
    # separate out labels first
    labels_list = [torch.tensor(ex["labels"], dtype=torch.long) for ex in batch]
    features = [{"input_ids": ex["input_ids"], "attention_mask": ex["attention_mask"]} for ex in batch]

    # pad inputs/attention_mask with tokenizer
    enc = tok.pad(
        features,
        padding=True,
        max_length=None,
        pad_to_multiple_of=8,
        return_tensors="pt"
    )

    # pad labels to same max length with -100
    max_len = enc["input_ids"].size(1)
    padded_labels = torch.full((len(labels_list), max_len), fill_value=-100, dtype=torch.long)
    for i, lbl in enumerate(labels_list):
        n = min(max_len, lbl.size(0))
        padded_labels[i, :n] = lbl[:n]

    enc["labels"] = padded_labels
    return enc

# sanity check right before trainer.train()
# get one mini-batch to verify shapes align
from torch.utils.data import DataLoader
_dl = DataLoader(train_tok, batch_size=1, collate_fn=collate)
_b = next(iter(_dl))
assert _b["input_ids"].shape == _b["labels"].shape, f"shape mismatch: {_b['input_ids'].shape} vs {_b['labels'].shape}"

# ----------------------- training args -----------------------
out_dir = ADAPTER_OUT.as_posix()
os.makedirs(out_dir, exist_ok=True)

args = TrainingArguments(
    output_dir=out_dir,
    per_device_train_batch_size=PER_DEVICE_BATCH,
    per_device_eval_batch_size=1,
    gradient_accumulation_steps=GRAD_ACCUM,
    learning_rate=LR,
    lr_scheduler_type="cosine",
    warmup_ratio=WARMUP_RATIO,
    num_train_epochs=NUM_EPOCHS,
    logging_steps=LOG_STEPS,
    save_steps=SAVE_STEPS,
    eval_strategy="steps",
    eval_steps=EVAL_STEPS,
    optim="paged_adamw_8bit",
    fp16=True,
    bf16=False,
    max_grad_norm=1.0,
    report_to="none",
    gradient_checkpointing=True,
    save_total_limit=2
)

# ----------------------- trainer -----------------------
trainer = Trainer(
    model=model,
    args=args,
    train_dataset=train_tok,
    eval_dataset=val_tok,
    data_collator=collate,
)

# quick print: trainable params
trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
total     = sum(p.numel() for p in model.parameters())
print(f"Trainable params: {trainable:,}  ({100*trainable/total:.3f}% of exposed params)")

# ----------------------- train -----------------------
trainer.train()

# ----------------------- save adapter weights -----------------------
trainer.model.save_pretrained(out_dir)
print(f"Saved LoRA adapters to: {out_dir}")
