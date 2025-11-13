# Summarization-SFT (QLoRA on Phi-3-mini)

**Goal:** teach a compact LLM to answer in **1–3 clear sentences** using **QLoRA** (4-bit base + tiny trainable adapters) — runnable on a **4 GB RTX 3050**.

* **Base model:** `microsoft/Phi-3-mini-4k-instruct`
* **Task:** concise answer generation (summarization-only style)
* **Why QLoRA:** freeze the 4-bit base, train only small LoRA matrices → fits on consumer GPUs

---

## Hardware

* GPU: **RTX 3050 (4 GB VRAM)**
* RAM: **16 GB**
* OS: Windows (WSL friendly) — works on Linux/macOS too

---

## Project structure

```
configs/           # dataset, lora, train, decode YAMLs
scripts/           # 00_smoketest → 05_eval_suite
src/sft_summarize/ # package stub
data/processed/    # curated datasets
models/adapters/   # saved LoRA adapters
experiments/       # eval reports & metrics
logs/              # training logs (optional)
```

---

## Setup

```bash
pip install -r requirements.txt
# core deps: transformers, datasets, peft, bitsandbytes, accelerate, torch
```

> If bitsandbytes gives GPU warnings on Windows, run under WSL or Linux.

---

## Pipeline

1. **Sanity check** – verify 4-bit load & 1-line gen

   ```bash
   python scripts/00_smoketest_infer.py
   ```
2. **Data curation** – cleaning, exact dedup, token-aware targets

   ```bash
   python scripts/01_data_curation.py
   ```
3. **Near-dup & split** – MinHash (3-gram Jaccard), deterministic 95/5

   ```bash
   python scripts/02_near_dup_split.py
   ```
4. **LoRA wrap** – attach adapters to attention+MLP projections

   ```bash
   python scripts/03_setup_lora.py
   ```
5. **Train** – QLoRA (seq_len=512, batch=1, grad_accum=32)

   ```bash
   python scripts/04_train.py
   ```
6. **Eval suite** – base vs LoRA, concise vs neutral SYSTEM

   ```bash
   python scripts/05_eval_suite.py
   ```

---

## Data curation highlights

* **Drop** empties / near-empties; **reject** code-only answers (single fenced block)
* **Exact dedup** on normalized instruction (pre-split to avoid leakage)
* **Token-aware** cap: *(system + user + assistant) ≤ 512 tokens* (fits 4 GB)
* **Summarization targets:** compress original answers to **1–3 sentences** (≤160 tokens)
* **Near-dup removal:** MinHash on word 3-grams; confirm with Jaccard ≥ **0.85**
* **Split:** hash-based **95/5** (deterministic, post-dedup)

---

## QLoRA configuration

* **Base:** Phi-3-mini-4k-instruct in **4-bit NF4**, double-quant, **fp16** compute
* **Targets:** `o_proj`, `down_proj` (attention out + MLP down)
  *(Phi-3 fuses qkv; `o_proj`+`down_proj` give strong leverage with tiny memory)*
* **LoRA:** `r=4`, `alpha=16`, `dropout=0.05`
* **Training (4 GB-safe):**

  * `seq_len=512`, `per_device_train_batch_size=1`, `gradient_accumulation_steps=32`
  * Optimizer: **paged AdamW 8-bit** (`optim="paged_adamw_8bit"`)
  * LR: **2e-4**, **cosine** decay, **warmup 5%**, grad clip **1.0**
  * Mixed precision: **fp16**, grad checkpointing **on**

**Trainable params:** ~**2.23 M** (~**0.11%** of exposed params)

---

## Training snapshot

* **Train set:** 11,805 • **Val:** 625
* **Time:** ~1h 44m on 4 GB (1 epoch, ~369 optimizer steps)
* **Loss:** mid-epoch `eval_loss ≈ 1.404`; final `train_loss ≈ 1.528`
* **Saved adapters:**
  `models/adapters/phi3mini_r4a16_tok512_run1`

---

## Evaluation

**Report:** `experiments/20251113-144054_eval_phi3mini_r4a16_tok512/report.md`
**Adapter:** `models/adapters/phi3mini_r4a16_tok512_run1`

### Aggregate — *Concise SYSTEM*

> System prompt: “You are a helpful assistant. **Answer in 1–3 clear sentences.**”

| Metric        |      Base |      LoRA |
| ------------- | --------: | --------: |
| Avg sentences |  **2.55** |  **2.90** |
| Avg tokens    | **48.45** | **52.65** |
| Avg chars     | **233.5** | **248.8** |

**Interpretation:** With an already-concise system instruction, the **base** was strong; LoRA produced slightly **longer** responses on average (still brief). This is expected when both models are already well-constrained by the prompt.

### Aggregate — *Neutral SYSTEM*

> System prompt: “You are a helpful assistant.”

| Metric        |      Base |      LoRA |
| ------------- | --------: | --------: |
| Avg sentences |  **2.40** |  **2.40** |
| Avg tokens    | **50.35** | **48.35** |
| Avg chars     | **246.2** | **231.6** |

**Interpretation:** Without the “be concise” instruction, **LoRA answers are shorter** (tokens/chars) while keeping sentence count similar → the adapter **nudges toward concise style** even under neutral prompting.

---

## Inference (base + LoRA)

```python
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel

MODEL = "microsoft/Phi-3-mini-4k-instruct"
ADAPTER = "models/adapters/phi3mini_r4a16_tok512_run1"

bnb = BitsAndBytesConfig(
    load_in_4bit=True, bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype="float16"
)
tok = AutoTokenizer.from_pretrained(MODEL, use_fast=True)
if tok.pad_token_id is None and tok.eos_token_id is not None: tok.pad_token = tok.eos_token

base = AutoModelForCausalLM.from_pretrained(MODEL, device_map="auto",
                                            quantization_config=bnb, torch_dtype="float16")
model = PeftModel.from_pretrained(base, ADAPTER)

def chat(system, user, do_sample=True, temperature=0.7, top_p=0.9, max_new_tokens=64):
    msgs = [{"role":"system","content":system},{"role":"user","content":user}]
    ids = tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True)
    import torch
    x = torch.tensor([ids]).to(model.device)
    attn = torch.ones_like(x)  # pad==eos: be explicit
    out = model.generate(
        input_ids=x, attention_mask=attn,
        max_new_tokens=max_new_tokens,
        do_sample=do_sample, temperature=temperature, top_p=top_p,
        pad_token_id=tok.eos_token_id, eos_token_id=tok.eos_token_id
    )
    return tok.decode(out[0, x.shape[1]:], skip_special_tokens=True).strip()
```

---

## Repro tips

* Fix seeds (`random`, `numpy`, `torch`) and record dataset row counts post-filters.
* Save run configs + metrics under `experiments/<timestamp>_.../`.
* Keep adapters and eval reports versioned per run.

---

## Limitations & notes

* **Short-answer bias** by design (1–3 sentences); not ideal for long-form tasks.
* No retrieval (RAG); facts come from the base model’s pretraining.
* **English-focused** curation; multilingual behavior not targeted.
* Databricks **Dolly 15k** license applies to underlying data; review upstream terms.

---

## Acknowledgments

* Base model: **Microsoft Phi-3-mini-4k-instruct**
* Dataset: **Databricks Dolly 15k** (see upstream licensing)

---