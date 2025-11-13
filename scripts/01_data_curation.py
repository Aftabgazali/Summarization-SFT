# Phase II (Steps 1–5): data curation pipeline
from multiprocessing import freeze_support
from datasets import load_dataset, Dataset
from transformers import AutoTokenizer
import re, hashlib, random

freeze_support()

# ===== Step 1: Setup & budgets (token-aware) =====
MODEL = "microsoft/Phi-3-mini-4k-instruct"  # keep this in sync with your training model
tok = AutoTokenizer.from_pretrained(MODEL, use_fast=True)

SEED = 42
random.seed(SEED)

# Training-time safety caps for a 4GB RTX 3050
MAX_TOTAL_TOKENS = 512           # total: system + user + assistant
MAX_ANS_TOKENS   = 160           # target (assistant) cap ~1–3 sentences

SYSTEM = "You are a helpful friend. Answer in 1–3 clear sentences."

def norm(s):
    return re.sub(r"\s+", " ", (s or "")).strip()

def split_sents(text: str):
    text = norm(text)
    return re.split(r'(?<=[.!?])\s+', text) if text else []

def tokens_len(text: str) -> int:
    return len(tok(text).input_ids)

def chat_token_count(messages) -> int:
    # Use the model's chat template to count true tokens
    ids = tok.apply_chat_template(messages, tokenize=True, add_generation_prompt=False)
    return len(ids)

# ===== Step 2: Simple cleaning =====
def quick_prefilter(ex):
    u = norm(ex.get("instruction", ""))
    a = norm(ex.get("response", ""))
    if len(u) < 20 or len(a) < 40:  # drop empties/near-empties
        return False
    # drop single fenced code blocks (code-only)
    if re.fullmatch(r"\s*```[\s\S]*```\s*", a):
        return False
    return True

# ===== Step 3: Exact dedup (by normalized instruction) =====
def add_key(ex):
    key = hashlib.md5(norm(ex.get("instruction","")).lower().encode()).hexdigest()
    ex["__key__"] = key
    return ex

def dedup_exact(ds: Dataset) -> Dataset:
    # single-process deterministic dedup by __key__
    seen = set()
    def _keep(ex):
        k = ex["__key__"]
        if k in seen: return False
        seen.add(k); return True
    return ds.filter(_keep)

# ===== Step 4: Token-aware summarization target + final map =====
def summarize_to_budget(text: str, max_ans_tokens: int = MAX_ANS_TOKENS) -> str:
    sents = split_sents(text)
    out = []
    for s in sents:
        cand = (" ".join(out + [s])).strip()
        if tokens_len(cand) <= max_ans_tokens:
            out.append(s)
            if len(out) == 3:  # keep it tight
                break
        else:
            break
    # fallback: trim first sentence if nothing fit
    if not out and sents:
        ids = tok(sents[0]).input_ids[:max_ans_tokens]
        return tok.decode(ids, skip_special_tokens=True).strip()
    return " ".join(out)

def build_chat_row(ex):
    instr = norm(ex["instruction"])
    resp  = norm(ex["response"])
    # build concise answer
    concise = summarize_to_budget(resp, MAX_ANS_TOKENS)
    messages = [
        {"role":"system", "content": SYSTEM},
        {"role":"user",   "content": instr},
        {"role":"assistant","content": concise},
    ]
    total = chat_token_count(messages)
    if total > MAX_TOTAL_TOKENS:
        # try to trim further by halving the answer budget once
        shorter = summarize_to_budget(resp, max_ans_tokens=max(64, MAX_ANS_TOKENS//2))
        messages[-1]["content"] = shorter
        total = chat_token_count(messages)
        if total > MAX_TOTAL_TOKENS:
            return None  # still too large → drop
    return {"messages": messages, "total_tokens": total}

if __name__ == '__main__':
    
    # ===== Run the pipeline =====
    raw = load_dataset("databricks/databricks-dolly-15k", split="train")
    print("Raw rows:", len(raw))

    raw_columms = raw.column_names
    print(f"Raw coloumns: {raw_columms}") # Raw coloumns: ['instruction', 'context', 'response', 'category']

    ds = raw.filter(quick_prefilter)
    print("After clean :", len(ds))

    ds = ds.map(add_key, num_proc=1)   # avoid multiprocessing here for deterministic dedup
    ds = dedup_exact(ds)
    ds = ds.remove_columns([c for c in ds.column_names if c != "instruction" and c != "response"]) # remove the context column 
    print("After dedup :", len(ds))
    
    mapped = ds.map(build_chat_row, remove_columns=ds.column_names)
    mapped = mapped.filter(lambda ex: ex is not None)
    print("Final kept  :", len(mapped))

    # map converts each raw row into our new format (or returns None if it can’t).
    # filter then drops those None rows so the final dataset only contains valid chat examples.
    # after map & filter the dataset(mapped) will have this structure: {"messages": [...], "total_tokens": 210}
    # Hence we drop the old_columnns(instructions, input, context) & keep this above new ones
    
    # Peek a couple samples
    for i in range(2):
        if len(mapped) > 0:
            print(mapped[i]["messages"])
            print("Total tokens:\n", mapped[i]["total_tokens"])
            
    mapped.save_to_disk("dolly_summarize_chat_tok512")