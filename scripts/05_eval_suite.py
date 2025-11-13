# scripts/05_eval_suite.py
import re, json, time
from pathlib import Path
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ADAPTER_DIR  = PROJECT_ROOT / "models" / "adapters" / "phi3mini_r4a16_tok512_run1"
MODEL_NAME   = "microsoft/Phi-3-mini-4k-instruct"

SYSTEM_CONCISE = "You are a helpful assistant. Answer in 1–3 clear sentences."
SYSTEM_NEUTRAL = "You are a helpful assistant."

DO_SAMPLE = True            # reveal style differences
TEMPERATURE = 0.7
TOP_P = 0.9
MAX_NEW_TOKENS = 64

PROMPTS = [
    "Explain transformers in NLP in simple words.",
    "Compare supervised and unsupervised learning.",
    "Summarize the causes of World War I.",
    "Why do airplanes create lift?",
    "What is overfitting and how to prevent it?",
    "Explain gradient descent quickly.",
    "What is the difference between RAM and SSD?",
    "Describe photosynthesis for a 10-year-old.",
    "What is an API? Keep it brief.",
    "Explain regularization in machine learning.",
    "What is the blockchain in simple terms?",
    "What are vectors and matrices used for?",
    "Briefly explain quantum computing.",
    "What is cloud computing?",
    "Explain attention in transformers.",
    "What is the internet?",
    "Why is the sky blue?",
    "What is a database index?",
    "Explain variance vs bias concisely.",
    "Give a short summary of the French Revolution."
]

def sentence_count(text: str) -> int:
    sents = re.split(r'(?<=[.!?])\s+', text.strip())
    return len([s for s in sents if s])

def token_len(tok, text: str) -> int:
    return len(tok(text).input_ids)

def build_prompt(tok, system, user, add_gen=True):
    msgs = [{"role":"system","content":system},{"role":"user","content":user}]
    return tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=add_gen)

def generate(model, tok, system, user):
    prompt_ids = build_prompt(tok, system, user, add_gen=True)
    ids = torch.tensor([prompt_ids]).to(model.device)
    attn = torch.ones_like(ids)  # because pad == eos, be explicit

    out = model.generate(
        input_ids=ids,
        attention_mask=attn,
        max_new_tokens=MAX_NEW_TOKENS,
        do_sample=DO_SAMPLE,
        temperature=TEMPERATURE,
        top_p=TOP_P,
        pad_token_id=tok.eos_token_id,
        eos_token_id=tok.eos_token_id,
    )
    new_tokens = out[0, ids.shape[1]:]
    text = tok.decode(new_tokens, skip_special_tokens=True).strip()
    return text

def load_base_and_lora():
    bnb = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16
    )
    tok = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=True)
    if tok.pad_token_id is None and tok.eos_token_id is not None:
        tok.pad_token = tok.eos_token

    base = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME, device_map="auto",
        quantization_config=bnb, dtype=torch.float16
    )
    lora = PeftModel.from_pretrained(base, ADAPTER_DIR.as_posix())
    return tok, base, lora

def main():
    tok, base, lora = load_base_and_lora()
    stamp = time.strftime("%Y%m%d-%H%M%S")
    out_dir = PROJECT_ROOT / "experiments" / f"{stamp}_eval_phi3mini_r4a16_tok512"
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []

    for system in [SYSTEM_CONCISE, SYSTEM_NEUTRAL]:
        for q in PROMPTS:
            base_ans = generate(base, tok, system, q)
            lora_ans = generate(lora, tok, system, q)
            row = {
                "system": "concise" if system == SYSTEM_CONCISE else "neutral",
                "prompt": q,
                "base": base_ans,
                "lora": lora_ans,
                "base_sent": sentence_count(base_ans),
                "lora_sent": sentence_count(lora_ans),
                "base_char": len(base_ans),
                "lora_char": len(lora_ans),
                "base_tok": token_len(tok, base_ans),
                "lora_tok": token_len(tok, lora_ans),
            }
            rows.append(row)
            print("\n" + "="*120)
            print(f"SYSTEM: {row['system']}  | Q: {q}")
            print("- Base:", base_ans)
            print(f"[sent={row['base_sent']} char={row['base_char']} tok={row['base_tok']}]")
            print("- LoRA:", lora_ans)
            print(f"[sent={row['lora_sent']} char={row['lora_char']} tok={row['lora_tok']}]")

    # aggregate stats
    def agg(filter_key):
        sub = [r for r in rows if r["system"] == filter_key]
        def avg(k): return sum(r[k] for r in sub)/len(sub)
        return {
            "avg_base_sent": avg("base_sent"),
            "avg_lora_sent": avg("lora_sent"),
            "avg_base_tok":  avg("base_tok"),
            "avg_lora_tok":  avg("lora_tok"),
            "avg_base_char": avg("base_char"),
            "avg_lora_char": avg("lora_char"),
            "n": len(sub)
        }

    concise = agg("concise")
    neutral = agg("neutral")

    report = {
        "adapter_dir": ADAPTER_DIR.as_posix(),
        "settings": {
            "do_sample": DO_SAMPLE, "temperature": TEMPERATURE, "top_p": TOP_P,
            "max_new_tokens": MAX_NEW_TOKENS
        },
        "concise_stats": concise,
        "neutral_stats": neutral,
        "rows": rows
    }

    # save JSON + markdown
    (out_dir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    md = []
    md.append(f"# Eval Report — {stamp}")
    md.append(f"- Adapter: `{ADAPTER_DIR.as_posix()}`")
    md.append("## Aggregate (concise SYSTEM)")
    md.append(f"- Base avg sentences: {concise['avg_base_sent']:.2f} | LoRA: {concise['avg_lora_sent']:.2f}")
    md.append(f"- Base avg tokens   : {concise['avg_base_tok']:.2f}  | LoRA: {concise['avg_lora_tok']:.2f}")
    md.append(f"- Base avg chars    : {concise['avg_base_char']:.1f} | LoRA: {concise['avg_lora_char']:.1f}")
    md.append("## Aggregate (neutral SYSTEM)")
    md.append(f"- Base avg sentences: {neutral['avg_base_sent']:.2f} | LoRA: {neutral['avg_lora_sent']:.2f}")
    md.append(f"- Base avg tokens   : {neutral['avg_base_tok']:.2f}  | LoRA: {neutral['avg_lora_tok']:.2f}")
    md.append(f"- Base avg chars    : {neutral['avg_base_char']:.1f} | LoRA: {neutral['avg_lora_char']:.1f}")
    md.append("\n## First 5 Examples")
    for r in rows[:5]:
        md.append(f"\n**SYSTEM={r['system']}**  \n**Q:** {r['prompt']}\n- **Base:** {r['base']}  \n- **LoRA:** {r['lora']}")
    (out_dir / "report.md").write_text("\n".join(md), encoding="utf-8")

    print("\n" + "#"*120)
    print("Saved:", (out_dir / "report.json").as_posix())
    print("Saved:", (out_dir / "report.md").as_posix())
    print("#"*120)

if __name__ == "__main__":
    main()