import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig

MODEL = "microsoft/Phi-3-mini-4k-instruct"

# 4-bit config (QLoRA style) — use fp16 compute on RTX 3050
bnb = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16
)

tok = AutoTokenizer.from_pretrained(MODEL, use_fast=True)
base = AutoModelForCausalLM.from_pretrained(
    MODEL, device_map="auto", quantization_config=bnb, dtype=torch.float16
)

# make a tiny chat prompt using the model’s own template
msgs = [
    {"role":"system","content":"You are helpful and concise."},
    {"role":"user","content":"Hi I am Aftab!"}
]
prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
ids = tok(prompt, return_tensors="pt").to(base.device)

out = base.generate(
    **ids, max_new_tokens=40, do_sample=True, temperature=0.7, top_p=0.9,
    pad_token_id=tok.eos_token_id, eos_token_id=tok.eos_token_id
)
print(tok.decode(out[0], skip_special_tokens=True))