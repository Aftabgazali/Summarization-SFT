# Step 5–6: MinHash near-duplicate removal + leak-proof train/val split
from datasets import load_from_disk, Dataset, DatasetDict
import re, hashlib, math, random
from collections import defaultdict
import numpy as np

SEED = 42
random.seed(SEED)
np.random.seed(SEED)

mapped = load_from_disk("dolly_summarize_chat_tok512")

print("Starting for MinHash near-dup + split. Rows:", len(mapped))

# ---- Helpers: extract the user text and assistant length for tie-breaks ----
def get_user_text(row):
    # messages: [system, user, assistant]
    for m in row["messages"]:
        if m["role"] == "user":
            return m["content"]
    return ""

def get_assistant_chars(row):
    for m in row["messages"]:
        if m["role"] == "assistant":
            return len(m["content"])
    return 0

def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip().lower())

# ---- Build 3-gram shingles (word level) ----
def word_ngrams(text: str, k: int = 3):
    words = re.findall(r"[a-z0-9]+", text.lower())
    if len(words) < k:
        return {" ".join(words)} if words else set()
    return {" ".join(words[i:i+k]) for i in range(len(words)-k+1)}

# ---- MinHash implementation (simple, no external libs) ----
# We map each shingle string -> 64-bit int via md5, then apply multiple hash functions.
NUM_HASHES = 64
MAX_HASH = (1 << 61) - 1  # a big prime-ish bound for modular hashing

# Pre-generate hash function parameters
A = np.random.randint(1, MAX_HASH, size=NUM_HASHES, dtype=np.uint64)
B = np.random.randint(0, MAX_HASH, size=NUM_HASHES, dtype=np.uint64)

def shingle_hash(s: str) -> int:
    # 64-bit from md5 (stable across runs)
    return int(hashlib.md5(s.encode("utf-8")).hexdigest()[:16], 16)

def minhash_signature(shingles: set) -> np.ndarray:
    if not shingles:
        return np.full(NUM_HASHES, MAX_HASH, dtype=np.uint64)
    # compute min over all shingles for each hash func: (a*x + b) % MAX_HASH
    sig = np.full(NUM_HASHES, MAX_HASH, dtype=np.uint64)
    for sh in shingles:
        x = np.uint64(shingle_hash(sh) & MAX_HASH)
        vals = (A * x + B) % MAX_HASH
        sig = np.minimum(sig, vals)
    return sig

# ---- LSH banding to find candidates quickly ----
# Split signature into bands; identical band → candidate pair
BANDS = 16
ROWS_PER_BAND = NUM_HASHES // BANDS  # 64/16 = 4

def lsh_buckets(signature: np.ndarray):
    buckets = []
    for b in range(BANDS):
        start = b * ROWS_PER_BAND
        end   = start + ROWS_PER_BAND
        band_tuple = tuple(signature[start:end].tolist())
        buckets.append((b, band_tuple))
    return buckets

# ---- Build shingles + signatures for all rows ----
user_texts = [normalize(get_user_text(mapped[i])) for i in range(len(mapped))]
shingles_list = [word_ngrams(t, k=3) for t in user_texts]
sigs = [minhash_signature(sh) for sh in shingles_list]

# ---- Build LSH buckets ----
bucket_map = defaultdict(list)  # (band, key) -> [row_indices]
for idx, sig in enumerate(sigs):
    for b, key in lsh_buckets(sig):
        bucket_map[(b, key)].append(idx)

# ---- Confirm candidates with exact Jaccard on 3-grams; drop near-dups ----
THRESH = 0.85  # Jaccard threshold to treat as duplicates
to_drop = set()
kept = set()

def jaccard(a: set, b: set) -> float:
    if not a and not b: 
        return 1.0
    inter = len(a & b)
    union = len(a | b)
    return inter / union if union else 0.0

for (_, _key), idxs in bucket_map.items():
    if len(idxs) < 2:
        continue
    # compare pairs inside the bucket
    idxs_sorted = sorted(idxs)
    for i in range(len(idxs_sorted)):
        a = idxs_sorted[i]
        if a in to_drop: 
            continue
        for j in range(i+1, len(idxs_sorted)):
            b = idxs_sorted[j]
            if b in to_drop:
                continue
            # quick guard: skip if already decided keep for both
            jac = jaccard(shingles_list[a], shingles_list[b])
            if jac >= THRESH:
                # tie-break: keep the one with longer assistant text (more substance),
                # otherwise keep the first index deterministically.
                len_a = get_assistant_chars(mapped[a])
                len_b = get_assistant_chars(mapped[b])
                if len_b > len_a:
                    to_drop.add(a); kept.add(b)
                else:
                    to_drop.add(b); kept.add(a)

print("Near-dup pairs dropped:", len(to_drop))

# ---- Build the final dataset after near-dup removal ----
keep_mask = [i not in to_drop for i in range(len(mapped))]
filtered = mapped.select([i for i, keep in enumerate(keep_mask) if keep])
print("After near-dup filter:", len(filtered))

# ---- Step 6: leak-proof train/val split (hash-based, deterministic) ----
def split_key(text: str) -> float:
    h = hashlib.md5(text.encode("utf-8")).hexdigest()
    # map MD5 to [0,1)
    return (int(h[:8], 16) / 0xFFFFFFFF)

SPLIT_VAL_FRAC = 0.05  # 5% validation
train_indices, val_indices = [], []

for i in range(len(filtered)):
    instr = normalize(get_user_text(filtered[i]))
    v = split_key(instr)
    if v < (1.0 - SPLIT_VAL_FRAC):
        train_indices.append(i)
    else:
        val_indices.append(i)

train_ds = filtered.select(train_indices)
val_ds   = filtered.select(val_indices)

print("Train size:", len(train_ds), " Val size:", len(val_ds))

final_dd = DatasetDict({"train": train_ds, "validation": val_ds})

# ---- Optional: save to disk for reuse ----
final_dd.save_to_disk("dolly_summarize_chat_tok512_minhash_split")
