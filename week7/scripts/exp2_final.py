import os, glob, random, time, torch
from PIL import Image
from transformers import TrOCRProcessor, VisionEncoderDecoderModel

MODEL = "/home/public/air-oak-project/trocr_week7_final"
DATA  = "/home/public/air-oak-project/iahcc_full_data/iahcc_rendered"

N = 200
random.seed(42)

proc = TrOCRProcessor.from_pretrained(MODEL, use_fast=False)
model = VisionEncoderDecoderModel.from_pretrained(MODEL).to("cuda").eval()

paths = glob.glob(f"{DATA}/*/*.png")
test = random.sample(paths, min(N, len(paths)))

def levenshtein(a, b):
    if len(a) < len(b): a, b = b, a
    if len(b) == 0: return len(a)
    prev = list(range(len(b)+1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j]+1, cur[j-1]+1, prev[j-1]+(ca!=cb)))
        prev = cur
    return prev[-1]

def run(beams, name):
    preds, refs, times = [], [], []
    for p in test:
        gt = os.path.basename(os.path.dirname(p))
        img = Image.open(p).convert("RGB")
        pv = proc(img, return_tensors="pt").pixel_values.to("cuda")
        
        t0 = time.time()
        ids = model.generate(
            pv, max_new_tokens=10, num_beams=beams,
            decoder_start_token_id=0, eos_token_id=2, pad_token_id=1
        )
        times.append(time.time() - t0)
        
        # THE FIX: use native decode instead of convert_ids_to_tokens
        pred = proc.tokenizer.decode(ids[0], skip_special_tokens=True).strip()
        
        preds.append(pred); refs.append(gt)
        
        if len(preds) == 1:
            print(f"[{name}] Sample GT: {gt} | Pred: {pred}")
        
    exact = sum(p==r for p,r in zip(preds, refs)) / len(refs)
    cer = sum(levenshtein(p,r) for p,r in zip(preds, refs)) / sum(len(r) for r in refs)
    ms = sum(times)/len(times)*1000
    
    print(f"\n=== {name} ===")
    print(f"  Exact-match: {exact:.4f}")
    print(f"  CER:         {cer:.4f}")
    print(f"  Avg time:    {ms:.1f} ms")

print("Running Greedy...")
run(1, "Greedy")
print("Running Beam-4...")
run(4, "Beam-4")
