import os, glob, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
from transformers import TrOCRProcessor, VisionEncoderDecoderModel

os.makedirs("assets", exist_ok=True)

# Find an image to test
img_path = "iahcc_rendered/蒂/蒂_1.png"
if not os.path.exists(img_path):
    imgs = glob.glob("iahcc_rendered/*/*.png")
    if imgs:
        img_path = imgs[0]
    else:
        print("❌ No images found!")
        exit()

gt = os.path.basename(os.path.dirname(img_path))
img = Image.open(img_path).convert("RGB")

def predict(m_dir):
    if not os.path.exists(m_dir): return "Model not found"
    try:
        p = TrOCRProcessor.from_pretrained(m_dir, use_fast=False)
        m = VisionEncoderDecoderModel.from_pretrained(m_dir)
        pv = p(img, return_tensors="pt").pixel_values
        ids = m.generate(pv, max_new_tokens=10)
        toks = [p.tokenizer.convert_ids_to_tokens(i) for i in ids[0].tolist()]
        return "".join(t for t in toks if t not in ("<s>","</s>","<pad>","<unk>"))
    except Exception as e:
        return f"Error: {e}"

# Run actual inference
zh_pred = predict("trocr_chinese_model")
en_pred = predict("microsoft/trocr-base-handwritten") # Real English model

print(f"Image: {img_path}")
print(f"Ground Truth: {gt}")
print(f"English model predicted: {en_pred}")
print(f"Chinese model predicted: {zh_pred}")

fig, ax = plt.subplots(figsize=(6, 6))
ax.imshow(img.convert("L"), cmap="gray")
ax.axis("off")
ax.set_title(f"GT: {gt}\nEN: '{en_pred}'\nZH: '{zh_pred}'", bbox=dict(facecolor="white"))
plt.savefig("assets/tokenizer_effect.png", dpi=150, bbox_inches="tight")
print("✅ Saved assets/tokenizer_effect.png")