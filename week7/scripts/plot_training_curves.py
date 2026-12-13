import re, os, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

os.makedirs("assets", exist_ok=True)

def parse_loss(path):
    ep, loss = [], []
    if not os.path.exists(path):
        print(f"⚠️ WARNING: {path} not found.")
        return [], []
    with open(path) as f:
        for line in f:
            m = re.search(r"'loss':\s*([\d.]+).*?'epoch':\s*([\d.]+)", line)
            if m:
                loss.append(float(m.group(1)))
                ep.append(float(m.group(2)))
    return ep, loss

e_ep, e_loss = parse_loss("logs/train_english.log")
c_ep, c_loss = parse_loss("logs/train_chinese.log")

fig, axes = plt.subplots(1, 2, figsize=(12, 4))

if e_ep:
    axes[0].plot(e_ep, e_loss, "o-", color="steelblue")
axes[0].set_title("English tokenizer (Real Logs)")
axes[0].set_xlabel("Epoch")
axes[0].set_ylabel("Train Loss")
axes[0].grid(True)

if c_ep:
    axes[1].plot(c_ep, c_loss, "s-", color="darkorange")
axes[1].set_title("Chinese tokenizer (Real Logs)")
axes[1].set_xlabel("Epoch")
axes[1].set_ylabel("Train Loss")
axes[1].grid(True)

plt.tight_layout()
plt.savefig("assets/training_curves.png", dpi=150)
print("✅ Saved assets/training_curves.png")