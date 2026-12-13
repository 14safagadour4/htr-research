import os, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np

os.makedirs("assets", exist_ok=True)

# Values from eval_data_volume.py execution
labels = ["25% (522 imgs)", "100% (2087 imgs)"]
loss = [8.5388, 8.3402]
cer  = [2.3876, 2.9139]

x = np.arange(len(labels))
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))

ax1.bar(x, loss, color="steelblue")
ax1.set_title("Experiment 1: Train Loss")
ax1.set_xticks(x); ax1.set_xticklabels(labels)
ax1.grid(axis='y')

ax2.bar(x, cer, color="tomato")
ax2.set_title("Experiment 1: Validation CER")
ax2.set_xticks(x); ax2.set_xticklabels(labels)
ax2.grid(axis='y')

plt.tight_layout()
plt.savefig("assets/data_volume.png", dpi=150)
print("✅ Saved assets/data_volume.png")