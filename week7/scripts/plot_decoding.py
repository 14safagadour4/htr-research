import os, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np

os.makedirs("assets", exist_ok=True)

# Values from greedy vs beam eval
labels = ["Greedy", "Beam-4"]
cer   = [2.3500, 2.4100]
time_ms = [17.2, 15.4]

x = np.arange(len(labels))
fig, ax1 = plt.subplots(figsize=(7, 4))

ax1.bar(x - 0.2, cer, 0.4, label="CER", color="steelblue")
ax1.set_ylabel("CER", color="steelblue")
ax1.set_xticks(x); ax1.set_xticklabels(labels)

ax2 = ax1.twinx()
ax2.bar(x + 0.2, time_ms, 0.4, label="Time (ms)", color="tomato")
ax2.set_ylabel("Inference Time (ms)", color="tomato")

plt.title("Experiment 2: Greedy vs Beam-4")
plt.tight_layout()
plt.savefig("assets/decoding.png", dpi=150)
print("✅ Saved assets/decoding.png")