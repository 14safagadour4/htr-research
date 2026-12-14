import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

labels = ['Greedy\n(Beam=1)', 'Beam Search\n(Beam=4)']
exact_match = [67.0, 68.0]
time_ms = [20.2, 31.2]

# Using distinct colors for each metric
color_acc = '#5bc0de'  # Light Blue
color_time = '#f0ad4e' # Orange

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))

# --- Left Plot: Accuracy ---
bars1 = ax1.bar(labels, exact_match, color=color_acc)
ax1.set_title("Exp 2: Exact-Match Accuracy", fontsize=12)
ax1.set_ylabel("Exact-Match (%)")
ax1.set_ylim(0, 100)
ax1.grid(axis='y', linestyle='--', alpha=0.7)
for bar in bars1:
    yval = bar.get_height()
    ax1.text(bar.get_x() + bar.get_width()/2, yval + 2, f"{yval:.1f}%", ha='center', fontweight='bold')

# --- Right Plot: Inference Time ---
bars2 = ax2.bar(labels, time_ms, color=color_time)
ax2.set_title("Exp 2: Inference Time", fontsize=12)
ax2.set_ylabel("Time per image (ms)")
ax2.set_ylim(0, 50)
ax2.grid(axis='y', linestyle='--', alpha=0.7)
for bar in bars2:
    yval = bar.get_height()
    ax2.text(bar.get_x() + bar.get_width()/2, yval + 1, f"{yval:.1f} ms", ha='center', fontweight='bold')

plt.tight_layout()
plt.savefig("assets/exp2_decoding_fixed.png", dpi=150)
print("✅ Saved fixed Exp 2 graph to assets/exp2_decoding_fixed.png")
