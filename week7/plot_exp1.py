import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# The REAL data from our evaluation logs
labels = ['25% Data\n(75k imgs)', '100% Data\n(330k imgs)']
exact_match = [0.0, 70.19]
cer = [100.0, 29.81]
colors = ['#d9534f', '#5cb85c'] # Red for 25%, Green for 100%

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))

# Left: Exact Match
bars1 = ax1.bar(labels, exact_match, color=colors)
ax1.set_title("Exp 1: Exact-Match Accuracy (Higher is Better)")
ax1.set_ylabel("Exact-Match (%)")
ax1.set_ylim(0, 100)
ax1.grid(axis='y', linestyle='--', alpha=0.7)
for bar in bars1:
    yval = bar.get_height()
    ax1.text(bar.get_x() + bar.get_width()/2, yval + 2, f"{yval:.2f}%", ha='center', fontweight='bold')

# Right: CER
bars2 = ax2.bar(labels, cer, color=colors)
ax2.set_title("Exp 1: Character Error Rate (Lower is Better)")
ax2.set_ylabel("CER (%)")
ax2.set_ylim(0, 110)
ax2.grid(axis='y', linestyle='--', alpha=0.7)
for bar in bars2:
    yval = bar.get_height()
    ax2.text(bar.get_x() + bar.get_width()/2, yval + 2, f"{yval:.2f}%", ha='center', fontweight='bold')

plt.tight_layout()
plt.savefig("assets/exp1_data_volume.png", dpi=150)
print("✅ Saved real data graph to assets/exp1_data_volume.png")
