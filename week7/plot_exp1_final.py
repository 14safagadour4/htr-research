import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

labels = ['25% Data\n(75k imgs)', '100% Data\n(330k imgs)']
train_loss = [2.4018, 0.9958]
exact_match = [0.00, 70.19]

# Red for the failed 25% run, Green for the successful 100% run
colors = ['#d9534f', '#5cb85c'] 

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))

# --- Left Graph: Train Loss ---
bars1 = ax1.bar(labels, train_loss, color=colors)
ax1.set_title("Exp 1: Final Train Loss (Lower is Better)", fontsize=11)
ax1.set_ylabel("Loss")
ax1.set_ylim(0, 3.0) # Set max to 3.0 so the 2.40 bar is clearly visible
ax1.grid(axis='y', linestyle='--', alpha=0.7)
for bar in bars1:
    yval = bar.get_height()
    ax1.text(bar.get_x() + bar.get_width()/2, yval + 0.1, f"{yval:.4f}", ha='center', fontweight='bold')

# --- Right Graph: Exact-Match ---
bars2 = ax2.bar(labels, exact_match, color=colors)
ax2.set_title("Exp 1: Exact-Match Accuracy (Higher is Better)", fontsize=11)
ax2.set_ylabel("Exact-Match (%)")
ax2.set_ylim(0, 100)
ax2.grid(axis='y', linestyle='--', alpha=0.7)
for bar in bars2:
    yval = bar.get_height()
    ax2.text(bar.get_x() + bar.get_width()/2, yval + 2, f"{yval:.2f}%", ha='center', fontweight='bold')

plt.tight_layout()
plt.savefig("assets/exp1_data_volume_fixed.png", dpi=150)
print("✅ Saved fixed graph.")
