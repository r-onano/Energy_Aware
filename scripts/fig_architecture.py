"""Draws report/figures/architecture.pdf (schematic only, no data)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

fig, ax = plt.subplots(figsize=(10, 4.2)); ax.set_xlim(0, 10); ax.set_ylim(0, 4.2); ax.axis("off")
INK, MUTED, ACC, GREY = "#1f2933", "#52606d", "#2563eb", "#9aa5b1"

def box(x, y, w, h, title, sub="", fc="#eef2ff", ec=ACC, ls="-"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc=fc, ec=ec, lw=1.3, ls=ls))
    ax.text(x + w / 2, y + h / 2 + (0.13 if sub else 0), title, ha="center", va="center", fontsize=10, color=INK, weight="bold")
    if sub:
        ax.text(x + w / 2, y + h / 2 - 0.2, sub, ha="center", va="center", fontsize=7.5, color=MUTED)

def arrow(x1, y1, x2, y2, ls="-", c=INK, text="", tx=0, ty=0.12):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="-|>", lw=1.2, color=c, ls=ls))
    if text:
        ax.text((x1 + x2) / 2 + tx, (y1 + y2) / 2 + ty, text, ha="center", fontsize=7.5, color=MUTED)

box(0.1, 2.5, 1.5, 0.9, "Camera", "frame $x_t$ @10 Hz", fc="#f5f7fa", ec=GREY)
box(2.2, 2.5, 1.9, 0.9, "Policy $\\pi$", "fixed / per-frame /\nheuristic / MDP table")
box(4.7, 2.3, 2.3, 1.3, "Detector pool (GPU)", "YOLO n | s | m | l resident\nSKIP: $D_t = D_{t-1}$ (re-published)")
box(7.6, 2.5, 2.2, 0.9, "Downstream", "tracking / planning", fc="#f5f7fa", ec=GREY)
box(4.7, 0.95, 2.3, 0.85, "Observation", "$s_{t+1}=(b_{t+1},k_{t+1},a_t)$\nfrom published output $D_t$")
box(7.6, 0.95, 2.2, 0.85, "Monitor", "NVML energy, latency,\nJSONL decision log", fc="#ecfdf5", ec="#059669")
box(0.1, 0.2, 3.6, 1.1, "Offline (training sequences only)", "classifier / MDP $\\hat P,\\hat c$ from cached\ndetections; GT only for costs & scoring",
    fc="#f5f7fa", ec=GREY, ls="--")
arrow(1.6, 2.95, 2.2, 2.95, text="$x_t$ (image stats,\nper-frame only)", ty=0.15)
arrow(4.1, 2.95, 4.7, 2.95, text="$a_t$")
arrow(7.0, 2.95, 7.6, 2.95, text="$D_t$")
arrow(5.85, 2.3, 5.85, 1.8)
arrow(4.7, 1.37, 3.15, 2.5, text="$s_{t+1}$", tx=-0.25, ty=-0.05)
arrow(7.0, 1.37, 7.6, 1.37)
arrow(2.5, 1.3, 2.9, 2.5, ls="--", c=GREY)
fig.tight_layout(); fig.savefig("report/figures/architecture.pdf"); print("ok")
