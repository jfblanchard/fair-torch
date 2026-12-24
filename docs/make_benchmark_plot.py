"""Throughput plot from the measured table in docs/VALIDATION_REPORT.md (RTX 3060)."""
import matplotlib.pyplot as plt

members = [5887, 23548, 94192]
numpy_ref = 193  # members/s, single-threaded numpy FaIR 2.2.5
modes = {
    "fp32, compiled": [2819, 7894, 16049],
    "fp32, eager": [3762, 8239, 11122],
    "fp64, compiled": [2082, 4798, 6756],
}
fig, ax = plt.subplots(figsize=(6.4, 4))
for (name, v), c in zip(modes.items(), ["#1f5fa8", "#6b9bd1", "#d17a22"]):
    ax.plot(members, [x / numpy_ref for x in v], marker="o", color=c, label=name)
ax.set_xscale("log")
ax.set_xlabel("Ensemble members per batch (7 scenarios, 1750-2300)")
ax.set_ylabel("Speedup over numpy FaIR")
ax.set_title("fair-torch throughput on an RTX 3060")
ax.spines[["top", "right"]].set_visible(False)
ax.legend(frameon=False)
fig.tight_layout()
fig.savefig("docs/throughput.png", dpi=150)
