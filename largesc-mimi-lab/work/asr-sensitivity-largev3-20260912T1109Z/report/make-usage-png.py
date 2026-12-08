"""Version PNG del grafico de uso de la VM (misma paleta validada que uso-vm.html)."""
import json, os, pathlib, datetime
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

T = pathlib.Path(os.environ["TEMP"])
HERE = pathlib.Path(__file__).resolve().parent
d = json.loads((T / "vm-usage.json").read_text(encoding="utf-8"))

SURFACE, INK, INK2, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#8a8880", "#e7e6e2"
GPU_C, CPU_C, BAND = "#2a78d6", "#eb6834", "#f1f0ec"
BLOCK_LABEL = {"p1_validation": "F1 val.", "p1_campaign": "F1 campaña", "p2a_validation": "2A val.",
               "p2a_private": "2A priv.", "p2b_lossy": "2B-Lite pérdidas", "p2c_diagnostic": "2C diag.",
               "p2c_main": "2C principal"}

def ts(s):
    return datetime.datetime.strptime(s, "%Y-%m-%dT%H:%MZ")

GPU = d["gpu"][:-1]  # el ultimo minuto suele estar incompleto y falsearia una caida
gx = [ts(r["t"]) for r in GPU]; gy = [r["gpu"] for r in GPU]
cx = [ts(r["t"]) for r in d["cpu"]]; cy = [r["avg"] for r in d["cpu"]]

spans, order = {}, []
for r in GPU:
    for b in r["blocks"].split("|"):
        if b not in spans:
            spans[b] = [ts(r["t"]), ts(r["t"])]; order.append(b)
        spans[b][1] = ts(r["t"])

fig, (ax, axb) = plt.subplots(2, 1, figsize=(11.2, 4.9), dpi=170, sharex=True,
                              gridspec_kw={"height_ratios": [16, 1], "hspace": 0.30})
for a in (fig, ax, axb):
    try:
        a.set_facecolor(SURFACE)
    except AttributeError:
        a.patch.set_facecolor(SURFACE)

ax.set_ylim(0, 104); ax.set_yticks([0, 25, 50, 75, 100])
ax.set_yticklabels([f"{v}%" for v in (0, 25, 50, 75, 100)], color=MUTED, fontsize=9)
ax.grid(axis="y", color=GRID, lw=0.9); ax.set_axisbelow(True)
for s in ("top", "right", "left"):
    ax.spines[s].set_visible(False)
ax.spines["bottom"].set_color("#c9c7c1")
ax.plot(gx, gy, color=GPU_C, lw=2, solid_capstyle="round", zorder=3)
ax.plot(cx, cy, color=CPU_C, lw=2, solid_capstyle="round", zorder=3)
ax.annotate("GPU", (gx[-1], gy[-1]), xytext=(7, 0), textcoords="offset points",
            color=GPU_C, fontsize=10.5, fontweight="600", va="center")
ax.annotate("CPU", (cx[-1], cy[-1]), xytext=(7, 0), textcoords="offset points",
            color=CPU_C, fontsize=10.5, fontweight="600", va="center")

# franja de bloques
axb.set_ylim(0, 1); axb.set_yticks([])
for s in ("top", "right", "left", "bottom"):
    axb.spines[s].set_visible(False)
for b in order:
    if b not in BLOCK_LABEL:
        continue
    t0, t1 = spans[b]
    axb.axvspan(t0, t1, ymin=0.08, ymax=0.92, color=BAND, lw=0)
    if (t1 - t0).total_seconds() > 600:
        axb.text(t0 + (t1 - t0) / 2, 0.5, BLOCK_LABEL[b], ha="center", va="center",
                 fontsize=8, color=MUTED)
axb.xaxis.set_major_locator(mdates.MinuteLocator(byminute=range(0, 60, 20)))
axb.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
axb.tick_params(colors=MUTED, labelsize=9, length=3)

ax.set_title("Uso de la VM durante la sensibilidad ASR con Whisper large-v3",
             color=INK, fontsize=13, fontweight="600", loc="left", pad=40)
ax.text(0, 1.075, "g6.2xlarge (8 vCPU, NVIDIA L4), eu-south-2 · 12 de septiembre de 2026, hora UTC",
        transform=ax.transAxes, color=INK2, fontsize=9.5)
ax.text(0, 1.018, "GPU ocupada (reconstruida del tiempo de cada transcripción, 1 min)   ·   "
                  "CPU media de CloudWatch (5 min, 8 vCPU)",
        transform=ax.transAxes, color=MUTED, fontsize=8.5)
out = HERE / "uso-vm.png"
fig.savefig(out, facecolor=SURFACE, bbox_inches="tight")
print("escrito", out)
