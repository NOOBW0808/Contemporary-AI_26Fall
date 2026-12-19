"""Regenerate figures solely from the archived extension results."""
import argparse
from pathlib import Path
from statistics import mean, stdev
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from fit import ROOT, read

COLORS = ["#14625c", "#cc6433", "#435ea0"]
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                     "font.size": 10, "axes.titleweight": "bold", "axes.titlelocation": "left",
                     "axes.labelcolor": "#263444", "text.color": "#192e43",
                     "axes.spines.left": False, "axes.spines.bottom": False,
                     "xtick.major.size": 0, "ytick.major.size": 0})


def export(fig, path):
    for ax in fig.axes:
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#dfe5ea", linewidth=.7)
    fig.savefig(path, dpi=190, bbox_inches="tight")
    plt.close(fig)


def curves(out):
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), layout="constrained")
    for ax, (section, key, title) in zip(axes, [
            ("train", "nll", "Training NLL"), ("valid", "nll", "Validation NLL"),
            ("train", "grad_norm", "Gradient norm before clipping")]):
        for seed, color in zip([42,43,44], COLORS):
            log = read(out/"training"/f"joint_{seed}.json")["history"]
            series = [row[section][key] for row in log]
            ax.plot(range(1, len(log)+1), series, label=f"Seed {seed}", color=color, lw=1.7)
            if section=="valid":
                j = series.index(min(series))
                ax.scatter(j+1, series[j], color=color, s=34)
        ax.set(xlabel="Epoch", title=title)
    axes[0].legend(frameon=False)
    export(fig, out/"curves.png")


def comparison(out):
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), layout="constrained")
    policies = ["greedy","lp0.6","beam","lp1.4","mbr"]
    for ax, (group, title), color in zip(axes, [("rnn_attention_original", "Word GRU + attention"),
            ("transformer_original","Word Transformer"), ("joint_avg5","Joint BPE · avg5")], COLORS):
        scores = [read(out/"validation"/f"{group}_{s}"/"scores.json")["scores"] for s in [42,43,44]]
        vals = [[r[k]["BLEU-4"] for r in scores] for k in policies]
        y = list(map(mean, vals))
        ax.errorbar(range(5), y, yerr=list(map(stdev, vals)), capsize=4, lw=1.7, color=color, marker="o")
        for i, value in enumerate(y):
            ax.text(i, value+stdev(vals[i])+.13, f"{value:.2f}", ha="center", color=color)
        ax.set_xticks(range(5), ["Greedy","α=.6","α=1","α=1.4","MBR"])
        ax.set(xlim=(-.4,4.4), ylim=(min(y)-1.1,max(y)+1.2), title=title, ylabel="Validation BLEU-4")
    fig.supxlabel("Three seeds · mean ± sample SD · length penalties applied to the same eight final candidates", fontsize=10)
    export(fig,out/"policies.png")


def intervention(out):
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.1), layout="constrained")
    records = [read(out/f"diagnostic_{name}.json")["per_token"] for name in ("luong","rnn_attention")]
    for ax, key, title in zip(axes, ["boundary","entropy_sum","zero_delta_sum"],
                             ["Peak at BOS / EOS", "Normalized attention entropy", "NLL increase with zero context"]):
        y = [r[key] for r in records]
        ax.bar(["Luong", "Additive"], y, color=COLORS[1::-1], width=.54)
        for j, val in enumerate(y):
            ax.text(j, val+max(y)*.045, f"{val:.1%}" if key=="boundary" else f"{val:.4g}", ha="center")
        if key=="boundary":
            ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.set(title=title, ylim=(0,max(y)*1.25))
    fig.supxlabel("Seed 42 · validation · teacher forcing · target vocabulary tokens only", fontsize=10)
    export(fig, out/"attention.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT/"results/extension")
    out = parser.parse_args().out
    curves(out)
    comparison(out)
    intervention(out)
