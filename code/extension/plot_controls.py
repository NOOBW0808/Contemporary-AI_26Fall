"""Export printable control plots from the measured runs."""
import argparse
from pathlib import Path
import csv
from statistics import mean
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from fit import ROOT,read

COLORS = ("#116c80","#c15c23","#4b569c","#736477","#328867")


def table(path):
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def axes(ax, title):
    ax.set_title(title,loc="left",weight="bold",pad=12,fontsize=12)
    ax.spines[["top","right","left"]].set_visible(False)
    ax.grid(axis="y",color="#dce3ec")
    ax.set_axisbelow(True)
    ax.tick_params(length=0,pad=6)


def plots(out, standalone=False):
    fig, panels = plt.subplots(2,2,figsize=(11,7.6),layout="constrained")
    groups = [("Multiplicative attention",["luong_raw","luong_scaled"]),
              ("Matched parameter budget",["gru","lstm","pre","post"]),
              ("Tokenization and sharing",["bpe","word","unshared"]),
              ("Label smoothing and capacity",["bpe","unsmoothed","large"])]
    for ax,(title,names) in zip(panels.flat,groups):
        axes(ax,title)
        for color,name in zip(COLORS,names):
            rows = read(out/f"{name}_42/lock.json")["history"]
            ax.plot([r["epoch"] for r in rows],[r["valid"]["nll"] for r in rows],
                    label=name,linewidth=2,color=color)
        ax.set(xticks=[1,5,10,15,20],xlabel="Epoch",ylabel="Validation NLL / token")
        ax.legend(frameon=False,fontsize=9)
    fig.suptitle("Validation trajectories   /   seed 42",fontsize=16,weight="bold")
    fig.savefig(out/"trajectories.png",dpi=170)
    plt.close(fig)
    fig,panels=plt.subplots(1,3,figsize=(11,3.9),layout="constrained")
    rows=table(out/"controls.csv")
    for ax,(metric,title,scale) in zip(panels,[("boundary","Boundary peaks (%)",100),
                                          ("zero_delta","NLL rise without context",1),("BLEU-4","Test BLEU-4",1)]):
        axes(ax,title)
        for seed in (42,43,44):
            values=[float(next(r[metric] for r in rows if r["name"]==n and int(r["seed"])==seed))*scale
                    for n in ("luong_raw","luong_scaled")]
            ax.plot([0,1],values,"o-",label=str(seed),color=COLORS[seed-42],linewidth=2)
        ax.set_xticks([0,1],["Raw","Scaled"])
        ax.set_xlim(-.25,1.25)
        ax.set_ylim(bottom=0)
    panels[0].legend(loc="best",frameon=False,fontsize=9)
    fig.suptitle("Luong attention   /   matched seeds",weight="bold",fontsize=15)
    fig.savefig(out/"luong.png",dpi=180)
    plt.close(fig)
    if standalone:
        return
    errors=table(out/"errors.csv")
    fig,panels=plt.subplots(1,2,figsize=(10,4.3),layout="constrained")
    families=["rnn","rnn_attention","transformer","joint","ensemble"]
    for ax,(metric,title) in zip(panels,[("rare_recall","Rare reference words recovered (%)"),
                                      ("repeated","Sentences with repeated trigrams / 1,000")]):
        axes(ax,title)
        values=[mean(float(r[metric]) for r in errors if r["system"].rsplit("_",1)[0]==family)
                for family in families]
        bars=ax.bar(range(5),values,color=COLORS,width=.64)
        ax.bar_label(bars,fmt="%.1f",padding=4)
        ax.set_ylim(0,max(values)*1.18)
        ax.set_xticks(range(5),["GRU","Attn GRU","Word TF","BPE TF","Ensemble"],rotation=20)
    fig.savefig(out/"errors.png",dpi=170)
    plt.close(fig)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,default=ROOT/"results/controls")
    p.add_argument("--standalone",action="store_true")
    a = p.parse_args()
    plots(a.out, a.standalone)
