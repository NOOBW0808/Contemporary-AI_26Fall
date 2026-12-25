"""Publication figures from depth.build(). The CSV audit is independent of matplotlib."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE, RED, GRAY = "#006C79", "#BB4A25", "#50647B"


def save(fig, path):
    for ax in fig.axes:
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#DEE5EB", lw=.6)
        ax.tick_params(length=0, pad=6)
        ax.spines[["top","right","left"]].set_visible(False)
        ax.spines["bottom"].set_color("#C4D2DC")
    fig.savefig(path, dpi=190, bbox_inches="tight", pad_inches=.2)
    plt.close(fig)


def mechanism(data, out):
    fig, axes = plt.subplots(2, 3, sharey="row", figsize=(12, 6), layout="constrained")
    for col, r in enumerate(data["luong"]):
        a, b = axes[:,col]
        for kind, color in (("raw", RED), ("scaled", BLUE)):
            series = [x for x in data["curves"] if x["name"]=="luong_"+kind and x["seed"]==r["seed"]]
            for ax, field in ((a,"valid"), (b,"grad")):
                ax.plot([x["epoch"] for x in series], [x[field] for x in series],
                        color=color, lw=2, label=kind.capitalize())
                ax.set_xticks([1,5,10,15,20])
        a.set(title=f"Seed {r['seed']}     /     {r['delta']:+.2f} test BLEU", ylim=None)
        b.set(xlabel="Epoch", ylim=None)
        if not col:
            a.set_ylabel("Validation NLL")
            a.legend(frameon=False)
            b.set_ylabel("Mean pre-clip gradient norm")
    fig.suptitle("Luong attention    /    identical scale across seeds within each row", x=.01, ha="left")
    save(fig, out/"luong.png")


def forest(data, out):
    fig, axes = plt.subplots(2, 1, figsize=(10,7.8), height_ratios=[8,5], layout="constrained")
    labels = {"luong_scaled minus luong_raw":"Scaled vs raw Luong", "pre minus gru":"Pre-LN vs GRU",
              "pre42 minus post":"Pre-LN vs Post-LN", "lstm minus gru42":"LSTM vs GRU",
              "bpe minus word":"BPE vs word", "bpe minus unshared":"Tied vs untied",
              "bpe minus unsmoothed":"Smoothing vs none", "large minus bpe":"Large vs standard",
              "joint minus transformer":"Joint vs word selected", "joint minus original_greedy":"Joint vs word greedy",
              "ensemble minus joint":"Ensemble vs joint", "transformer minus original_greedy":"Word selected vs greedy",
              "rnn_attention minus original_gru":"GRU attention selected vs greedy"}
    by_pair = {r["comparison"]:r for r in data["contrasts"]}
    ordered = [by_pair[key] for key in labels]
    for ax, part, title, limits in zip(axes, (slice(0,8),slice(8,None)),
            ("A    Training controls", "B    System comparisons"), ((-3,23),(-.8,6.6))):
        rows = ordered[part]
        ax.axvline(0, color=GRAY, lw=1, ls="--")
        ax.set_title(title, loc="left", pad=12)
        for i,r in enumerate(rows):
            color = GRAY if r["covers_zero"] else BLUE
            ax.plot([r["low"],r["high"]],[i,i],color=color,lw=2.3,marker="|",ms=8)
            ax.plot(r["delta"],i,"o",color=color,mfc="white" if r["left_n"]==1 else color,ms=6)
            ax.text(1.03,i,f"{r['delta']:+.2f}   [{r['low']:.2f}, {r['high']:.2f}]",
                    va="center",transform=ax.get_yaxis_transform(),fontsize=9)
        ax.set_yticks(range(len(rows)),[labels[r["comparison"]] for r in rows])
        ax.set(ylim=(len(rows)-.5,-.5),xlim=limits)
    axes[-1].set_xlabel("Test BLEU-4 difference   /   95% paired sentence intervals")
    fig.suptitle("Open dot = one left-hand system (including the ensemble)    ·    Gray = interval includes zero",
                 fontsize=11)
    save(fig, out/"effects.png")


def masking(data, out):
    fig, axes = plt.subplots(1, 2, figsize=(11.2,4.7), layout="constrained", sharey=True)
    for ax, s, title in zip(axes,data["mask_summary"],("Attention GRU","Transformer")):
        ax.axhline(0,color=GRAY,ls="--",lw=.8)
        for exact, color in ((False, RED),(True,BLUE)):
            rows = [x for x in data["masks"] if x["model"]==s["model"] and x["exact"]==exact]
            ax.scatter([x["weight"] for x in rows],[x["drop"] for x in rows],
                       s=23,alpha=.72,color=color,edgecolors="none")
        for r in data["masks"]:
            if r["model"]==s["model"] and r["index"] in (669,708):
                ax.annotate("#"+str(r["index"]), (r["weight"],r["drop"]), xytext=(-9,8),
                            textcoords="offset points",ha="right",fontsize=9,
                            bbox=dict(facecolor="white",edgecolor="none",alpha=.8,pad=1))
        ax.set(xlim=(-.03,1.04), xlabel="Peak attention among eligible words",
               title=f"{title}    /    {s['exact']} of 128 peaks match")
    axes[0].set_ylabel("Drop in log P(target) after masking peak")
    fig.suptitle("Validation, seed 42     ·     Teal = maximum drop at peak     ·     Orange = larger drop elsewhere",
                 fontsize=11)
    save(fig,out/"masking.png")


def saturation(data, out):
    fig, ax = plt.subplots(figsize=(9.4,5.3),layout="constrained")
    names = [("base","rnn","GRU"),("controls","gru","Wide GRU"),("base","transformer","Transformer"),
             ("controls","pre","Wide Pre-LN"),("extension","joint","Joint BPE (40 epochs)"),
             ("controls","bpe","BPE (20 epochs)"),("controls","large","Large BPE (20 epochs)")]
    for i,(stage,name,title) in enumerate(names):
        rows = sorted((r for r in data["runs"] if r["stage"]==stage and r["name"]==name
                       and r["usage"]!="validation only"),key=lambda r:r["seed"])
        for j,r in enumerate(rows):
            y = i+(j-(len(rows)-1)/2)*.19
            ax.plot([r["train_last5"],r["valid_last5"]],[y,y],color="#ADBECA",lw=1.1)
            ax.scatter([r["train_last5"],r["valid_last5"]],[y,y],s=26,c=[GRAY,BLUE],zorder=3)
            if len(rows)>1:
                ax.text(r["train_last5"]-.006,y,str(r["seed"]),va="center",ha="right",fontsize=7)
    ax.axvline(0,ls="--",color=RED,lw=1)
    ax.set_yticks(range(len(names)),[t for _,_,t in names])
    ax.set(ylim=(len(names)-.5,-.6),xlabel="Final NLL minus NLL five epochs earlier")
    ax.set_title("End of training     /     Gray = train     ·     Teal = validation     ·     Left of zero = falling",
                 fontsize=11,loc="left",pad=15)
    save(fig,out/"tail.png")


def render(data, out):
    with plt.rc_context({"font.family":"DejaVu Sans","font.size":10,"axes.titlesize":11,
                         "text.color":"#183349","axes.labelcolor":"#183349",
                         "xtick.color":GRAY,"ytick.color":GRAY}):
        for plot in (mechanism,forest,masking,saturation):
            plot(data,out)
