"""Plot three-seed effects, single-head sensitivity and Luong training diagnostics."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.lines import Line2D

BLUE, RED, INK = '#087e8b','#c45326','#142c40'
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,
                     'axes.spines.left':False,'axes.spines.bottom':False,'axes.titleweight':'bold',
                     'axes.titlelocation':'left','text.color':INK,'axes.labelcolor':INK,
                     'xtick.color':INK,'ytick.color':INK,'axes.edgecolor':'#cbd7dc',
                     'xtick.major.size':0,'ytick.major.size':0,'axes.axisbelow':True})


def data(path):
    with path.open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def finish(fig,path):
    fig.savefig(path,dpi=185,bbox_inches='tight',pad_inches=.22,facecolor='white')
    plt.close(fig)


def head_plot(out):
    rows=data(out/'heads.csv')
    fig,axes=plt.subplots(1,3,figsize=(11,6),sharey=True)
    colors=LinearSegmentedColormap.from_list('effects',[BLUE,'#faf9f5','#d88a46','#922b22'])
    vals=np.array([float(r['drop']) for r in rows]).reshape(3,9,4)
    norm=TwoSlopeNorm(0,min(-.1,vals.min()),max(.1,vals.max()))
    for seed,ax,z in zip([42,43,44],axes,vals):
        im=ax.imshow(z,aspect='auto',norm=norm,cmap=colors)
        for (i,j),v in np.ndenumerate(z):
            ax.text(j,i,f'{v:+.2f}',ha='center',va='center',color='white' if norm(v)>.83 or norm(v)<.15 else INK)
        for y in [2.5,5.5]:
            ax.axhline(y,color='white',lw=3)
        ax.set_xticks(range(4),['H1','H2','H3','H4'])
        ax.set_title(f'Seed {seed}',pad=9)
    axes[0].set_yticks(range(9),[f'{k}  L{i}' for k in ['Encoder self','Decoder self','Cross'] for i in [1,2,3]])
    fig.subplots_adjust(wspace=.09,top=.81,bottom=.12)
    fig.text(.125,.945,'How much BLEU-4 is lost when one head is muted?',fontsize=16,weight='bold')
    fig.text(.125,.888,'Validation  /  1,014 sentences  /  Positive values indicate damage. Head numbers are local to each seed.')
    fig.colorbar(im,ax=axes,shrink=.86,pad=.03,label='Baseline minus masked BLEU-4')
    finish(fig,out/'heads.png')


def luong_plot(out):
    rows=data(out/'luong.csv')
    fig,axes=plt.subplots(3,3,figsize=(12,8.7))
    series=[('bleu4','Validation BLEU-4'),('valid_nll','Validation NLL'),('zero_delta','NLL increase without context'),
            ('variance','Score variance (log scale)'),('entropy','Normalized entropy'),('boundary','BOS / EOS peak rate'),
            ('peak','Mean peak probability'),('key_grad','Key gradient norm'),('grad','Global gradient norm')]
    for ax,(field,title) in zip(axes.flat,series):
        for kind,color in [('luong_raw',RED),('luong_scaled',BLUE)]:
            v=np.array([float(r[field]) for r in rows if r['name']==kind]).reshape(3,20)
            t=np.arange(1,21)
            for x in v:
                ax.plot(t,x,lw=.9,alpha=.25,color=color)
            ax.plot(t,v.mean(0),lw=2.2,color=color)
        if field=='variance':
            ax.set_yscale('log')
        ax.set_xticks([1,5,10,15,20])
        ax.set_title(title,fontsize=11)
        ax.grid(axis='y',color='#dfe6ea')
    fig.subplots_adjust(wspace=.28,hspace=.48,top=.845)
    fig.text(.125,.946,'Luong attention over 20 epochs',fontsize=17,weight='bold')
    fig.text(.125,.9,'Heavy lines show three-seed means. Thin lines show individual training runs.')
    fig.legend([Line2D([],[],color=c,lw=3) for c in (RED,BLUE)],['Unscaled','Scaled'],frameon=False,
               ncol=2,loc='upper right',bbox_to_anchor=(.91,.982))
    finish(fig,out/'luong.png')


def differences(out):
    effects=json.loads((out/'paired.json').read_text(encoding='utf8'))['comparisons']
    names=['Scaled − raw Luong','LSTM − GRU','Pre-LN − GRU','Pre-LN − Post-LN',
           'BPE − word','Shared − unshared','Smoothing − none','Large − standard',
           'BiGRU selected − greedy','BiGRU − Transformer, greedy',
           'BiGRU − Transformer, selected','BiGRU − word attention, selected']
    fig,ax=plt.subplots(figsize=(9.7,6.1))
    ax.axvline(0,color=INK,lw=.9)
    for i,d in enumerate(effects.values()):
        c=BLUE if d['low']>0 else RED if d['high']<0 else '#657789'
        ax.plot([d['low'],d['high']],[i,i],lw=3,color=c,solid_capstyle='round')
        ax.scatter(d['delta'],i,color=c,s=45,zorder=3)
        ax.scatter(d['by_seed'],[i+.17]*3,marker='|',color=INK,s=35)
        ax.text(1.02,i,f"{d['delta']:+.2f}   [{d['low']:+.2f}, {d['high']:+.2f}]",
                va='center',fontsize=9,transform=ax.get_yaxis_transform())
    ax.set_yticks(range(len(names)),names)
    ax.invert_yaxis()
    ax.grid(axis='x',color='#dfe6ea')
    ax.set_xlabel('Test BLEU-4 difference',labelpad=8)
    ax.set_title('Paired changes across 1,000 test sentences',pad=30,fontsize=15)
    ax.text(0,1.02,'95% paired sentence bootstrap intervals   /   ticks show individual seeds',transform=ax.transAxes)
    finish(fig,out/'paired.png')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    out=p.parse_args().out
    head_plot(out)
    luong_plot(out)
    differences(out)
