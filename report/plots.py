"""用项目数据生成可缩放的报告插图。"""
from replay import HERE, rows, read, game_trace
from src.search.question1 import MAZE_SAMPLE
from src.search.grid_search import astar, manhattan,zero_heuristic
from collections import Counter
import json,sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np

ink,blue,green,red,gray,pale='#16334b','#38659c','#087d76','#c1512d','#61788d','#dce6ed'
plt.rcParams.update({'font.family':'Microsoft YaHei','font.size':12,'text.color':ink,
 'axes.labelcolor':ink,'axes.edgecolor':pale,'xtick.color':gray,'ytick.color':gray,
 'axes.spines.right':False,'axes.spines.top':False,'axes.titleweight':'bold','axes.titlepad':10,
 'svg.hashsalt':'search','axes.axisbelow':True,'xtick.major.size':0,'ytick.major.size':0})
folder=HERE/'figures'
folder.mkdir(exist_ok=True)
def finish(name):
    plt.savefig(folder/(name+'.svg'),bbox_inches='tight',pad_inches=.12,metadata={'Date':None})
    plt.close()

def grid(ax,data,trace,path,weighted=False):
    ax.set_aspect('equal')
    ax.set(xlim=(-.5,4.5),ylim=(4.5,-.5),xticks=range(5),yticks=range(5))
    ax.xaxis.tick_top()
    for i,row in enumerate(data):
        for j,v in enumerate(row):
            bg=ink if v=='X' else '#d9efec' if (i,j) in trace else '#f2f5f7'
            if weighted and v=='8': bg='#f8ddd2'
            ax.add_patch(Rectangle((j-.5,i-.5),1,1,fc=bg,ec='white',lw=2))
    ax.plot([j for i,j in path],[i for i,j in path],color=green,lw=3)
    for i,row in enumerate(data):
        for j,v in enumerate(row):
            t=v if weighted else trace.get((i,j),'')
            if t!='':
                ax.text(j,i,t,ha='center',va='center',fontweight='bold',color=ink,
                        bbox=dict(boxstyle='circle,pad=0.18',fc='white' if (i,j) in path else 'none',
                                  ec=red if v=='E' else 'none',lw=2))
    for s in ax.spines.values():s.set_visible(False)

def maps():
    f,axs=plt.subplots(1,3,figsize=(11.5,3.05),layout='constrained')
    costs=[[1 if ch!='X' else None for ch in r] for r in MAZE_SAMPLE]
    for ax,(func,mode,title,count) in zip(axs,[(zero_heuristic,'fifo','零启发',15),(manhattan,'fifo','曼哈顿 · FIFO',13),(manhattan,'small_h','曼哈顿 · 小 h',7)]):
        seen={}
        def watch(frame,event,val):
            if frame.f_code.co_name=='_astar_search' and event=='line':
                d=frame.f_locals
                if 'current' in d:seen.setdefault(d['current'],len(seen)+1)
            return watch
        old=sys.gettrace()
        try:
            sys.settrace(watch)
            sol=astar(costs,(0,0),(3,4),func,tie_break=mode)
        finally:sys.settrace(old)
        assert len(seen)==count+1
        grid(ax,MAZE_SAMPLE,seen,sol.path)
        ax.set_title(f'{title}   ·   {count} 次扩展',fontsize=13)
    finish('maze')
    data=json.loads(read('weighted_cost/weighted_cost_data.json'))['metadata']
    steps=rows('weighted_cost/weighted_cost_steps.csv')
    f,(a,b)=plt.subplots(1,2,figsize=(11.5,3.65),width_ratios=(1,1.9),layout='constrained')
    path=list(map(tuple,data['path']))
    grid(a,data['grid'],path,path,True)
    x=np.arange(len(steps))
    y=[int(r['cumulative_cost']) for r in steps]
    b.bar(x,[int(r['added_cost']) for r in steps],width=.58,color='#9ec5df',label='本步支付')
    b.plot(x,y,'o-',lw=2.8,color=green,label='累计费用')
    for i,w in enumerate(y): b.text(i,w+.35,w,ha='center',color=green,weight='bold')
    b.annotate('进入 E 加 0',(8,7),(6.75,4.4),arrowprops={'arrowstyle':'->','color':red},color=red)
    b.set(xticks=x,ylim=(0,8.4),xlabel='步数',ylabel='费用')
    b.grid(axis='y',color=pale)
    b.legend(loc='upper left',frameon=False)
    finish('cost')

def tree(ax,leaves,skips,title,official=False):
    ax.axis('off')
    ax.set(xlim=(-.65,7.65),ylim=(3.4,-.48))
    vals=[leaves]
    for func in (max,min,max):
        v=vals[0]
        vals.insert(0,[func(v[i:i+2]) for i in range(0,len(v),2)])
    def pos(k,i):return (i+.5)*8/2**k-.5
    for k,v in enumerate(vals):
        for i,z in enumerate(v):
            x=pos(k,i)
            skip=(k,i) in skips
            if k:
                ax.plot([pos(k-1,i//2),x],[k-1,k],ls='--' if skip else '-',color=(red if official else '#9aadb8') if skip else '#8aa2b5',lw=1.9,zorder=0)
            col=red if skip and official else '#a1afba' if skip else green if k%2==0 else blue
            ax.text(x,k,str(z),ha='center',va='center',weight='bold',color=col if skip or k==3 else 'white',
               bbox=dict(boxstyle='round,pad=.32',fc='white' if skip or k==3 else col,ec=col,lw=1.5),fontsize=14)
    ax.set_title(title,fontsize=14,pad=1)
    if official:
        for i,t in enumerate(['MAX','MIN','MAX','叶值']):ax.text(-.58,i,t,va='center',ha='right',color=gray)
        ax.text(.15,.98,'β 降到 5',color=blue,va='center')
        ax.text(2.78,1.98,'返回 ≥ 6',color=red,va='center')
        ax.text(3.2,2.60,'跳过',color=red)
def trees():
    f,a=plt.subplots(figsize=(11.5,3.05))
    tree(a,[3,5,6,9,6,9,1,2],{(3,3)},'',True)
    finish('tree')
    f,axes=plt.subplots(1,2,figsize=(11.5,2.6),layout='constrained')
    for a,t,s in zip(axes,['正序   ·   11 次调用','逆序   ·   15 次调用'],[{(3,3),(2,3),(3,6),(3,7)},set()]):
        tree(a,[8,9,9,10,2,3,10,11],s,t)
    finish('orders')

def comparisons():
    rs=rows('research/tie_break.csv')
    f,a=plt.subplots(figsize=(11.5,2.7),layout='constrained')
    labs=['官方样例','开放图','交错墙']
    for j,lab,col in [(0,'fifo',blue),(1,'small_h',green)]:
        for i,mapname in enumerate(labs):
            def num(m):return int(next(r['expanded'] for r in rs if r['scenario']==mapname and r['method']=='manhattan_'+m))
            y=i*3+j
            w=num(lab)/num('fifo')
            a.barh(y,w,height=.78,color=col)
            a.text(w+.018,y,num(lab),va='center',weight='bold',color=col)
    a.set(xlim=(0,1.14),yticks=[0,1,3,4,6,7],yticklabels=[x+'   '+m for x in ['迷宫','开放','隔墙'] for m in ['FIFO','小 h']],xticks=[0,.25,.5,.75,1],xticklabels=['0','25%','50%','75%','100%'])
    a.invert_yaxis()
    a.grid(axis='x',color=pale)
    finish('tie')
    rs=rows('research/heldout.csv')
    f,a=plt.subplots(figsize=(11.5,4.05),layout='constrained')
    for i,h in enumerate(['4','6','8']):
        for j,(k,c) in enumerate(zip(['open','walls','weighted'],[blue,green,red])):
            x=sorted(float(r['paired_speedup']) for r in rs if r['method']=='收益排序+置换表' and r['depth']==h and r['kind']==k)
            assert len(x)==4
            a.scatter(x,i*4+j+np.array([-.22,.11,-.07,.23]),s=72,color=c,edgecolor='white',lw=1,marker=['o','s','D'][j])
    a.axvline(1,color=ink,ls='--',lw=1.5)
    for y in (3,7):a.axhline(y,color=pale)
    a.set(yticks=[i*4+j for i in range(3) for j in range(3)],yticklabels=[f'H = {h}    '+k for h in [4,6,8] for k in ['开放','隔墙','加权']],xlim=(.76,1.56),xlabel='配对加速比 S（纯收益序耗时 / 加表耗时）',ylim=(10.7,-.7))
    a.grid(axis='x',color=pale)
    finish('paired')
    rs=[r for r in rows('research/cache_ablation.csv') if r['targets']=='8']
    f,ax=plt.subplots(1,2,figsize=(11.5,3.15),layout='constrained')
    for a,key,lab in zip(ax,['calls','ms'],['递归调用 / 次','中位耗时 / ms']):
        x=[float(r[key]) for r in rs]
        a.set(yticks=range(5),yticklabels=['无表','禁用命中','仅精确值','仅上下界','全部类型'],xlim=(0,max(x)*1.29))
        a.barh(range(5),x,color=[gray,red,blue,'#52aaa4',green],height=.58)
        a.axvline(x[0],ls='--',lw=1.5,color=ink)
        a.invert_yaxis()
        a.set_title(lab,fontsize=14)
        for i,z in enumerate(x):a.text(z+max(x)*.025,i,f'{z:g}' if key=='calls' else f'{z:.5f}',va='center',fontsize=11,bbox=dict(fc='white',ec='none',pad=.5))
    finish('cache')

def bounds():
    f,axs=plt.subplots(1,2,figsize=(11.5,2),layout='constrained')
    for ax,(s,lo,hi,flag,v,_,_) in zip(axs,game_trace(json.loads(read('followup/cases.json'))[0])):
        lower=flag=='LOWER'
        ax.set(xlim=(-6.4,5.4),ylim=(-.55,1.9),yticks=[],xticks=range(-6,6))
        ax.set_title(f'{s[0]}、{s[1]}   ·   {flag} = {v}',fontsize=14)
        ax.plot([lo,hi],[1,1],lw=6,c=blue,solid_capstyle='round')
        for x,t in [(lo,'α'),(hi,'β')]:
            ax.text(x,1.2,f'{t} = {x}',ha='center')
            ax.axvline(x,ymin=.17,ymax=.64,color=gray,ls=':')
        ax.annotate('',(v,0),(lo if lower else hi,0),arrowprops=dict(arrowstyle='-|>',color=red,lw=2.5))
        ax.text((lo+hi)/2,.23,'α 提高到 4' if lower else 'β 降到 −5',color=red,ha='center')
        ax.spines['left'].set_visible(False)
    finish('bounds')
def counter():
    hist=Counter(int(r['delta']) for r in rows('followup/value_grid.csv'))
    f,(a,b)=plt.subplots(1,2,figsize=(11.5,3.8),width_ratios=(1.9,1),layout='constrained')
    for ax,xs,title in [(a,range(-34,10),'全部面值组合'),(b,range(1,10),'多搜的 226 组')]:
        ax.bar(xs,[hist[x] for x in xs],color=[green if x<0 else gray if x==0 else red for x in xs])
        ax.set(xlabel='调用增量 Δ / 次',ylabel='组合数')
        ax.set_title(title,fontsize=14)
        ax.grid(axis='y',color=pale)
    a.set(xticks=[-34,-30,-25,-20,-15,-10,-5,0,5,9],ylim=(0,3500))
    a.text(-10,3120,'3,040',ha='center',color=green)
    b.set(xticks=range(1,10),ylim=(0,93))
    for x in range(1,10):b.text(x,hist[x]+1.6,hist[x],ha='center',color=red)
    finish('delta')
    tr=json.loads(read('research/ordering_traces.json'))['counterexample']
    f,a=plt.subplots(figsize=(11.5,3.35),layout='constrained')
    a.axis('off')
    a.set(xlim=(-1.52,9.13),ylim=(3.6,-1.16))
    for x,t in [(1.68,'访问顺序与进入前的根 α'),(6.0,'各首步的子树调用次数'),(8.65,'含根')]:
        a.text(x,-.85,t,ha='center',va='center',weight='bold',fontsize=14)
    for j in range(4):
        a.text(j*1.04,-.43,f'第 {j+1} 项',ha='center',color=gray)
        a.text(4.67+j*.89,-.43,f'T{j+1}',ha='center',color=gray)
    for i,(k,lab) in enumerate(zip(['input/input','greedy/input','input/greedy','greedy/greedy'],['都原序','仅根排序','仅内部排序','全层排序'])):
        a.text(-.62,i,lab,ha='right',va='center',weight='bold')
        vals=tr[k]
        for j,r in enumerate(vals):
            val=r['alpha_in'] if r['alpha_in'] is not None else '−∞'
            x=j*1.04
            a.text(x,i,r['target']+'\nα = '+str(val),color=red if r['target']=='T4' else ink,va='center',ha='center',fontsize=12)
            if j<3:a.text(x+.52,i,'→',ha='center',va='center',color=gray)
        for j,r in enumerate(sorted(vals,key=lambda r:r['target'])):
            x=4.67+j*.89
            a.add_patch(Rectangle((x-.4,i-.375),.8,.75,color=red if j==3 and r['calls']==12 else green if r['calls']==11 else '#e8f0f4'))
            a.text(x,i,r['calls'],ha='center',va='center',weight='bold',color='white' if r['calls']==11 or j==3 and r['calls']==12 else ink)
        a.text(8.65,i,1+sum(r['calls'] for r in vals),va='center',ha='center',weight='bold',fontsize=15)
        a.axhline(i+.5,color=pale)
    finish('trace')
def draw():
    maps()
    trees()
    comparisons()
    bounds()
    counter()
if __name__=='__main__':draw()
