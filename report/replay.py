"""重放论文中的窗口和访问计数，不改动计时文件。"""
from pathlib import Path
import csv, json, sys, math
from collections import Counter
from statistics import geometric_mean, median

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from src.search.variants import search_variant, extension_scenario
from experiments.run_followup import root_values, GREEDY, SELECTED

def read(name):
    return (ROOT/'results'/name).read_text(encoding='utf-8-sig')

def rows(name):
    return list(csv.DictReader(read(name).splitlines()))

def game_trace(case):
    # 只观察 visit 的返回，不把插桩运行混进耗时。
    cuts = []
    def observe(frame,event,value):
        if frame.f_code.co_name != 'visit' or frame.f_globals.get('__name__')!='src.search.variants':
            return
        if event=='return':
            loc = frame.f_locals
            e = loc.get('cached')
            if e and e.bound!='EXACT' and 'move_list' not in loc:
                cuts.append([loc['key'],loc['original_alpha'],loc['original_beta'],e.bound,e.value,loc['alpha'],loc['beta']])
        return observe
    old = sys.gettrace()
    try:
        sys.settrace(observe)
        result = search_variant(list(case['values']),case['values'],case['distances'],8,SELECTED,tt_move_first=False)
    finally:
        sys.settrace(old)
    s=result.stats
    assert (s.calls,s.tt_hits,s.lower_hits,s.upper_hits,s.bound_cutoffs,len(cuts))==(1201,428,111,272,299,299)
    return [next(c for c in cuts if c[3]==flag and all(math.isfinite(i) for i in c[1:3]) and c[0][-1]>=2) for flag in ('LOWER','UPPER')]

def check():
    cases=json.loads(read('followup/cases.json'))
    print('cuts',game_trace(cases[0]))
    c=cases[0]
    v,d=c['values'],c['distances']
    for p,q in [('T1','T2'),('T2','T1')]:
        print(p,q,[v[p]-d['A'][p],d['B'][q]-v[q],v['T3']-d[p]['T3'],d[q]['T4']-v['T4']])
    print('future',search_variant(list(v)[4:],v,d,4,'Minimax',start_a='T3',start_b='T4'))
    n,v,d=extension_scenario(4)
    grid=rows('followup/value_grid.csv')
    unique=[]
    assert len({tuple(r[t] for t in n) for r in grid})==12**4
    for r in grid:
        assert int(r['delta'])==int(r['sorted_calls'])-int(r['original_calls'])
        gains={t:int(r[t])-d['A'][t] for t in n}
        first=[t for t in n if gains[t]==max(gains.values())]
        if len(first)==1 and '|' not in r['optimal'] and r['optimal']!=first[0]:
            unique.append(int(r['delta']))
    print('filtered',len(unique),max(unique),unique.count(max(unique)),sum(x>0 for x in unique))
    v=dict(zip(n,[11,5,1,10]))
    print('T1 responses')
    for b in n[1:]:
        print(b,v[b]-d['B'][b],[(a, v[a]-d['T1'][a], 1-v[b]+d['B'][b]+v[a]-d['T1'][a]-v[z]+d[b][z]) for a in n[1:] for z in n[1:] if len({a,b,z})==3])
    for row in rows('research/ordering_factorial.csv'):
        v={t:int(row[t]) for t in n}
        trace=[]
        result=search_variant(n,v,d,4,'Alpha-Beta',root_order=row['root_order'],internal_order=row['internal_order'],root_trace=trace)
        assert result.stats.calls==int(row['calls']) and result.best_value==max(root_values(n,v,d,4).values())==int(row['value'])
        assert all(x['calls']==int(row[x['target']+'_calls']) for x in trace)
    raw=rows('followup/heldout_raw.csv')
    for h in ['4','6','8']:
        ratios=[]
        wins=0
        for case in cases:
            def times(method):
                return {r['round']:int(r['ns']) for r in raw if r['method']==method and r['depth']==h and int(r['seed'])==case['seed']}
            a,b=times(GREEDY),times(SELECTED)
            assert len(a)==len(b)==11
            ratios.append(geometric_mean(a[i]/b[i] for i in a))
            wins+=median(a.values())>median(b.values())
            if h=='6' and case==cases[0]:
                print('paired',[(i,a[i],b[i]) for i in a])
        print(h,min(ratios),max(ratios),geometric_mean(ratios),sum(t>1 for t in ratios),wins)
if __name__=='__main__':
    check()
