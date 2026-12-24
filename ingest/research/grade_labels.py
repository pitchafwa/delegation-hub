"""How have the Trades page's other labels done against players at the same league price, and where do Today's Sell high tags come from? (2026-12-24) Run from the repo folder:  ingest/.venv/Scripts/python ingest/research/grade_labels.py"""
import json
import sys
sys.path.insert(0, 'ingest/research')
import price_gap_study as G,price_range as PR,pandas as pd,numpy as np
from datetime import date,timedelta
R=json.load(open('dashboard/regression_signals.json',encoding='utf-8'));print('signals file season',R['season'],'players',len(R['players']))
hub={p['id']:p for p in json.load(open('dashboard/hub_data.json',encoding='utf-8'))['players']}
W0=json.load(open('dashboard/week_plan.json',encoding='utf-8'));rost={G.nm(p['name']):t['abbrev'] for t in W0['teams'] for p in t['roster'] if p.get('name')}
print('on DRNK now:',[(hub[k]['player'],v['label']) for k,v in R['players'].items() if k in hub and v.get('label') in('sell_high','buy_low') and rost.get(G.nm(hub[k]['player']))==W0['my_abbrev']])
since=lambda n,d,k=999:[f for q,f in G.G.get(G.nm(n),[]) if d<=q<d+timedelta(days=k)]
for lab in('sell_high','buy_low'):
    a=[]
    for k,v in R['players'].items():
        if k in hub and v.get('label')==lab:
            f=since(hub[k]['player'],date(2026,10,20))
            if len(f)>=8 and hub[k].get('fpg_last'): a.append((np.mean(f)-hub[k]['fpg_last']))
    print(lab,'this season minus last season avg',len(a),round(np.mean(a),1) if a else '')
def first(f):
    l={}
    for ln in G.git("log","--reverse","--format=%H %ad","--date=format-local:%Y-%m-%d","--",f).split("\n"):
        if ln: l.setdefault(ln.split()[1],ln.split()[0])
    return l
B=first("dashboard/trade_board.json");X=[]
for d in sorted(B)[:-7:7]:
    x=G.snap(B[d],date.fromisoformat(d));f=[since(n,date.fromisoformat(d)) for n in x.n];x['ng']=[len(q) for q in f];x['fut']=[np.mean(q) if q else np.nan for q in f]
    x=x[(x.ng>=5)&(x.gp>=5)].copy();x['beat']=x.fut-PR.curve(x.price,x.fut);X.append(x)
X=pd.concat(X,ignore_index=True)
print('\nLABELS vs same-priced players afterwards')
for t in ['Sell high','Overperforming','Underperforming','Rising role','Title-week value','Playoff target','Keeper asset','Seller']:
    q=X[X.tag.str.contains(t,regex=False)];u=q.sort_values('day').drop_duplicates('n')
    if len(u)<5: print(t,len(u));continue
    print(f"{t:18} n{len(q):4} ({len(u):3} players) vs same price {q.beat.mean():+.1f} better {(q.beat>0).mean():.0%} | first only {u.beat.mean():+.1f} {(u.beat>0).mean():.0%} | vs his avg {(q.fut-q.avg).mean():+.1f} vs DELCO {(q.fut-q.delco).mean():+.1f}")
q=X[X.tag.str.contains('Sell high')&~X.me];print('mine')
print(X[X.me].groupby(X.tag.str.contains('Sell high')).beat.agg(['size','mean']))
