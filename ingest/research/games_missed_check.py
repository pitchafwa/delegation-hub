"""Does the real count of games missed beat the old injury-report count in the return forecasts? (2026-12-23) Every injury the plan logged from 11-07 (last plan of
each day: group, tier, count), scored on whether he was back within k team games. Old / real: within 3 games 0.215 / 0.181 (squared error), 8: 0.256 / 0.225,
12: 0.262 / 0.224. 'within 1' is not a fair test: the day's last plan often already knew he was out that night.
Run from ingest/:  .venv/Scripts/python research/games_missed_check.py"""
import sys,json,subprocess,re,unicodedata; sys.path.insert(0,'research'); import numpy as np,pandas as pd, injury_advisor as IA
from concurrent.futures import ThreadPoolExecutor
nk=lambda n: re.sub(r'[^a-z]','',re.sub(r'\b(jr|sr|ii|iii|iv)\b\.?','',unicodedata.normalize('NFKD',n).encode('ascii','ignore').decode().lower()))
log=subprocess.run(['git','log','--format=%H %cd','--date=format-local:%Y-%m-%d','--since=2026-11-07','--','../dashboard/week_plan.json'],capture_output=True,text=True).stdout.split('\n')
day={}
for l in log:
    if l: h,d=l.split(); day.setdefault(d,h)
def get(d):
    P=json.loads(subprocess.run(['git','show',day[d]+':dashboard/week_plan.json'],capture_output=True).stdout); out=[]
    for t in P['teams']:
        for p in t.get('roster') or t.get('players') or []:
            if p.get('inj'): out.append((d,p['name'],p['team'],p['inj']['g'],p['inj']['t'],p['inj']['s'],p['inj'].get('rd'),bool(p.get('ir')),p.get('level')))
    return out
with ThreadPoolExecutor(4) as ex: rows=[r for x in ex.map(get,sorted(day)) for r in x]
R=pd.DataFrame(rows,columns='day name team g t s rd ir lvl'.split()); print(len(R),R.day.min(),R.day.max(),'groups',R.t.value_counts().to_dict())
g=pd.read_csv('research/data/game_logs/nba_api_2026-27.csv'); g['k']=g.PLAYER_NAME.map(nk); g['d']=pd.to_datetime(g.GAME_DATE).dt.strftime('%Y-%m-%d')
sch={t:sorted(set(s)) for t,s in g.groupby('TEAM_ABBREVIATION').d}; pl={k:set(x) for k,x in g.groupby('k').d}
sys.path.insert(0,'.'); 
from research.team_abbr import canon
def f(r):
    t=canon(r.team); ds=sch.get(r.team) or sch.get(t)
    if not ds: return (None,)*3
    P=pl.get(nk(r['name']),set()); past=[d for d in ds if d<r.day]; fut=[d for d in ds if d>=r.day]; last=max([d for d in P if d<r.day],default='')
    return sum(d>last for d in past), next((i+1 for i,d in enumerate(fut) if d in P),None), len(fut)
R[['miss','back','left']]=[f(r) for _,r in R.iterrows()]; R=R.dropna(subset=['left'])
# back = 1: plays the next game.  count convention: missed + 1 (today counts), like the old one; or missed only
R=R[R.left>0]
# old curve count vs real; games-out index k: back within k games
def pr(r,s,k):
    c=IA.out_curve(r.g,r.t,max(1,int(s)))[0]; return IA.p_back_within(c,k)
V={'old':R.s,'real+1':R.miss+1,'real':R.miss.clip(lower=1),'max(old,real)':np.maximum(R.s,R.miss)}
print('old short in',round((R.s<R.miss).mean(),2),'long in',round((R.s>R.miss+1).mean(),2))
for nm,sel in {'all':R.index==R.index,'no ESPN date':R.rd.isna(),'not IR':~R.ir,'IR':R.ir}.items():
    for k in (1,2,3,5,8,12):
        q=R[sel&(R.left>=k)]; y=(q.back.fillna(999)<=k).to_numpy(float)
        if len(q)<60: continue
        print(f'{nm:13} within {k:2} n={len(q):4} actual {y.mean():.2f}',{c:tuple(round(float(z),3) for z in (lambda p:(p.mean(),np.mean((p-y)**2)))(np.array([pr(r,s,k) for (_,r),s in zip(q.iterrows(),v[q.index])]))) for c,v in V.items()})
