"""How have the plan's suggested pickups done? Saved daily plans since opening night: projected level vs what the added player then averaged, add vs drop over 14 days, and the free-agent pool by rank. (2026-12-24) Run from the repo folder:  ingest/.venv/Scripts/python ingest/research/grade_pickups.py"""
import json
import sys
sys.path.insert(0, 'ingest/research')
import price_gap_study as G,numpy as np,pandas as pd
from datetime import date,timedelta
pg={}
for ln in G.git("log","--reverse","--format=%H %ad","--date=format-local:%Y-%m-%d","--","dashboard/week_plan.json").split("\n"):
    if ln: pg.setdefault(ln.split()[1],ln.split()[0])
S=lambda n,a,b:[f for q,f in G.G.get(G.nm(n),[]) if a<=q<=b]
rows=[];pool=[]
for d,h in pg.items():
    if d<'2026-10-20': continue
    try:w=json.loads(G.git("show",f"{h}:dashboard/week_plan.json"))
    except ValueError: continue
    m=[t for t in w['teams'] if t['abbrev']==w['my_abbrev']][0];D=date.fromisoformat(d)
    for s in m.get('sequence') or []:
        a,dr=s['add'],s.get('drop') or {}
        on=date.fromisoformat(s['on']);end=date.fromisoformat(s.get('hold_through') or s['on'])
        rows.append(dict(day=D,a=a['name'],lv=a['level'],dr=dr.get('name'),dl=dr.get('level'),gain=s['gain'],on=on,end=end,keep=s.get('keep'),ad=S(a['name'],on,end),a14=S(a['name'],on,on+timedelta(14)),d14=S(dr.get('name') or '',on,on+timedelta(14)),w=len(a.get('games') or [])))
    if D.weekday()==0 or d==min(pg):
        fp=w.get('fa_pool') or [];fp=fp if isinstance(fp,list) else list(fp.values())
        for p in fp:
            if isinstance(p,dict) and p.get('name') and p.get('level'): pool.append((D,p['name'],p['level'],S(p['name'],D,D+timedelta(14))))
X=pd.DataFrame(rows).sort_values('day');print('suggestions',len(X),'distinct add/day-on',X.drop_duplicates(['a','on']).shape[0])
u=X.drop_duplicates(['a','on'],keep='last');u=u[u.end<=date(2026,12,22)]
h=u[u.ad.map(len)>0];print('games held: suggested',len(u),'played at least once',len(h),'| projected level',round(h.lv.mean(),1),'actual avg',round(np.mean([np.mean(x) for x in h.ad]),1),'games planned',h.w.sum(),'played',sum(map(len,h.ad)))
v=u.drop_duplicates('a');v=v[(v.a14.map(len)>=3)&(v.d14.map(len)>=3)];df=np.array([np.mean(a)-np.mean(b) for a,b in zip(v.a14,v.d14)])
print('add vs drop, next 14 days per game',len(v),round(df.mean(),1),'add better',round((df>0).mean(),2),'| plan expected level gap',round((v.lv-v.dl).mean(),1),'| add total pts minus drop total',round(np.mean([sum(a)-sum(b) for a,b in zip(v.a14,v.d14)]),0))
k=[c for c in ('keep',)];print('kept adds',int((v.keep==True).sum()))
P=pd.DataFrame(pool,columns=['d','n','lv','f']);P=P[P.f.map(len)>=3];P['act']=P.f.map(np.mean);P['tot']=P.f.map(sum)
print('pool',len(P),'level',round(P.lv.mean(),1),'actual',round(P.act.mean(),1))
P['r']=P.groupby('d').lv.rank(ascending=False,method='first');P['ar']=P.groupby('d').act.rank(ascending=False,method='first')
for lab,q in(('top5 by level',P[P.r<=5]),('6-15',P[P.r.between(6,15)]),('16+',P[P.r>15])):print(lab,len(q),'level',round(q.lv.mean(),1),'actual',round(q.act.mean(),1))
print('of the 5 best actual each week, in our top 5 / 15:',round((P[P.ar<=5].r<=5).mean(),2),round((P[P.ar<=5].r<=15).mean(),2),'weeks',P.d.nunique(),'pool size',round(P.groupby('d').size().mean()))
