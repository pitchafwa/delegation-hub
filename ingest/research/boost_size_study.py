"""How big should the teammate-out boost be? (2026-12-23, Tommy: "fix the boost"; found by starter_signal_study.py.)
The boost (usage_flow.plan_boosts) is rebuilt for every past game from who really missed it, split by how long each absent teammate had been out (team games in a row,
this one included), so each part can get its own size on top of the live next-few-days number (model A, st_model.json).
Fit 2015-22; judged on 2022-26, on 2026-27, and on this season's logged plan numbers (half DARKO, days with no Vegas or DFF number).
Run from ingest/:  .venv/Scripts/python research/starter_signal_study.py --rows ROWS      (once: the base rows, ~2 min)
                   .venv/Scripts/python research/boost_size_study.py ROWS                  (~1 min)
Result: sizes by games missed (that day's included) 1: 0.52, 2-3: 0.42, 4-7: 0.27, 8-14: 0.04, 15+: 0. Miss 2022-26 none 12.447, old boost 13.162, new 12.299; better than both in all
ten finished seasons; this season's half-DARKO number 9.259 / 9.793 / 9.201. Taking a further flat 1.7 off everyone would help a little more (12.197; 9.118) but moves every player's number: not done."""
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

R = Path(__file__).resolve().parent
sys.path.insert(0, str(R))
import usage_flow as UF                                    # noqa: E402

BK = [(1, 1), (2, 3), (4, 7), (8, 14), (15, 29), (30, 999)]           # games missed in a row
NM = ["1", "2-3", "4-7", "8-14", "15-29", "30+"]


def season_parts(season):
    """{(pid, gid): boost parts by length of absence, full size (no long-absence discount)}"""
    raw = pd.read_parquet(R / "data" / "st_panel.parquet", columns=["pid", "team", "gid", "date", "season", "min", "reb", "ast", "blk", "stl", "fg3m", "delco", "delco_min"], filters=[("season", "==", season)])
    raw = raw.sort_values(["date", "gid"]).reset_index(drop=True)
    g = raw.groupby("pid")
    cum = lambda c: g[c].cumsum()
    mm = cum("min").clip(lower=1)
    z = np.column_stack([(cum(c) / mm * 36).to_numpy() for c in ("reb", "ast", "blk", "stl", "fg3m")]) @ UF._COEF.T + UF._INT
    z = np.exp(z - z.max(1, keepdims=True)); z /= z.sum(1, keepdims=True)
    ix = {c: i for i, c in enumerate(UF._CLASSES)}
    raw["pos"] = list(zip(z[:, ix["C"]], z[:, ix["F"]], z[:, ix["G"]]))
    state, n_of, where, out, sched = defaultdict(dict), defaultdict(int), {}, {}, defaultdict(list)
    for (date, gid, team), d in raw.groupby(["date", "gid", "team"], sort=True):
        n = n_of[team]; n_of[team] += 1; sched[team].append(gid)
        st, here = state[team], set(d["pid"])
        pl = []
        for pid, s in list(st.items()):
            if where.get(pid) != team:
                del st[pid]; continue
            pl.append({"id": pid, "fp": s[0], "mpg": s[1], "pos": s[2], "p_out": 0.0 if pid in here else 1.0, "miss": n - s[3]})
        ln = {next(i for i, (a, b) in enumerate(BK) if a <= p["miss"] <= b) for p in pl if p["p_out"] and p["mpg"] >= 12}
        for i in ln:
            for p in pl:
                p["w"] = 1.0 if p["p_out"] and BK[i][0] <= p["miss"] <= BK[i][1] else 0.0
            for pid, v in UF.uplifts(pl).items():
                if pid in here and v > 0:
                    out.setdefault((pid, gid), [0.0] * len(BK))[i] = v
        for r in d.itertuples(index=False):
            where[r.pid] = team
            if np.isfinite(r.delco):
                st[r.pid] = (float(r.delco), float(r.delco_min), r.pos, n)
    x = pd.DataFrame.from_dict(out, orient="index", columns=NM)
    x.index = pd.MultiIndex.from_tuples(x.index, names=["pid", "gid"])
    sc = pd.DataFrame([(t, gd, i) for t, l in sched.items() for i, gd in enumerate(l)], columns=["team", "gid", "i"])
    return season, x.reset_index(), sc


if __name__ == "__main__":
    T = pd.read_parquet(sys.argv[1], columns=["info_id", "k", "days_ahead", "b", "fp", "season", "pid", "A", "boost", "mpg", "cl", "set"])
    T = T[T["days_ahead"] <= 7]
    P = pd.read_parquet(R / "data" / "st_panel.parquet", columns=["info_id", "team", "gid"])
    T = T.merge(P, on="info_id")
    with ProcessPoolExecutor(3) as ex:
        res = list(ex.map(season_parts, sorted(T["season"].unique(), reverse=True)))
    parts = pd.concat([x for _, x, _ in res]); sc = pd.concat([s.assign(season=y) for y, _, s in res])
    T = T.merge(sc, on=["season", "team", "gid"]); T["i"] += T["k"]
    T = T.drop(columns="gid").merge(sc, on=["season", "team", "i"]).merge(parts, on=["pid", "gid"], how="left")
    T[NM] = T[NM].fillna(0.0)
    PARTS = sys.argv[1].replace(".parquet", "_parts.parquet")
    T.to_parquet(PARTS, index=False)
    print("rows", len(T), T.groupby("set")[NM].mean().round(2).to_string())

    # ---- 1. sizes fitted on 2015-22, judged on 2022-26 and 2026-27, on the live next-few-days number
    T=pd.read_parquet(PARTS); NM=["1","2-3","4-7","8-14","15-29","30+"]
    W=np.array([1-.45*min(1,x/15) for x in (1,2.5,5.5,11,15,30)]); X=T[NM].to_numpy(float); T['cur']=X@W; T['r']=T.fp-T.A
    T['h']=T.b.map({0:0,1:1,2:1,3:2,4:2}); rm=lambda e:float(np.sqrt(np.mean(np.square(e)))); H=['day 1','days 2-3','days 4-7']
    print('cur vs cached boost',T.cur.mean().round(2),T.boost.mean().round(2))
    print('weights by length out (intercept free / none), by horizon')
    fitw={}
    for s in ('fit','later','new'):
        for h in range(3):
            d=(T.set==s)&(T.h==h); x,y=X[d],T.r[d].to_numpy(float)
            ok=x.std(0)>0
            c=np.full(7,np.nan); c[np.r_[True,ok]]=np.linalg.lstsq(np.column_stack([np.ones(len(x)),x[:,ok]]),y,rcond=None)[0]
            n=np.full(6,np.nan); n[ok]=np.linalg.lstsq(x[:,ok],y,rcond=None)[0]
            if s=='fit': fitw[h]=(c,n)
            print(f' {s:5} {H[h]:8} n={d.sum():6} with const',c.round(2),'| none',n.round(2))
    f=T.set=='fit'
    k1=float((T.r*T.cur)[f].sum()/(T.cur**2)[f].sum()); c1=np.linalg.lstsq(np.column_stack([np.ones(f.sum()),T.cur[f]]),T.r[f],rcond=None)[0]
    nall=np.linalg.lstsq(X[f],T.r[f].to_numpy(float),rcond=None)[0]; call=np.linalg.lstsq(np.column_stack([np.ones(f.sum()),X[f]]),T.r[f].to_numpy(float),rcond=None)[0]
    print('single size',round(k1,3),'centred',c1.round(2),'by length',nall.round(2),'by length centred',call.round(2))
    h=T.h.to_numpy()
    M={'none':0*T.cur,'today':T.cur,'one size':k1*T.cur,'half':.5*T.cur,'by length':X@nall,'by length+days':sum((h==i)*(X@fitw[i][1]) for i in range(3)),'one size, centred':c1[0]+c1[1]*T.cur,'by length, centred':call[0]+X@call[1:]}
    q=pd.DataFrame({k:np.asarray(v,float) for k,v in M.items()})
    G={'all days 1-7':T.b>=0,'day 1':T.h==0,'days 2-3':T.h==1,'days 4-7':T.h==2,'boost today 5+':T.cur>=5,'boost today 2-5':T.cur.between(2,5),'boost <1':T.cur<1,'only long absences':(X[:,:3].sum(1)<.3)&(X[:,3:].sum(1)>1.5),'fresh absence 2+':X[:,:2].sum(1)>=2,'bench <15 min':T.mpg<15,'30+ min':T.mpg>=30}
    for s in ('later','new'):
        print('\n'+s+'  miss (lean)'); print(' '*20+' '.join(f'{k[:16]:>16}' for k in M))
        for g,m in G.items():
            k=(m&(T.set==s)).to_numpy(); r=T.r.to_numpy()[k]
            print(f'{g:20}'+' '.join(f'{rm(r-q[c].to_numpy()[k]):8.3f}({(r-q[c].to_numpy()[k]).mean():+5.1f}) ' for c in M),k.sum())

    # ---- 2. the same sizes on this season's half-DARKO number (what the plan uses)
    import sys; from pathlib import Path
    import numpy as np, pandas as pd, re, unicodedata
    def norm(n):
        n=unicodedata.normalize('NFKD',str(n)).encode('ascii','ignore').decode(); n=re.sub(r'\b(jr|sr|ii|iii|iv)\b\.?','',n,flags=re.I); return re.sub(r'\s+',' ',re.sub(r'[^a-z ]','',n.lower())).strip()
    T=pd.read_parquet(PARTS); T=T[T.set=='new'].copy()
    Q=pd.read_parquet('research/data/st_panel.parquet',columns=['info_id','name','date']).set_index('info_id')
    T['key']=T.info_id.map(Q.name).map(norm); T['d0']=T.info_id.map(Q.date); T['day']=(T.d0+pd.to_timedelta(T.days_ahead,unit='D')).dt.strftime('%Y-%m-%d')
    L=pd.read_csv('../dashboard/projection_log.csv'); L['key']=L.name.map(norm); L['darko']=pd.to_numeric(L.darko,errors='coerce'); L['props']=pd.to_numeric(L.props,errors='coerce'); L['is_fa']=pd.to_numeric(L.is_fa,errors='coerce')
    L=L.drop_duplicates(['date','key']); L['dt']=pd.to_datetime(L.date).astype('datetime64[ns]')
    DK=[]
    for f_ in sorted(Path('research/data/darko_daily').glob('*.csv')):
        a=pd.read_csv(f_); vc='fp_full'; nc='name'
        DK.append(pd.DataFrame({'dt':pd.Timestamp(f_.stem),'key':a[nc].map(norm),'darko':pd.to_numeric(a[vc],errors='coerce')}))
    DK=pd.concat(DK).dropna().drop_duplicates(['dt','key']); DK['dt']=DK.dt.astype('datetime64[ns]')
    fa=L.dropna(subset=['is_fa']).sort_values('dt')[['dt','key','is_fa']]
    T['nx']=(T.d0+pd.Timedelta(days=1)).astype('datetime64[ns]')
    T=pd.merge_asof(T.sort_values('nx'),DK.sort_values('dt'),left_on='nx',right_on='dt',by='key',direction='forward',tolerance=pd.Timedelta(days=3))
    T=T.dropna(subset=['darko']); T=pd.merge_asof(T,fa,left_on='nx',right_on='dt',by='key',direction='nearest',suffixes=('','_f'),tolerance=pd.Timedelta(days=7))
    T=T[T.dt.dt.strftime('%Y-%m-%d')<=T.day]                       # the DARKO number was out before the game
    pr=L.dropna(subset=['props']).set_index(['key','date']).props; T['posted']=np.array([(k,d) in pr.index for k,d in zip(T.key,T.day)],dtype=bool); print('joined',len(T))
    NM=["1","2-3","4-7","8-14","15-29","30+"]; X=T[NM].to_numpy(float); W=np.array([1-.45*min(1,x/15) for x in (1,2.5,5.5,11,15,30)])
    cur=X@W; mix=.5*T.A+.5*T.darko; r=(T.fp-mix).to_numpy()
    wl=np.array([.52,.42,.27,.04,0,0]); wc=np.array([.70,.65,.47,.24,.10,0])
    M={'none':0*cur,'today':cur,'one size .32':.32*cur,'by length':X@wl,'half':.5*cur,'.57 centred -1.7':.57*cur-1.72,'length centred':X@wc-1.66,'length, bigger':X@wc,'length bigger -0.8':X@wc-.8}
    rng=np.random.default_rng(0); keys=T.key.to_numpy(); u,inv=np.unique(keys,return_inverse=True)
    def ci(e0,e1,i):
        n=np.bincount(inv[i],minlength=len(u)); a=np.bincount(inv[i],np.abs(e0)-np.abs(e1),minlength=len(u)); j=rng.integers(0,len(u),(500,len(u))); return np.percentile(-(a[j].sum(1)/n[j].sum(1)),[2.5,97.5])
    G={'all':np.ones(len(T),bool),'no Vegas that day':~T.posted.to_numpy(),'day 1':(T.b==0).to_numpy(),'days 2-3':T.b.isin([1,2]).to_numpy(),'days 4-7':(T.b>=3).to_numpy(),'boost 5+':cur>=5,'boost 2-5':(cur>=2)&(cur<5),'boost <1':cur<1,'free agents':(T.is_fa==1).to_numpy(),'rostered':(T.is_fa==0).to_numpy(),'rostered 30+':((T.is_fa==0)&(mix>=30)).to_numpy()}
    print('mix rows',len(T),T.day.min(),T.day.max()); print(' '*18+' '.join(f'{k[:17]:>17}' for k in M))
    for g,m in G.items():
        i=np.where(m)[0]; print(f'{g:18}'+' '.join(f'{np.abs(r[i]-np.asarray(v)[i]).mean():9.3f}({(r[i]-np.asarray(v)[i]).mean():+5.1f}) ' for v in M.values()),len(i))
    for k in ('none','by length','length centred','length, bigger'):
        print('change in miss vs today',k,ci(r-cur,r-np.asarray(M[k]),np.arange(len(T))).round(2),'| vs none',ci(r,r-np.asarray(M[k]),np.arange(len(T))).round(3))
    c=np.linalg.lstsq(np.column_stack([np.ones(len(T)),X[:,:5]]),r,rcond=None)[0]; print('fit on the mix: const, by length',c.round(2),'| no const',np.linalg.lstsq(X[:,:5],r,rcond=None)[0].round(2))
    hf=(T.day<'2026-12-03').to_numpy(); 
    for lab,a,b in (('early->late',hf,~hf),('late->early',~hf,hf)):
        c=np.linalg.lstsq(np.column_stack([np.ones(a.sum()),X[a][:,:5]]),r[a],rcond=None)[0]; p=c[0]+X[b][:,:5]@c[1:]
        print(lab,c.round(2),'miss',round(np.abs(r[b]-p).mean(),3),{k:round(np.abs(r[b]-np.asarray(v)[b]).mean(),3) for k,v in M.items()})
