import numpy as np, json
O='reports/pessim/'; S=["OLD_T","OLD_A","V10","STRESS","BUSY","BUSY2"]
EV={s:np.load(O+f'eval_{s}.npz') for s in S}
rule=lambda x,c,k,tt: np.clip(np.where(x>=tt,c+k*(x-c),0),0,1)
g=lambda T,f,s: np.load(O+f'pred_gbm_{T}.npz')[f'{f}__{s}']
import os, sys
M={'const0.1':lambda s: np.full(len(EV[s]['y']),0.1),
   'v4 replica':lambda s: np.clip(np.where(g('OLD_T','GBM22',s)>=0.1,g('OLD_T','GBM22',s),0),0,1),
   'v5 replica':lambda s: np.clip(0.85*g('OLD_T','GBM22',s),0,1),
   'v6 replica':lambda s: rule(g('OLD_T','GBM22',s),0.15,0.75,0.05),
   'v11A compliant v6-eq':lambda s: rule(0.5*g('OLD_A','GBM22',s)+0.5*g('OLD_A','LGB582',s),0.1,0.75,0),
   'v11B busy-shrink':lambda s: rule(0.5*g('OLD_A','LGB582',s)+0.5*g('BTRAIN','LGB582',s),0.1,0.55,0)}
cnn={s:np.full(len(EV[s]['y']),np.nan) for s in S}
for k in range(5):
    try: z=np.load(O+f'pred_cnn_v10_f{k}.npz')
    except FileNotFoundError: continue
    for s in S:
        if s in z: cnn[s][EV[s]['sf']==k]=z[s]
M['v10 replica (CNN)']=lambda s: cnn[s]
def cnnv(var):
    d={s:np.full(len(EV[s]['y']),np.nan) for s in S}
    for k in range(5):
        try: z=np.load(O+f'pred_cnn_{var}_f{k}.npz')
        except FileNotFoundError: continue
        for s in S:
            if s in z: d[s][EV[s]['sf']==k]=z[s]
    return d
CB=cnnv('busy')
M['G_sb (GBM blend)']=lambda s: rule(0.25*g('OLD_A','LGB582',s)+0.25*g('BTRAIN','LGB582',s)+0.5*g('BTRAIN3','LGB582',s),0.2,0.8,0.03)
M['raw CNN_busy']=lambda s: CB[s]
M['v12 busy-union']=lambda s: rule(0.5*(0.25*g('OLD_A','LGB582',s)+0.25*g('BTRAIN','LGB582',s)+0.25*(g('BTRAIN3','LGB582',s)+g('BTRAIN3S2','LGB582',s)))+0.5*g('CAT1','LGB582',s),0.2,0.8,0.03)
M['v10proxy LGB582@V10']=lambda s: g('V10','LGB582',s)
for js in sys.argv[1:]:
    d=json.load(open(O+f'select_{js}.json'))
    def mk(d=d):
        def f(s):
            b=0
            for w,c in zip(d['weights'],d['COMP']):
                if w==0: continue
                if c.startswith('CNN_'): b=b+w*cnnv(c[4:])[s]
                else:
                    fam,T=c.split('@'); b=b+w*g(T,fam,s)
            return rule(b,*d['rule'])
        return f
    M['sel '+js]=mk()
sc=lambda p,y: 1-np.sqrt(np.nanmean((p-y)**2))
out={}
for folds,lab in [(list(range(5)),'all folds')]:
    print('==',lab); print(f"{'model':24s}"+''.join(f'{s:>8s}' for s in S))
    for n,f in M.items():
        r=[]
        for s in S:
            m=np.isin(EV[s]['sf'],folds); p=f(s)[m]; r.append(sc(p,EV[s]['y'][m]) if np.isfinite(p).any() else np.nan)
        out[f'{lab}|{n}']=r; print(f'{n:24s}'+''.join(f'{v:8.4f}' for v in r))
json.dump(out,open(O+'table_v11.json','w'),indent=1)
