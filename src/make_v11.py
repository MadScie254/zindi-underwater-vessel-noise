import numpy as np, pandas as pd
O='reports/pessim/'; a=np.load(O+'test_gbm.npz',allow_pickle=True); b=np.load(O+'test_gbm_BTRAIN.npz',allow_pickle=True)
t=pd.read_csv('data/Test.csv',usecols=[0]); ids=t.iloc[:,0].values
assert (a['ids'].astype(str)==ids.astype(str)).all() and (b['ids'].astype(str)==ids.astype(str)).all()
rule=lambda x,c,k,tt: np.clip(np.where(x>=tt,c+k*(x-c),0),0,1)
v6=pd.read_csv('submissions/sub_v6_recal.csv').share_added_vessel.values
rep=rule(a['GBM22@OLD_T'],0.15,0.75,0.05); print('v6 replica vs v6: corr %.3f rmse %.3f'%(np.corrcoef(rep,v6)[0,1],np.sqrt(np.mean((rep-v6)**2))))
A=0.5*a['GBM22@OLD_A']+0.5*a['LGB582@OLD_A']; B=0.5*a['LGB582@OLD_A']+0.5*b['LGB582@BTRAIN']
for name,raw,(c,k,tt) in [('sub_v11A_compliant_v6eq',A,(0.1,0.75,0.0)),('sub_v11B_busy_shrink',B,(0.1,0.55,0.0))]:
    p=rule(raw,c,k,tt); pd.DataFrame({'ID':ids,'share_added_vessel':p,'score_added_vessel':np.clip(raw,0,1)}).to_csv(f'submissions/{name}.csv',index=False)
