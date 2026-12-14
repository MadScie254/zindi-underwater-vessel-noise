import numpy as np, pandas as pd
O='reports/pessim/'; t=pd.read_csv('data/Test.csv',usecols=[0]); ids=t.iloc[:,0].astype(str).values
def L(f,k):
    z=np.load(O+f,allow_pickle=True); assert (z['ids'].astype(str)==ids).all(); return z[k]
rule=lambda x,c,k,tt: np.clip(np.where(x>=tt,c+k*(x-c),0),0,1)
olda=L('test_gbm.npz','LGB582@OLD_A'); bt=L('test_gbm_BTRAIN.npz','LGB582@BTRAIN')
b3=0.5*(L('test_gbm_BTRAIN2_BTRAIN3.npz','LGB582@BTRAIN3')+L('test_gbm_BTRAIN3S2.npz','LGB582@BTRAIN3S2'))
cat=L('test_CAT1.npz','LGB582')
G=0.25*olda+0.25*bt+0.5*b3; raw=0.5*G+0.5*cat; p=rule(raw,0.2,0.8,0.03)
pd.DataFrame({'ID':ids,'share_added_vessel':p,'score_added_vessel':np.clip(raw,0,1)}).to_csv('submissions/sub_v12_busy_union.csv',index=False)
print('raw means: olda %.3f bt %.3f b3 %.3f cat %.3f'%(olda.mean(),bt.mean(),b3.mean(),cat.mean()))
