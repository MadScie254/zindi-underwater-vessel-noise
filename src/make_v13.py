import numpy as np, pandas as pd
O='reports/pessim/'; ids=pd.read_csv('data/Test.csv',usecols=[0]).iloc[:,0].astype(str).values
def L(f,k):
    z=np.load(O+f,allow_pickle=True); assert (z['ids'].astype(str)==ids).all(); return z[k]
rule=lambda x,c,k,tt: np.clip(np.where(x>=tt,c+k*(x-c),0),0,1)
olda=L('test_gbm.npz','LGB582@OLD_A'); bt=L('test_gbm_BTRAIN.npz','LGB582@BTRAIN')
b3=0.5*(L('test_gbm_BTRAIN2_BTRAIN3.npz','LGB582@BTRAIN3')+L('test_gbm_BTRAIN3S2.npz','LGB582@BTRAIN3S2'))
v12raw=0.5*(0.25*olda+0.25*bt+0.5*b3)+0.5*L('test_CAT1.npz','LGB582')
cat4=(L('test_CAT4.npz','LGB582')+2*L('test_CAT4_seeds45.npz','LGB582'))/3          # 3 LightGBM seeds
b5=0.5*(L('test_gbm_BTRAIN5_BTRAIN5S2.npz','LGB582@BTRAIN5')+L('test_gbm_BTRAIN5_BTRAIN5S2.npz','LGB582@BTRAIN5S2'))
raw=0.25*v12raw+0.5*cat4+0.25*b5; p=rule(raw,0.2,0.9,0.03)
pd.DataFrame({'ID':ids,'share_added_vessel':p,'score_added_vessel':np.clip(raw,0,1)}).to_csv('submissions/sub_v13_aug_union.csv',index=False)
