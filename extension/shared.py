"""A small ensemble inspired by TabM (Gorishniy, Kotelnikov & Babenko, ICLR 2025).
Independent implementation. One shared projection, trainable per-member feature
and hidden scales, separate intercepts and readouts. Fitted from scratch.
https://openreview.net/pdf/bebc365e6ad7a313ae48f559c61d88dcf595c492.pdf
"""
import numpy as np
from scipy.special import expit
from sklearn.linear_model import LogisticRegression

def fit(x,y,k=8,h=16,seed=173,epochs=90):
    rng=np.random.default_rng(seed);d=x.shape[1]
    p={'weight':rng.standard_normal((d,h))/np.sqrt(d),
       'input_gain':rng.choice([-1.,1.],(k,d)),
       'gain':np.ones((k,h)),'bias':np.zeros((k,h)),
       'head':rng.standard_normal((k,h))/np.sqrt(h),
       'offset':np.full(k,np.log((y.sum()+1)/(len(y)-y.sum()+1)))}
    m={a:0. for a in p};v=m.copy()
    def forward(x):
        xx=x[:,None,:]*p['input_gain']
        z=xx@p['weight']
        a=z*p['gain']+p['bias']
        f=np.tanh(a)
        prob=expit((f*p['head']).sum(-1)+p['offset'])
        return xx,z,f,prob
    def loss_grad(x,y):
        xx,z,f,prob=forward(x)
        de=(prob-y[:,None])/prob.size
        da=de[:,:,None]*p['head']*(1-f*f)
        dz=da*p['gain']
        return dict(weight=xx.reshape(-1,d).T@dz.reshape(-1,h),
                    input_gain=((dz@p['weight'].T)*x[:,None,:]).sum(0),
                    gain=(da*z).sum(0),bias=da.sum(0),
                    head=(de[:,:,None]*f).sum(0),offset=de.sum(0))
    if __debug__:
        # Finite difference on one entry of each tensor, using only training data.
        g=loss_grad(x,y)
        for key,arr in p.items():
            initial=arr.flat[0]
            def test_loss(delta):
                arr.flat[0]=initial+delta
                q=forward(x)[3]
                return -np.mean(np.log(np.where(y[:,None],q,1-q)))
            num=(test_loss(1e-5)-test_loss(-1e-5))/2e-5
            arr.flat[0]=initial
            assert abs(g[key].flat[0]-num)<1e-6
    for step in range(1,epochs+1):
        for key,grad in loss_grad(x,y).items():
            m[key]=.9*m[key]+.1*grad
            v[key]=.999*v[key]+.001*grad**2
            p[key]*=1-.012*.04
            p[key]-=.012*(m[key]/(1-.9**step))/(np.sqrt(v[key]/(1-.999**step))+1e-8)
    return (lambda x:forward(x)[3]),p

def evaluate(X,y,tr,te,out,seeds=(173,307,541)):
    center=np.median(X[tr],0);scale=np.std(X[tr],0).clip(1.e-9)
    x=((X-center)/scale).clip(-4,4)
    res={'logistic':LogisticRegression(C=1,max_iter=500).fit(x[tr],y[tr]).predict_proba(x[te])[:,1]}
    for k in [1,8]:
        vals=[]
        for seed in seeds:
            predict,p=fit(x[tr],y[tr],k=k,seed=seed)
            vals.append(predict(x[te]).mean(1))
            if k==8:
                np.savez_compressed(str(out)+'-'+str(seed)+'.npz',center=center,scale=scale,**p)
        res['shared' if k==8 else 'single']=np.mean(vals,axis=0)
    return res
