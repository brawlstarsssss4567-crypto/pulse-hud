"""Train the SR blending network from GPU captures. No test frames are read."""
from pathlib import Path
import numpy as np
import json

root = Path(__file__).resolve().parent
train = np.load(root/'train.npy')
val = np.load(root/'val.npy')
rng = np.random.default_rng(42)
mean = train[:,:8].mean(0,dtype='d').astype('f')
std = train[:,:8].std(0,dtype='d').astype('f').clip(.02)
for data in [train,val]:
    data[:,:8] = (data[:,:8]-mean)/std
params = [rng.normal(0,.35,(8,12)).astype('f'),np.zeros(12,'f'),
          rng.normal(0,.02,(12,3)).astype('f'), np.array([.1,.1,.4],'f')]
mom=[np.zeros_like(p) for p in params]
variance=[np.zeros_like(p) for p in params]

def loss(data,update=False):
    x,delta,target=data[:,:8],data[:,8:17].reshape(-1,3,3),data[:,17:]
    w,b,v,c=params
    hidden=np.maximum(x@w+b,0.)
    raw=hidden@v+c
    # Limit temporal feedback. Bound edge correction for unseen contrasts.
    mix=np.clip(raw,[-.5,-.7,0.],[1.,1.,.88]).astype('f')
    err=np.einsum('ni,nij->nj',mix,delta)-target
    if update:
        g=(2./len(x))*np.einsum('nj,nij->ni',err,delta)
        g*=np.where(np.abs(raw-mix)<1e-5,1.,.005)
        g+=1e-5/len(x)*raw
        dh=(g@v.T)*(hidden>0)
        grads=[x.T@dh,dh.sum(0),hidden.T@g,g.sum(0)]
        for p,m,r,grad in zip(params,mom,variance,grads):
            m*=.9
            m+=.1*grad
            r*=.999
            r+=.001*grad**2
            p-=lr*(m/(1-.9**step))/(np.sqrt(r/(1-.999**step))+1e-8)
    return float((err**2).mean())

def export():
    w,b,v,c=params
    w=w/std[:,None]
    b=b-mean@w
    def vec(x):
        return 'vec'+str(len(x))+'('+','.join(f'{a:.9f}' for a in x)+')'
    lines=['vec3 mixNet(vec4 x, vec4 y){','    vec3 outMix='+vec(c)+';']
    for i in range(len(b)):
        lines.append(f'    outMix+={vec(v[i])}*max(0.,dot(x,{vec(w[:4,i])})+dot(y,{vec(w[4:,i])})+({b[i]:.9f}));')
    lines+=['    return clamp(outMix,vec3(-.5,-.7,0.),vec3(1.,1.,.88));','}']
    (root/'android/weights.js').write_text('const pulseWeights = '+chr(96)+'\n'.join(lines)+chr(96)+';\n')

best=float('inf')
step=0
scores=[]
for epoch in range(22):
    lr=.003 if epoch<14 else .0007
    rng.shuffle(train)
    for batch in np.array_split(train,384):
        step+=1
        loss(batch,True)
    mse=loss(val)
    scores.append(mse)
    if mse<best:
        best=mse
        export()
    print(epoch+1,round(-10*np.log10(mse),4),flush=True)
(root/'fit.json').write_text(json.dumps(dict(train_pixels=len(train),val_pixels=len(val),
    val_mse=scores,best_epoch=int(np.argmin(scores))+1),indent=2)+'\n')
