"""Learn visibility of a disk emitter partly covered by a projected sphere.
Isolated blockers only. Multiple blockers are combined approximately in GLSL.
"""
from pathlib import Path
import numpy as np
import json
root=Path(__file__).parent
rng=np.random.default_rng(763)
def data(n):
    r=np.exp(rng.uniform(np.log(.25),np.log(25),n))
    t=rng.uniform(-1,1,n)
    d=np.maximum(abs(1-r)+1e-8,1+r-(t+1)*np.minimum(r,1))
    # Circle intersection normalized to light area.
    a=np.arccos(np.clip((d*d+1-r*r)/(2*d),-1,1))
    b=np.arccos(np.clip((d*d+r*r-1)/(2*d*r),-1,1))
    area=(a+np.square(r)*b-d*np.sin(a))/np.pi
    return np.stack((t,np.minimum(r,1/r),np.sign(r-1)*np.minimum(r,1/r)),1),area/np.minimum(1,r*r),np.minimum(1,r*r)
x,y,s=data(100000)
w=np.array([[1,0,0],[1,.3,0],[1,.6,0],[1,.1,0],[1,-.4,0],[1,-.7,0],[1,-.6,0],[1,-.2,0],[1,0,0],[1,0,0],[1,0,0],[1,0,0]],float)
bias=np.array([1.2,.9,.72,.56,.45,.15,-.15,-.45,-.66,-.8,-.94,.04])
def features(x):
    return np.column_stack((np.ones(len(x)),np.maximum(0,x@w.T+bias)))
coef=np.linalg.lstsq(features(x),y,rcond=None)[0]
x,y,s=data(20000)
pred=np.clip(features(x)@coef,0,1)*s
err=np.abs(pred-y*s)
report=dict(train=100000,test=len(x),mae=err.mean(),p95=np.quantile(err,.95),max=err.max(),task="occluded fraction, isolated projected disks, partial overlap")
(root/'penumbra.json').write_text(json.dumps(report,indent=2)+'\n')
print(report)
p=root/'android/scene.js'
src=p.read_text()
a=src.index('// Neural visibility')
b=src.index('// End visibility')
code=['// Neural visibility · fitted by mobile/penumbra.py','float coverage(float d,float r){',
    '    float m=min(1.,r*r);',
    '    if(d>=1.+r)return 0.;',
    '    if(d<=abs(1.-r))return m;',
    '    float t=(1.+r-d)/min(1.,r)-1., q=min(r,1./r);',
    f'    float y={coef[0]:.9f};']
for weight,k,b0 in zip(w,coef[1:],bias):
    code.append(f'    y+=({k:.9f})*max(0.,t+({weight[1]:.5f})*q+({b0:.5f}));')
code+=['    return m*clamp(y,0.,1.);','}']
p.write_text(src[:a]+'\n'.join(code)+'\n'+src[b:])

