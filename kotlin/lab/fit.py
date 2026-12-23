"""Fit an ambient visibility MLP on GPU samples and re-run the shipped shader on disjoint scenes."""
import sys, json
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root.parent/'mobile'))
from egl import Target,program
assets=root/'app/src/main/assets'
def source(name):
    return (assets/name).read_text()
vs=source('screen.vert')
def compile_shader(name,define=''):
    return program(vs,source(name).replace('#version 300 es','#version 300 es\n'+define))
def corpus(seeds,train):
    scene=compile_shader('scene.frag')
    ref=compile_shader('scene.frag','#define SAMPLES 128')
    light=compile_shader('light.frag','#define CAPTURE' if train else '#define VISIBILITY')
    w,h=160,90
    low=Target(w,h,3)
    resolve=Target(w,h)
    for seed in seeds:
        args=dict(size=(w,h),time=seed*.374,prior=seed*.374-.02,jitter=(0,0),seed=seed,
                  eclipse=bool(seed%2),rays=True,softLight=True,occlusion=True)
        low.draw(scene,**args)
        guide=low.read(2)
        resolve.draw(light,[low.tex[0],low.tex[2]],denoise=True)
        out=resolve.read()
        low.draw(ref,**args)
        target=low.read(2)[:,2]
        yield out,guide,target
def train_model():
    rng=np.random.default_rng(774)
    rows=[]
    for f,g,t in corpus(range(48),True):
        idx=rng.choice(len(f),4096,replace=False)
        rows.append(np.column_stack([f,t])[idx])
    data=np.concatenate(rows).astype('f')
    w=rng.normal(size=(5,24)).astype('f')*.55
    b=np.zeros((24,1),'f')
    m=[0.,0.]
    v=[0.,0.]
    for step in range(9000):
        batch=data[rng.integers(len(data),size=512)]
        x=np.column_stack([batch[:,:4],np.ones(512,'f')])
        h=np.maximum(0,x@w)
        err=h@b+x[:,2:3]-batch[:,4:5]
        for j,(param,grad) in enumerate([(w,x.T@((err@b.T)*(h>0))),(b,h.T@err)]):
            m[j]=.9*m[j]+.1*grad
            v[j]=.999*v[j]+.001*grad**2
            param-=(.003 if step<6500 else .0005)*m[j]/(np.sqrt(v[j])+1e-7)
    body=['float net(vec4 x){','    float y=x.z;']
    for row,k in zip(w.T,b.ravel()):
        vals=','.join('%.9f'%a for a in row[:4])
        body.append('    y+=(%.9f)*max(0.,dot(x,vec4(%s))+(%.9f));'%(k,vals,row[4]))
    body+=['    return clamp(y,0.,1.);','}']
    s=source('light.frag')
    (assets/'light.frag').write_text(s.split('// NETWORK')[0]+'// NETWORK\n'+'\n'.join(body)+'\n// END'+s.split('// END')[1])
if __name__=='__main__':
    if '--fit' in sys.argv:
        train_model()
    errors=[]
    for out,g,t in corpus(range(101,111),False):
        errors.append(((np.stack([g[:,2],g[:,3],out[:,0]])-t)**2).mean(axis=1))
    rmse=np.sqrt(np.mean(errors,axis=0))
    print('Visibility RMSE, 10 held-out frames, 128 rays reference',rmse)
    assert rmse[2]<min(rmse[:2])
    if '--fit' in sys.argv:
        (root/'lab/visibility.json').write_text(json.dumps(dict(zip(['raw6','analytic','network'],map(float,rmse))),indent=2)+'\n')
