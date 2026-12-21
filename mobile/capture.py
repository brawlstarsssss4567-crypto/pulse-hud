"""Aligned pairs using the shipped GLSL scene and reconstruction features."""
from pathlib import Path
import numpy as np
from egl import Target,program

ROOT=Path(__file__).resolve().parent
def shader(file,key):
    return (ROOT/'android'/file).read_text().split(key+' = '+chr(96))[-1].split(chr(96))[0]

def scenes(ids, trained=False,w=96,h=54,soft=False):
    vs=shader('pulse.js','vertex')
    fs=shader('pulse.js','features')
    scene=program(vs,shader('scene.js','pulseScene'))
    weights=shader('weights.js','pulseWeights') if trained else 'vec3 mixNet(vec4 x,vec4 y){return vec3(.04,.04,.57);}'
    recurrent=program(vs,fs.replace('void main()',weights+'\nvoid main()'))
    extract=program(vs,fs.replace('#version 300 es','#version 300 es\n#define CAPTURE'))
    low=Target(w,h,2)
    high=Target(2*w,2*h)
    samples=Target(2*w,2*h,4)
    history=[Target(2*w,2*h) for _ in range(2)]
    phases=[(-.25,-.25),(.25,.25),(.25,-.25),(-.25,.25)]
    for seed in ids:
        dt=.009+.007*(seed%5)
        for i in range(6):
            time=seed*.31+i*dt
            args=dict(time=time,prior=time-dt,seed=seed,rays=soft or bool(seed%2),softLight=soft)
            jitter=tuple(v*.75 for v in phases[(seed+i)%4])
            low.draw(scene,size=(w,h),jitter=jitter,**args)
            tex=(*low.tex,history[i%2].tex[0])
            history[1-i%2].draw(recurrent,tex,jitter=jitter,reuse=i>0)
            if i in (0,2,4,5):
                samples.draw(extract,tex,jitter=jitter,reuse=i>0)
                a,b,c,d=[samples.read(k) for k in range(4)]
                pred=history[1-i%2].read()
                low.draw(scene,size=(w,h),jitter=(0,0),**args)
                lr=low.read()
                refs=[]
                for phase in phases:
                    high.draw(scene,size=(w*2,h*2),jitter=phase,**args)
                    refs.append(high.read())
                ref = np.mean(refs,axis=0)[:,:3]
                base = a[:,:3]
                dif = np.stack([t[:,:3]-base for t in (b,c,d)],axis=1)
                def y(v):
                    return (v[:,0]+2*v[:,1]+v[:,2])*.25
                x = np.column_stack([a[:,3],*(y(abs(v)) for v in dif.transpose(1,0,2)),
                    y(base),b[:,3],y(abs(dif[:,0]-dif[:,2])),y(abs(dif[:,1]-dif[:,2]))])
                yield x,dif,base,ref,pred[:,:3],lr[:,:3].reshape(h,w,3)

if __name__ == '__main__':
    for split, ids in [('train',range(64)),('val',range(100,112))]:
        rng = np.random.default_rng(42)
        rows = []
        for w,h,count in [(96,54,1024),(320,180,3072),(640,360,4096)]:
          for x,d,b,t,*_ in scenes(list(ids)[:32] if w==640 else ids, w=w,h=h):
            sel = rng.choice(len(x),count,replace=False)
            rows.append(np.column_stack((x,d.reshape(-1,9),t-b))[sel])
        np.save(ROOT/(split+'.npy'), np.concatenate(rows))
        print(split,len(rows),flush=True)

