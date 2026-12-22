"""PSNR on held-out motion against four subpixel samples at output resolution. Columns: linear, SR."""
from fit import *
scene,light,sr=map(compile_shader,['scene.frag','light.frag','sr.frag'])
present=program(vs,source('display.frag').replace('image','lr').replace('raw','vectors'))
for w,h in [(320,180),(480,270),(640,360)]:
    lo=Target(w,h,3)
    lit=Target(w,h)
    hi=Target(2*w,2*h,3)
    ref=Target(2*w,2*h)
    a,b,display=[Target(w*2,h*2) for _ in range(3)]
    for eclipse in [False,True]:
        err=[]
        for i in range(12):
            args=dict(time=6.9+i/60,prior=6.9+(i-1)/60,seed=3.,rays=True,softLight=True,occlusion=True,interpolate=False,eclipse=eclipse)
            jitter=[(-.1875,-.1875),(.1875,.1875),(.1875,-.1875),(-.1875,.1875)][i%4]
            lo.draw(scene,size=(w,h),jitter=jitter,**args)
            lit.draw(light,[lo.tex[0],lo.tex[2]],denoise=True)
            a.draw(sr,[lit.tex[0],lo.tex[1],b.tex[0]],jitter=jitter,reuse=i>0,eclipse=eclipse)
            if i>=8:
                lo.draw(scene,size=(w,h),jitter=(0,0),**args)
                lit.draw(light,[lo.tex[0],lo.tex[2]],denoise=True)
                display.draw(present,[lit.tex[0],lo.tex[0]],displaySize=(2*w,2*h),offset=(0,0),split=-1.)
                refs=[]
                for phase in [(-.25,-.25),(.25,.25),(.25,-.25),(-.25,.25)]:
                    hi.draw(scene,size=(2*w,2*h),jitter=phase,**args)
                    ref.draw(light,[hi.tex[0],hi.tex[2]],denoise=True)
                    refs.append(ref.read()[:,:3])
                truth=np.mean(refs,axis=0)
                err.append([((x.read()[:,:3]-truth)**2).mean() for x in (display,a)])
            a,b=b,a
        print(w,h,'eclipse' if eclipse else 'grid',-10*np.log10(np.mean(err,axis=0)),flush=True)
