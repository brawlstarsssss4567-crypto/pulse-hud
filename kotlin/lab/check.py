"""Offscreen ES 3 regression for the Android shader assets. Run from repository root."""
from fit import *
from egl import gl
def draw(target,p,textures,**params):
    gl.glUseProgram(p)
    for i,(name,t) in enumerate(textures.items()):
        gl.glActiveTexture(33984+i)
        gl.glBindTexture(3553,t)
        gl.glUniform1i(gl.glGetUniformLocation(p,name.encode()),i)
    target.draw(p,**params)

scene,light,sr,mid,present=map(compile_shader,['scene.frag','light.frag','sr.frag','midpoint.frag','display.frag'])
w,h=480,270
low=Target(w,h,4)
lit=Target(w,h)
a,b,display=[Target(w*2,h*2) for _ in range(3)]
for eclipse in [False,True]:
    for i in range(3):
        jitter=(-.1875,.1875) if i%2 else (.1875,-.1875)
        low.draw(scene,size=(w,h),time=i*.045,prior=(i-1)*.045,seed=3.,jitter=jitter,
                 rays=True,softLight=True,occlusion=True,interpolate=True,eclipse=eclipse)
        lit.draw(light,[low.tex[0],low.tex[2]],denoise=True)
        a.draw(sr,[lit.tex[0],low.tex[1],b.tex[0]],jitter=jitter,reuse=i>0,eclipse=eclipse)
        if i:
            draw(display,mid,dict(earlier=b.tex[0],later=a.tex[0],backward=low.tex[1],forwardMap=low.tex[3]),
                 jitter=jitter,displaySize=(2*w,2*h))
            middle=display.read()[:,:3]
            assert middle.std()>.08
            for t in (a,b):
                diff=np.abs(middle-t.read()[:,:3]).mean()
                assert .0001<diff<.12,diff
        outputs=[]
        for split in [-1.,.5,1.]:
            draw(display,present,dict(image=a.tex[0],raw=low.tex[0]),displaySize=(2*w,2*h),offset=jitter,split=split)
            outputs.append(display.read().reshape(2*h,2*w,4)[:,:,:3])
        final,mixed,raw=outputs
        assert np.allclose(mixed[:,2:w-2],raw[:,2:w-2])
        assert np.allclose(mixed[:,w+2:-2],final[:,w+2:-2])
        assert np.mean(abs(raw-final))>.001
        a,b=b,a
    if '--preview' in sys.argv:
        from PIL import Image
        Image.fromarray((final[::-1]*255).astype('uint8')).save('/tmp/scene%d.jpg'%eclipse,quality=95)
    print('passed', 'eclipse' if eclipse else 'grid')

# Compare the single-output fallback with all four original attachments.
single=Target(w,h)
for i in range(4):
    p=compile_shader('scene.frag','#define PLANE '+str(i))
    single.draw(p,size=(w,h),time=.09,prior=.045,seed=3.,jitter=(.1875,-.1875),
                rays=True,softLight=True,occlusion=True,interpolate=True,eclipse=True)
    err=np.abs(single.read()-low.read(i))
    assert err.mean()<1e-5,(i,err.mean())
    print('plane',i,'mean difference',err.mean())
