"""Paired GPU pass timing. No Android display, compositor, WebView or external games."""
from capture import shader
from egl import gl, C, program, Target
from time import perf_counter_ns
from statistics import median
import json
gl.glGetString.restype=C.c_char_p
vs=shader('pulse.js','vertex')
scene=program(vs,shader('scene.js','pulseScene'))
present=program(vs,'''#version 300 es
precision highp float;
uniform highp sampler2D lr;
out vec4 color;
void main(){color=vec4(texture(lr,gl_FragCoord.xy/vec2(640.,360.)).rgb,1.);}
''')
out=Target(640,360)
native=Target(640,360,2)
half=Target(320,180,2)
runs={'native_no_rays':(native,False),'max_fps':(half,False),'native_soft_rays':(native,True)}
ms={k:[] for k in runs}
for i in range(-10,90):
    for k in (list(runs) if i%2 else reversed(runs)):
        target,rays=runs[k]
        start=perf_counter_ns()
        target.draw(scene,time=i/60,prior=(i-1)/60,seed=1,size=(target.w,target.h),jitter=(0.,0.),rays=rays,softLight=rays)
        out.draw(present,[target.tex[0]])
        gl.glFinish()
        dt=(perf_counter_ns()-start)/1e6
        if i>=0:ms[k].append(dt)
print(json.dumps(dict(renderer=gl.glGetString(0x1F01).decode(),output=[640,360],warmup=10,frames=90,median_ms={k:median(v) for k,v in ms.items()},p95_ms={k:sorted(v)[85] for k,v in ms.items()}),indent=2))
