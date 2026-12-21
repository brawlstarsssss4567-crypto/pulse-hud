"""Small offscreen Mesa ES3 driver for generating the training corpus."""
import ctypes as C
import os
import numpy as np
os.environ.setdefault('EGL_PLATFORM','surfaceless')
egl=C.CDLL('libEGL.so.1')
gl=C.CDLL('libGLESv2.so.2')
I,F,P=C.c_int,C.c_float,C.c_void_p
def ptr(fn,*args):
    fn.restype=P
    return P(fn(*args))
def ints(*items):
    return (I*len(items))(*items)
display=ptr(egl.eglGetDisplay,None)
if not egl.eglInitialize(display,None,None):
    raise RuntimeError('No EGL display')
config=P()
count=I()
if not egl.eglChooseConfig(display,ints(0x3033,1,0x3040,64,0x3038),C.byref(config),1,C.byref(count)) or not count.value:
    raise RuntimeError('ES3 EGL config required')
context=ptr(egl.eglCreateContext,display,config,None,ints(0x3098,3,0x3038))
if not context or not egl.eglMakeCurrent(display,None,None,context):
    raise RuntimeError('EGL context required')
gl.glDisable(0xbd0)
def program(vs,fs):
    p=gl.glCreateProgram()
    error=C.create_string_buffer(4096)
    for mode,source in [(0x8B31,vs),(0x8B30,fs)]:
        s=gl.glCreateShader(mode)
        gl.glShaderSource(s,1,C.byref(C.c_char_p(source.encode())),None)
        gl.glCompileShader(s)
        ok=I()
        gl.glGetShaderiv(s,0x8b81,C.byref(ok))
        if not ok.value:
            gl.glGetShaderInfoLog(s,len(error),None,error)
            raise RuntimeError(error.value)
        gl.glAttachShader(p,s)
        gl.glDeleteShader(s)
    gl.glLinkProgram(p)
    gl.glGetProgramiv(p,0x8b82,C.byref(ok))
    if not ok.value:
        gl.glGetProgramInfoLog(p,len(error),None,error)
        raise RuntimeError(error.value)
    return p

class Target:
    def __init__(self,w,h,n=1):
        self.w,self.h=w,h
        self.fb=I()
        gl.glGenFramebuffers(1,C.byref(self.fb))
        gl.glBindFramebuffer(0x8d40,self.fb)
        self.tex=(I*n)()
        gl.glGenTextures(n,self.tex)
        for i,t in enumerate(self.tex):
            gl.glBindTexture(3553,t)
            gl.glTexStorage2D(3553,1,0x8058,w,h)
            for key in [10240,10241]:
                gl.glTexParameteri(3553,key,9729)
            for key in [10242,10243]:
                gl.glTexParameteri(3553,key,33071)
            gl.glFramebufferTexture2D(0x8d40,0x8ce0+i,3553,t,0)
        gl.glDrawBuffers(n,ints(*range(0x8ce0,0x8ce0+n)))
        if gl.glCheckFramebufferStatus(0x8d40)!=0x8cd5:
            raise RuntimeError('Incomplete target')
        gl.glClear(0x4000)
    def draw(self,p,tex=(),**params):
        gl.glBindFramebuffer(0x8d40,self.fb)
        gl.glViewport(0,0,self.w,self.h)
        gl.glUseProgram(p)
        for key,v in params.items():
            loc=gl.glGetUniformLocation(p,key.encode())
            if isinstance(v,tuple):
                gl.glUniform2f(loc,F(v[0]),F(v[1]))
            elif isinstance(v,bool):
                gl.glUniform1i(loc,int(v))
            else:
                gl.glUniform1f(loc,F(v))
        for i,(name,t) in enumerate(zip([b'lr',b'vectors',b'history'],tex)):
            gl.glActiveTexture(33984+i)
            gl.glBindTexture(3553,t)
            gl.glUniform1i(gl.glGetUniformLocation(p,name),i)
        gl.glDrawArrays(4,0,3)
        if gl.glGetError():
            raise RuntimeError('ES render failed')
    def read(self,i=0):
        gl.glBindFramebuffer(0x8d40,self.fb)
        gl.glReadBuffer(0x8ce0+i)
        data=np.empty((self.h*self.w,4),np.uint8)
        gl.glReadPixels(0,0,self.w,self.h,6408,5121,P(data.ctypes.data))
        if gl.glGetError():
            raise RuntimeError('ES readback failed')
        return data.astype('f')/255
