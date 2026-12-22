package ru.pulse

import android.content.res.AssetManager
import android.opengl.GLES30.*
import android.opengl.GLSurfaceView
import javax.microedition.khronos.egl.EGLConfig
import javax.microedition.khronos.opengles.GL10

// All GPU work and state changes run on the GLSurfaceView thread.
class Renderer(private val assets:AssetManager, initial:Config, private val adaptive:Boolean,
               private val paired:Boolean, private val report:(Config,Score,Int)->Unit, private val error:(String)->Unit):GLSurfaceView.Renderer {
    private var config=initial
    private var scenes=IntArray(0)
    private var separate=false
    private var planes=emptyList<Target>()
    private fun plane(i:Int)=if(separate)planes[i].tex[0] else planes[0].tex[i]
    private var sr=0
    private var present=0
    private var light=0
    private var middle=0
    private var lit:Target?=null
    private var pending=false
    private var pass=0
    private val runs=pairedRuns(initial.eclipse)
    private var complete=false
    private var sentMidpoints=0
    @Volatile var hot=false
    fun resetTiming(){
        last=0L
        samples.clear()
        eligible=0
        sentMidpoints=0
        pending=false
    }
    private var previousJitter=0f to 0f
    private var width=1
    private var height=1
    private var frame=0
    private var time=0f
    private var last=0L
    private var eligible=0
    private var failed=false
    private val samples=ArrayList<Double>(60)
    private var auto=Adaptive()
    @Volatile var split=-1f
    private val jitter=arrayOf(-.1875f to -.1875f,.1875f to .1875f,.1875f to -.1875f,-.1875f to .1875f)
    private val locations=mutableMapOf<Pair<Int,String>,Int>()
    private fun loc(p:Int,n:String)=locations.getOrPut(p to n){ glGetUniformLocation(p,n) }
    private fun program(file:String,planeIndex:Int?=null):Int {
        val p=glCreateProgram()
        val ok=IntArray(1)
        for((type,name) in listOf(GL_VERTEX_SHADER to "screen.vert",GL_FRAGMENT_SHADER to file)){
            val s=glCreateShader(type)
            val src=assets.open(name).bufferedReader().use{it.readText()}
            glShaderSource(s,if(planeIndex!=null && type==GL_FRAGMENT_SHADER)
                src.replace("#version 300 es","#version 300 es\n#define PLANE $planeIndex") else src)
            glCompileShader(s)
            glGetShaderiv(s,GL_COMPILE_STATUS,ok,0)
            check(ok[0]!=0){ "$name · "+glGetShaderInfoLog(s) }
            glAttachShader(p,s)
            glDeleteShader(s)
        }
        glLinkProgram(p)
        glGetProgramiv(p,GL_LINK_STATUS,ok,0)
        check(ok[0]!=0){glGetProgramInfoLog(p)}
        return p
    }
    private class Target(val w:Int,val h:Int,count:Int) {
        val id=IntArray(1)
        val tex=IntArray(count)
        init {
            glGenFramebuffers(1,id,0)
            glBindFramebuffer(GL_FRAMEBUFFER,id[0])
            glGenTextures(count,tex,0)
            val attachments=IntArray(count){GL_COLOR_ATTACHMENT0+it}
            tex.forEachIndexed{i,t->
                glBindTexture(GL_TEXTURE_2D,t)
                glTexStorage2D(GL_TEXTURE_2D,1,GL_RGBA8,w,h)
                for(k in listOf(GL_TEXTURE_MIN_FILTER,GL_TEXTURE_MAG_FILTER)) glTexParameteri(GL_TEXTURE_2D,k,GL_LINEAR)
                for(k in listOf(GL_TEXTURE_WRAP_S,GL_TEXTURE_WRAP_T)) glTexParameteri(GL_TEXTURE_2D,k,GL_CLAMP_TO_EDGE)
                glFramebufferTexture2D(GL_FRAMEBUFFER,attachments[i],GL_TEXTURE_2D,t,0)
            }
            glDrawBuffers(count,attachments,0)
            check(glCheckFramebufferStatus(GL_FRAMEBUFFER)==GL_FRAMEBUFFER_COMPLETE){"Недостаточно памяти GPU"}
            glClear(GL_COLOR_BUFFER_BIT)
        }
        fun bind(){glBindFramebuffer(GL_FRAMEBUFFER,id[0]); glViewport(0,0,w,h)}
        fun close(){glDeleteTextures(tex.size,tex,0);glDeleteFramebuffers(1,id,0)}
    }
    private lateinit var low:Target
    private var history=emptyList<Target>()
    private fun allocate(c:Config){
        config=c
        val count=if(c.interpolate)4 else if(c.lighting)3 else 2
        planes=List(if(separate)count else 1){
            Target(c.w/c.divisor,c.h/c.divisor,if(separate)1 else count)
        }
        low=planes.first()
        lit=if(c.lighting) Target(low.w,low.h,1) else null
        pending=false
        sentMidpoints=0
        history=if(c.scale==Scale.SR) List(2){Target(c.w,c.h,1)} else emptyList()
        last=0L
        frame=0
        eligible=0
        samples.clear()
    }
    private fun texture(p:Int,n:String,i:Int,t:Int){
        glActiveTexture(GL_TEXTURE0+i)
        glBindTexture(GL_TEXTURE_2D,t)
        glUniform1i(loc(p,n),i)
    }
    private fun attempt(block:()->Unit){
        try { block() } catch(e:Exception){ failed=true;error(e.message.orEmpty().take(180)) }
    }
    override fun onSurfaceCreated(gl:GL10?, egl:EGLConfig?)=attempt {
        failed=false
        locations.clear()
        glDisable(GL_DITHER)
        // Some translated GLES drivers alias multiple fragment outputs.
        // On those drivers each plane has a single attachment at location zero.
        val renderer=glGetString(GL_RENDERER).orEmpty()
        separate=renderer.contains("SwiftShader",true) || renderer.contains("emulator",true) ||
            android.os.Build.HARDWARE in setOf("ranchu","goldfish")
        val n=if(config.interpolate)4 else if(config.lighting)3 else 2
        scenes=IntArray(if(separate)n else 1){program("scene.frag",if(separate)it else null)}
        present=program("display.frag")
        if(config.scale==Scale.SR || paired) sr=program("sr.frag")
        if(config.lighting)light=program("light.frag")
        if(config.interpolate)middle=program("midpoint.frag")
        if(paired){pass=0;complete=false;config=runs.first()}
        allocate(config)
        time=0f
        auto=Adaptive()
    }
    override fun onSurfaceChanged(gl:GL10?, w:Int,h:Int){width=w;height=h}
    private fun replace(c:Config){
        planes.forEach{it.close()}
        lit?.close()
        history.forEach{it.close()}
        allocate(c)
    }
    private fun presentFrame(image:Int,x:Float,y:Float){
        glBindFramebuffer(GL_FRAMEBUFFER,0)
        glViewport(0,0,width,height)
        glUseProgram(present)
        glUniform2f(loc(present,"displaySize"),width.toFloat(),height.toFloat())
        glUniform2f(loc(present,"offset"),x,y)
        glUniform1f(loc(present,"split"),if(config.scale==Scale.SR && !paired && !config.interpolate)split else -1f)
        texture(present,"image",0,image)
        texture(present,"raw",1,plane(0))
        glDrawArrays(GL_TRIANGLES,0,3)
    }
    private fun showMidpoint(x:Float,y:Float){
        glBindFramebuffer(GL_FRAMEBUFFER,0)
        glViewport(0,0,width,height)
        glUseProgram(middle)
        glUniform2f(loc(middle,"displaySize"),width.toFloat(),height.toFloat())
        glUniform2f(loc(middle,"jitter"),x,y)
        texture(middle,"earlier",0,history[1-frame%2].tex[0])
        texture(middle,"later",1,history[frame%2].tex[0])
        texture(middle,"backward",2,plane(1))
        texture(middle,"forwardMap",3,plane(3))
        glDrawArrays(GL_TRIANGLES,0,3)
    }
    override fun onDrawFrame(gl:GL10?){
        if(failed || complete)return
        attempt {
            if(hot && paired){
                complete=true
                error("Серия прервана из-за нагрева")
                return@attempt
            }
            if(pending){
                presentFrame(history[1-frame%2].tex[0],previousJitter.first,previousJitter.second)
                pending=false
                return@attempt
            }
            val c=config
            if(last!=0L && c.cap>0){
                val wait=1_000_000_000L/c.cap-(System.nanoTime()-last)
                if(wait>0) Thread.sleep(wait/1000000,(wait%1000000).toInt())
            }
            val now=System.nanoTime()
            val dt=if(last==0L) 0.0 else (now-last)/1e6
            val prior=time
            if(paired)time=trajectory(frame)
            else time+=(dt.coerceAtMost(100.0)/1000).toFloat()
            val useSR=c.scale==Scale.SR
            val (x,y)=if(useSR && c.history) jitter[frame%4] else 0f to 0f
            for(index in scenes.indices){
                val scene=scenes[index]
                if(separate && index==2 && !c.lighting)continue
                planes[index].bind()
                glUseProgram(scene)
                glUniform2f(loc(scene,"size"),low.w.toFloat(),low.h.toFloat())
                glUniform2f(loc(scene,"jitter"),x,y)
                glUniform1f(loc(scene,"time"),time)
                glUniform1f(loc(scene,"prior"),prior)
                glUniform1f(loc(scene,"seed"),3f)
                glUniform1i(loc(scene,"rays"),if(c.rays) 1 else 0)
                glUniform1i(loc(scene,"softLight"),if(c.soft && c.rays) 1 else 0)
                glUniform1i(loc(scene,"eclipse"),if(c.eclipse)1 else 0)
                glUniform1i(loc(scene,"occlusion"),if(c.lighting)1 else 0)
                glUniform1i(loc(scene,"interpolate"),if(c.interpolate)1 else 0)
                glDrawArrays(GL_TRIANGLES,0,3)
            }
            var image=plane(0)
            lit?.let { output->
                output.bind()
                glUseProgram(light)
                glUniform1i(loc(light,"denoise"),if(c.clean)1 else 0)
                texture(light,"lr",0,image)
                texture(light,"vectors",1,plane(2))
                glDrawArrays(GL_TRIANGLES,0,3)
                image=output.tex[0]
            }
            val reuse=c.history && dt>0 && dt<100
            if(useSR){
                val dest=history[frame%2]
                dest.bind()
                glUseProgram(sr)
                glUniform2f(loc(sr,"jitter"),x,y)
                glUniform1i(loc(sr,"reuse"),if(reuse) 1 else 0)
                glUniform1i(loc(sr,"eclipse"),if(c.eclipse)1 else 0)
                texture(sr,"lr",0,image)
                texture(sr,"vectors",1,plane(1))
                texture(sr,"history",2,history[1-frame%2].tex[0])
                glDrawArrays(GL_TRIANGLES,0,3)
                image=dest.tex[0]
            }
            if(c.interpolate && dt>0 && dt<100){
                showMidpoint(x,y)
                previousJitter=x to y
                pending=true
                if(frame>=10)sentMidpoints++
            }else presentFrame(image,x,y)
            last=now
            frame++
            if(frame>10 && dt>0){
                samples.add(dt)
                if(useSR && reuse)eligible++
            }
            if(frame==1 || samples.size==60){
                val code=glGetError()
                check(code==GL_NO_ERROR){"OpenGL ES · $code"}
            }
            if(samples.size==60){
                val score=measure(samples,eligible)
                report(c,score.copy(midpoints=sentMidpoints),pass)
                sentMidpoints=0
                samples.clear()
                eligible=0
                if(paired){
                    pass++
                    if(pass==runs.size)complete=true
                    else replace(runs[pass])
                    return@attempt
                }
                val next=when{
                    hot -> c.lighter().copy(cap=24)
                    adaptive -> auto.sample(c,score.fps)
                    else -> c
                }
                if(next!=c){
                    replace(next)
                }
            }
        }
    }
}
