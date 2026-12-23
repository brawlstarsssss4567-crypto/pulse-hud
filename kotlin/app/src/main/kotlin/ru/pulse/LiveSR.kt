package ru.pulse

import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.media.Image
import android.opengl.GLES30.*
import android.opengl.GLSurfaceView
import android.os.Bundle
import android.view.Gravity
import android.widget.LinearLayout
import java.nio.ByteBuffer
import javax.microedition.khronos.egl.EGLConfig
import javax.microedition.khronos.opengles.GL10

// One staging buffer. The capture thread drops frames while the GPU is busy.
// Only RGB is available, so the Studio network runs without reprojection.
class LiveSR(ctx:Context, private val status:(String)->Unit, private val failure:()->Unit):
    GLSurfaceView(ctx), GLSurfaceView.Renderer {
    private var frame:ByteBuffer?=null
    private var w=0
    private var h=0
    private var stride=0
    private var program=0
    private val tex=IntArray(2)
    private val fbo=IntArray(1)
    private var screenW=1
    private var screenH=1
    private var tw=0
    private var th=0
    private var dirty=false
    private var failed=false
    @Volatile private var zoom=false
    @Volatile private var pending=false
    @Volatile private var hidden=false
    @Volatile var gain=50
    init {
        if(ctx !is LiveExample)setSecure(true)
        setEGLContextClientVersion(3)
        setRenderer(this)
        renderMode=RENDERMODE_WHEN_DIRTY
        setOnClickListener{zoom=!zoom;requestRender()}
        contentDescription="Увеличить центр кадра или вернуть весь кадр"
    }
    fun conceal(){
        hidden=true
        requestRender()
    }
    @Synchronized fun offer(image:Image){
        if(pending)return
        val plane=image.planes[0]
        require(plane.pixelStride==4 && plane.rowStride%4==0)
        val data=plane.buffer
        require(data.remaining()>=(image.height-1)*plane.rowStride+image.width*4)
        stage(image.width,image.height,plane.rowStride/4,data.remaining()){it.put(data)}
    }
    @Synchronized fun sample(b:Bitmap){
        stage(b.width,b.height,b.rowBytes/4,b.byteCount){b.copyPixelsToBuffer(it)}
    }
    private fun stage(x:Int,y:Int,row:Int,n:Int,copy:(ByteBuffer)->Unit){
        val target=frame?.takeIf{it.capacity()>=n}?:ByteBuffer.allocateDirect(n)
        target.clear()
        copy(target)
        target.flip()
        frame=target;w=x;h=y;stride=row
        hidden=false;dirty=true;pending=true
        requestRender()
    }
    private fun attempt(block:()->Unit){
        if(failed)return
        try{block()}catch(_:Exception){failed=true;post{failure()}}
    }
    override fun onSurfaceCreated(gl:GL10?,config:EGLConfig?)=attempt{
        program=glCreateProgram()
        val ok=IntArray(1)
        for((type,name) in listOf(GL_VERTEX_SHADER to "screen.vert",GL_FRAGMENT_SHADER to "sr.frag")){
            val shader=glCreateShader(type)
            val source=context.assets.open(name).bufferedReader().use{it.readText()}
            glShaderSource(shader,source.replace("#version 300 es","#version 300 es\n#define LIVE_RGB"))
            glCompileShader(shader)
            glGetShaderiv(shader,GL_COMPILE_STATUS,ok,0)
            check(ok[0]!=0){glGetShaderInfoLog(shader)}
            glAttachShader(program,shader)
            glDeleteShader(shader)
        }
        glLinkProgram(program)
        glGetProgramiv(program,GL_LINK_STATUS,ok,0)
        check(ok[0]!=0)
        glGenTextures(2,tex,0)
        glGenFramebuffers(1,fbo,0)
        tw=0;th=0
        synchronized(this){dirty=frame!=null}
    }
    override fun onSurfaceChanged(gl:GL10?,width:Int,height:Int){
        screenW=width;screenH=height
    }
    private fun allocate(){
        tex.forEachIndexed{i,id->
            glBindTexture(GL_TEXTURE_2D,id)
            val m=i+1
            glTexImage2D(GL_TEXTURE_2D,0,GL_RGBA8,w*m,h*m,0,GL_RGBA,GL_UNSIGNED_BYTE,null as java.nio.Buffer?)
            for(k in listOf(GL_TEXTURE_MIN_FILTER,GL_TEXTURE_MAG_FILTER))glTexParameteri(GL_TEXTURE_2D,k,GL_LINEAR)
            for(k in listOf(GL_TEXTURE_WRAP_S,GL_TEXTURE_WRAP_T))glTexParameteri(GL_TEXTURE_2D,k,GL_CLAMP_TO_EDGE)
        }
        glBindFramebuffer(GL_FRAMEBUFFER,fbo[0])
        glFramebufferTexture2D(GL_FRAMEBUFFER,GL_COLOR_ATTACHMENT0,GL_TEXTURE_2D,tex[1],0)
        check(glCheckFramebufferStatus(GL_FRAMEBUFFER)==GL_FRAMEBUFFER_COMPLETE)
        tw=w;th=h
    }
    override fun onDrawFrame(gl:GL10?)=attempt{
        glBindFramebuffer(GL_FRAMEBUFFER,0)
        glClearColor(0f,0f,0f,1f)
        glClear(GL_COLOR_BUFFER_BIT)
        synchronized(this){
            if(hidden){pending=false;return@synchronized}
            if(dirty){
                val resized=tw!=w || th!=h
                if(resized)allocate()
                glBindTexture(GL_TEXTURE_2D,tex[0])
                glPixelStorei(GL_UNPACK_ROW_LENGTH,stride)
                glTexSubImage2D(GL_TEXTURE_2D,0,0,0,w,h,GL_RGBA,GL_UNSIGNED_BYTE,frame!!)
                glPixelStorei(GL_UNPACK_ROW_LENGTH,0)
                glBindFramebuffer(GL_FRAMEBUFFER,fbo[0])
                glViewport(0,0,w*2,h*2)
                glUseProgram(program)
                glUniform1f(glGetUniformLocation(program,"detail"),gain/50f)
                glDrawArrays(GL_TRIANGLES,0,3)
                check(glGetError()==GL_NO_ERROR)
                if(resized){
                    val label="${2*w}×${2*h}"
                    post{status(label)}
                }
                dirty=false
            }
            pending=false
        }
        if(hidden || tw==0)return@attempt
        glBindFramebuffer(GL_READ_FRAMEBUFFER,fbo[0])
        glBindFramebuffer(GL_DRAW_FRAMEBUFFER,0)
        val scale=minOf(screenW.toFloat()/tw,screenH.toFloat()/th)
        val x=(screenW-tw*scale).toInt()/2
        val y=(screenH-th*scale).toInt()/2
        val inset=if(zoom)0.67f else 0f
        val a=(tw*inset).toInt();val b=(th*inset).toInt()
        glBlitFramebuffer(a,2*th-b,2*tw-a,b,x,y,screenW-x,screenH-y,GL_COLOR_BUFFER_BIT,GL_LINEAR)
        check(glGetError()==GL_NO_ERROR)
    }
}

// Exercise the same GPU path without requesting access to another app.
class LiveExample:Page(){
    private lateinit var screen:LiveSR
    override fun onCreate(state:Bundle?){
        super.onCreate(state)
        body.action("Закрыть"){finish()}
        body.label("Пример улучшения",24,bold=true)
        val line=body.label("Подготовка кадра…",16,mint)
        screen=LiveSR(this,{line.text="Готово · $it"},{line.text="Обработка на GPU недоступна"})
        body.addView(screen,LinearLayout.LayoutParams(-1,dp(195)).apply{gravity=Gravity.CENTER})
        body.label("Коснитесь изображения, чтобы рассмотреть центр. Для этого примера используется встроенный снимок.",15,muted)
        val source=requireNotNull(BitmapFactory.decodeResource(resources,R.drawable.eclipse))
        screen.sample(Bitmap.createScaledBitmap(source,1280,720,true))
    }
    override fun onPause(){screen.onPause();super.onPause()}
    override fun onResume(){super.onResume();screen.onResume()}
}
