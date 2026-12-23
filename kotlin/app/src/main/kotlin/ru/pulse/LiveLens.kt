package ru.pulse

import android.app.*
import android.content.*
import android.content.pm.ServiceInfo
import android.graphics.*
import android.hardware.display.*
import android.media.ImageReader
import android.media.projection.*
import android.os.*
import android.provider.Settings
import android.view.*
import android.widget.*

@android.annotation.TargetApi(34)
class LiveLens:Service(){
    companion object {
        @Volatile var running=false
            private set
    }
    private var projection:MediaProjection?=null
    private var display:VirtualDisplay?=null
    private var input:ImageReader?=null
    private val worker=HandlerThread("PulseFrames")
    private val main=Handler(Looper.getMainLooper())
    private lateinit var bg:Handler
    private lateinit var panelView:LinearLayout
    private lateinit var image:ImageView
    private var gpu:LiveSR?=null
    private var limited=false
    private var sourceW=0
    private var sourceH=0
    private var gpuMode=false
    private var outputLabel="Запуск…"
    private val rateLimit=java.util.concurrent.atomic.AtomicLong(0)
    private fun useBasic(){
        if(!gpuMode || !attached)return
        gpuMode=false
        epoch++
        gpu?.let{panelView.removeView(it)}
        gpu=null
        image.visibility=View.VISIBLE
        fg.visibility=View.VISIBLE
        state.text="Обычный режим"
        width=0
        runCatching{configure(sourceW,sourceH)}.onFailure{stopSelf()}
        toast("Включён облегчённый режим")
    }
    private lateinit var state:TextView
    private val windowContext by lazy{
        val screen=requireNotNull(getSystemService(DisplayManager::class.java)!!.getDisplay(Display.DEFAULT_DISPLAY))
        createDisplayContext(screen).createWindowContext(WindowManager.LayoutParams.TYPE_APPLICATION_OVERLAY,null)
    }
    private val wm by lazy{windowContext.getSystemService(WindowManager::class.java)!!}
    private lateinit var params:WindowManager.LayoutParams
    @Volatile private var enabled=true
    @Volatile private var sharp=50
    private lateinit var fg:Button
    private val controls=SharedPreferences.OnSharedPreferenceChangeListener{_,key->
        if(key=="liveMotion" || key=="liveSharp")syncControls()
    }
    private fun syncControls(){
        enabled=prefs.getBoolean("liveMotion",true)
        sharp=prefs.getInt("liveSharp",50).coerceIn(0,100)
        gpu?.gain=sharp
        fg.text=if(enabled)"FG ✓" else "FG"
    }
    @Volatile private var visible=true
    @Volatile private var epoch=0
    private var attached=false
    private var width=0
    private var height=0
    private val callback=object:MediaProjection.Callback(){
        override fun onStop(){stopSelf()}
        override fun onCapturedContentResize(w:Int,h:Int){
            if(w>0 && h>0 && projection!=null)runCatching{configure(w,h)}.onFailure{stopSelf()}
        }
        override fun onCapturedContentVisibilityChanged(isVisible:Boolean){
            visible=isVisible
            if(!isVisible && attached){
                gpu?.conceal()
                image.setImageDrawable(null)
                state.text="Окно скрыто"
            }else if(isVisible && attached && gpuMode)state.text=outputLabel
        }
    }
    override fun onBind(intent:Intent?)=null
    override fun onCreate(){
        super.onCreate()
        worker.start()
        bg=Handler(worker.looper)
    }
    override fun onStartCommand(intent:Intent?,flags:Int,startId:Int):Int{
        if(intent?.action=="stop" || !Settings.canDrawOverlays(this)){
            stopSelf();return START_NOT_STICKY
        }
        if(projection!=null)return START_NOT_STICKY
        try{
            val data=requireNotNull(intent?.getParcelableExtra("grant",Intent::class.java))
            val notifications=getSystemService(NotificationManager::class.java)!!
            notifications.createNotificationChannel(NotificationChannel("lens","Pulse Live",NotificationManager.IMPORTANCE_LOW))
            val stop=PendingIntent.getService(this,42,Intent(this,LiveLens::class.java).setAction("stop"),PendingIntent.FLAG_IMMUTABLE)
            val open=PendingIntent.getActivity(this,42,Intent(this,MainActivity::class.java)
                .addFlags(Intent.FLAG_ACTIVITY_CLEAR_TOP or Intent.FLAG_ACTIVITY_SINGLE_TOP),PendingIntent.FLAG_IMMUTABLE)
            val note=Notification.Builder(this,"lens").setContentTitle("Pulse Live · обработка изображения")
                .setContentIntent(open).setContentText("Вернуться в Pulse · Все → качество изображения")
                .setSmallIcon(R.drawable.pulse).setOngoing(true)
                .addAction(Notification.Action.Builder(null,"Остановить",stop).build()).build()
            startForeground(42,note,ServiceInfo.FOREGROUND_SERVICE_TYPE_MEDIA_PROJECTION)
            projection=requireNotNull(getSystemService(MediaProjectionManager::class.java)!!.getMediaProjection(Activity.RESULT_OK,data))
            projection!!.registerCallback(callback,main)
            enabled=prefs.getBoolean("liveMotion",true)
            gpuMode=prefs.getBoolean("liveSR",true) && (getSystemService(ActivityManager::class.java)?.deviceConfigurationInfo?.reqGlEsVersion?:0)>=0x30000
            overlay()
            val bounds=wm.maximumWindowMetrics.bounds
            configure(bounds.width(),bounds.height())
            prefs.registerOnSharedPreferenceChangeListener(controls)
            syncControls()
            running=true
            main.post(guard)
        }catch(e:Exception){toast("Не удалось открыть Pulse Live. Повторите выбор окна.");stopSelf()}
        return START_NOT_STICKY
    }
    private val guard=object:Runnable{
        override fun run(){
            if(!Settings.canDrawOverlays(this@LiveLens)){stopSelf();return}
            if((getSystemService(PowerManager::class.java)?.currentThermalStatus?:0)>=3){
                toast("Pulse Live остановлен из-за нагрева");stopSelf();return
            }
            val power=getSystemService(PowerManager::class.java)
            val save=power?.isPowerSaveMode==true || (power?.currentThermalStatus?:0)>=2
            if(gpuMode && limited!=save){
                limited=save
                runCatching{configure(sourceW,sourceH)}.onFailure{useBasic()}
            }
            main.postDelayed(this,2000)
        }
    }
    private fun overlay(){
        panelView=LinearLayout(windowContext).apply{
            orientation=LinearLayout.VERTICAL
            background=round(ink,16,mint);pad(6)
        }
        params=WindowManager.LayoutParams(dp(244),-2,WindowManager.LayoutParams.TYPE_APPLICATION_OVERLAY,
            WindowManager.LayoutParams.FLAG_NOT_FOCUSABLE or WindowManager.LayoutParams.FLAG_SECURE,
            PixelFormat.TRANSLUCENT).apply{gravity=Gravity.TOP or Gravity.START;y=dp(60)}
        val row=panelView.row()
        state=row.label("Pulse Live",12,mint,true,0,1f)
        var x=0f;var y=0f
        state.minimumHeight=dp(46)
        state.gravity=Gravity.CENTER_VERTICAL
        state.setOnTouchListener{_,event->
            when(event.actionMasked){
                MotionEvent.ACTION_DOWN->{x=event.rawX-params.x;y=event.rawY-params.y}
                MotionEvent.ACTION_MOVE->{
                    val bounds=wm.currentWindowMetrics.bounds
                    params.x=(event.rawX-x).toInt().coerceIn(0,maxOf(0,bounds.width()-panelView.width))
                    params.y=(event.rawY-y).toInt().coerceIn(0,maxOf(0,bounds.height()-dp(80)))
                    runCatching{wm.updateViewLayout(panelView,params)}
                }
            };true
        }
        fg=row.action("FG"){
            prefs.edit().putBoolean("liveMotion",!enabled).apply()
        }.apply{minWidth=dp(56);minimumWidth=dp(56);contentDescription="Интерполяция движения"}
        row.action("×"){stopSelf()}.apply{minWidth=dp(48);minimumWidth=dp(48);contentDescription="Остановить захват"}
        image=ImageView(windowContext).apply{scaleType=ImageView.ScaleType.FIT_CENTER}
        panelView.addView(image,LinearLayout.LayoutParams(-1,dp(140)))
        if(gpuMode){
            fg.visibility=View.GONE
            image.visibility=View.GONE
            gpu=LiveSR(windowContext,{label->
                outputLabel=label
                if(gpuMode && visible)state.text=label
            },{useBasic()}).also{
                panelView.addView(it,LinearLayout.LayoutParams(-1,dp(140)))
            }
        }
        wm.addView(panelView,params);attached=true
    }
    private fun configure(w:Int,h:Int){
        sourceW=w;sourceH=h
        val sr=gpu
        val (nw,nh)=if(sr!=null)liveInput(w,h,limited) else Motion.size(w,h)
        if(nw==width && nh==height)return
        width=nw;height=nh
        val version=++epoch
        val preview:View=sr?:image
        preview.layoutParams=preview.layoutParams.apply{height=(dp(232)*nh/nw).coerceIn(dp(48),dp(254))}
        val next=ImageReader.newInstance(nw,nh,PixelFormat.RGBA_8888,3)
        val old=input
        input=next
        val frames=if(sr==null)Frames(nw,nh,version) else null
        val interval=if(limited)84 else 42
        next.setOnImageAvailableListener({reader->
            if(version==epoch)try{
                if(sr==null)frames!!.consume(reader)
                else reader.acquireLatestImage()?.use{buffer->
                    val now=SystemClock.uptimeMillis()
                    if(visible && version==epoch && now>=rateLimit.get()){
                        rateLimit.set(now+interval)
                        sr.offer(buffer)
                        if(!visible)sr.conceal()
                    }
                }
            }catch(e:Exception){main.post{if(version==epoch){if(sr!=null)useBasic() else stopSelf()}}}
        },bg)
        val dpi=resources.configuration.densityDpi
        val vd=display
        if(vd==null)display=requireNotNull(projection!!.createVirtualDisplay("Pulse Live",nw,nh,dpi,
            DisplayManager.VIRTUAL_DISPLAY_FLAG_AUTO_MIRROR,next.surface,null,null))
        else{vd.resize(nw,nh,dpi);vd.surface=next.surface}
        if(old!=null)bg.post{old.close()}
    }
    private inner class Frames(val w:Int,val h:Int,val version:Int){
        private val src=IntArray(w*h)
        private var previous=IntArray(w*h)
        private var current=IntArray(w*h)
        private val middle=IntArray(w*h)
        private var last=0L
        @Volatile private var busy=false
        private val bitmap=Bitmap.createBitmap(w,h,Bitmap.Config.ARGB_8888)
        fun consume(reader:ImageReader){
            val now=SystemClock.uptimeMillis()
            val elapsed=now-last
            reader.acquireLatestImage()?.use{frame->
                if(!visible){last=0L;return}
                if(busy || elapsed<37)return
                val plane=frame.planes[0]
                val data=plane.buffer
                for(j in 0 until h)for(i in 0 until w){
                    val k=j*plane.rowStride+i*plane.pixelStride
                    src[j*w+i]=0xff000000.toInt() or ((data.get(k).toInt() and 255) shl 16) or
                        ((data.get(k+1).toInt() and 255) shl 8) or (data.get(k+2).toInt() and 255)
                }
            }?:return
            Motion.sharpen(src,current,w,h,sharp)
            val interpolated=enabled && last!=0L && elapsed<=100 && Motion.midpoint(previous,current,middle,w,h)
            last=now
            val tmp=previous;previous=current;current=tmp
            busy=true
            fun present(pixels:IntArray){
                if(version!=epoch || !visible)return
                bitmap.setPixels(pixels,0,w,0,0,w,h)
                image.setImageBitmap(bitmap)
                image.invalidate()
            }
            main.post{
                if(version==epoch && visible){
                    state.text=if(interpolated)"+ кадр" else "Резкость"
                    if(interpolated)present(middle)
                }
                main.postDelayed({present(previous);busy=false},if(interpolated)minOf(elapsed/2,32L) else 0L)
            }
        }
    }
    override fun onDestroy(){
        running=false
        prefs.unregisterOnSharedPreferenceChangeListener(controls)
        epoch++;visible=false
        main.removeCallbacksAndMessages(null)
        projection?.unregisterCallback(callback)
        display?.release()
        val r=input
        bg.post{r?.close()};worker.quitSafely()
        projection?.stop();projection=null
        if(attached)runCatching{wm.removeViewImmediate(panelView)}
        stopForeground(STOP_FOREGROUND_REMOVE)
        super.onDestroy()
    }
}
