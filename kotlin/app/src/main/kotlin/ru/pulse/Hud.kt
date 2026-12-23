package ru.pulse

import android.app.*
import android.content.*
import android.content.pm.ServiceInfo
import android.graphics.*
import android.os.*
import android.provider.Settings
import android.view.*
import android.widget.*

class Hud:Service(){
    companion object {
        @Volatile var running=false
        @Volatile var active=""
        @Volatile var manual=""
    }
    private var fixed:Profile?=null
    private lateinit var wm:WindowManager
    private lateinit var box:LinearLayout
    private lateinit var title:TextView
    private lateinit var info:TextView
    private lateinit var params:WindowManager.LayoutParams
    private val worker=HandlerThread("PulseMetrics")
    private lateinit var work:Handler
    private val main=Handler(Looper.getMainLooper())
    private val foreground=Foreground(this)
    private var folded=false
    private var attached=false
    private var stopped=false
    private var anchor=-1
    override fun onBind(intent:Intent?)=null
    override fun onCreate(){
        super.onCreate()
        worker.start()
        work=Handler(worker.looper)
    }
    private fun notifyUser(){
        val manager=getSystemService(NotificationManager::class.java)!!
        manager.createNotificationChannel(NotificationChannel("pulse","Системный HUD",NotificationManager.IMPORTANCE_LOW))
        val flags=PendingIntent.FLAG_IMMUTABLE or PendingIntent.FLAG_UPDATE_CURRENT
        val stop=PendingIntent.getService(this,1,Intent(this,Hud::class.java).setAction("stop"),flags)
        val open=PendingIntent.getActivity(this,0,Intent(this,MainActivity::class.java),flags)
        val n=Notification.Builder(this,"pulse").setSmallIcon(R.drawable.pulse)
            .setContentTitle("Pulse · HUD работает").setContentText("Нажмите, чтобы открыть настройки")
            .setContentIntent(open).setOngoing(true)
            .addAction(Notification.Action.Builder(null,"Остановить",stop).build()).build()
        if(Build.VERSION.SDK_INT>=34)startForeground(11,n,ServiceInfo.FOREGROUND_SERVICE_TYPE_SPECIAL_USE)
        else startForeground(11,n)
    }
    override fun onStartCommand(intent:Intent?,flags:Int,id:Int):Int{
        if(intent?.action=="stop" || !Settings.canDrawOverlays(this)){stopSelf();return START_NOT_STICKY}
        try{
            if(intent==null){
                fixed=Profile.entries.find{it.name==prefs.getString("resumeProfile","")}
                manual=if(fixed!=null)prefs.getString("resumeApp","").orEmpty() else ""
            }else if(intent.action=="manual"){
                fixed=Profile.entries.find{it.name==intent.getStringExtra("profile")}
                manual=if(fixed!=null)intent.getStringExtra("app").orEmpty() else ""
            }else if(intent?.action=="normal"){fixed=null;manual=""}
            if(!attached){
                notifyUser()
                wm=getSystemService(WindowManager::class.java)!!
                params=WindowManager.LayoutParams(-2,-2,WindowManager.LayoutParams.TYPE_APPLICATION_OVERLAY,
                    WindowManager.LayoutParams.FLAG_NOT_FOCUSABLE or WindowManager.LayoutParams.FLAG_NOT_TOUCH_MODAL,PixelFormat.TRANSLUCENT)
                params.gravity=Gravity.TOP or Gravity.LEFT
                box=LinearLayout(this).apply{
                    orientation=LinearLayout.VERTICAL
                    background=round(ink,18,ember);pad(10,6)
                }
                val top=box.row()
                title=top.label("⠿  PULSE",14,ember,true,0)
                title.gravity=Gravity.CENTER_VERTICAL
                title.minimumHeight=dp(42)
                title.maxWidth=dp(160)
                top.label("  −  ",19,Color.WHITE,true,0).apply{
                    gravity=Gravity.CENTER;minimumHeight=dp(42);minimumWidth=dp(42)
                    contentDescription="Свернуть или раскрыть HUD"
                    setOnClickListener{folded=!folded;text=if(folded)"+" else "−";info.visibility=if(folded)View.GONE else View.VISIBLE;refresh()}
                }
                top.label("  ×  ",19,Color.WHITE,true,0).apply{
                    gravity=Gravity.CENTER;minimumHeight=dp(42);minimumWidth=dp(42)
                    contentDescription="Остановить HUD";setOnClickListener{stopSelf()}
                }
                info=box.label("Сбор данных",13,mint,gap=0)
                info.maxWidth=dp(240)
                var x=0f;var y=0f
                title.setOnTouchListener{_,event->
                    when(event.actionMasked){
                        MotionEvent.ACTION_DOWN->{x=event.rawX-params.x;y=event.rawY-params.y}
                        MotionEvent.ACTION_MOVE->{params.x=(event.rawX-x).toInt();params.y=(event.rawY-y).toInt();position()}
                        MotionEvent.ACTION_UP->prefs.edit().putInt("x",params.x).putInt("y",params.y).apply()
                    }
                    true
                }
                box.addOnLayoutChangeListener{_,l,t,r,b,ol,ot,oright,ob->
                    if(r-l!=oright-ol || b-t!=ob-ot)box.post{position()}
                }
                wm.addView(box,params)
                attached=true
                running=true
                prefs.edit().remove("hud_error").apply()
            }
            prefs.edit().putString("resumeApp",manual).putString("resumeProfile",fixed?.name).apply()
            if(intent?.action=="position")anchor=-1
            refresh()
        }catch(e:Exception){
            prefs.edit().putString("hud_error",e.javaClass.simpleName).apply()
            toast("Android не разрешил запуск HUD");stopSelf();return START_NOT_STICKY
        }
        return START_STICKY
    }
    private fun position(){
        if(!attached)return
        val d=resources.displayMetrics
        params.x=params.x.coerceIn(0,(d.widthPixels-box.width).coerceAtLeast(0))
        params.y=params.y.coerceIn(0,(d.heightPixels-box.height-dp(42)).coerceAtLeast(0))
        runCatching{wm.updateViewLayout(box,params)}.onFailure{stopSelf()}
    }
    private var generation=0
    private var hints:Hints?=null
    private var hot=false
    private fun refresh(){
        val seq=++generation
        main.removeCallbacksAndMessages(null)
        work.removeCallbacksAndMessages(null)
        if(!Settings.canDrawOverlays(this)){stopSelf();return}
        params.alpha=prefs.getInt("opacity",92)/100f
        val scale=prefs.getInt("zoom",100)/100f
        title.textSize=14*scale
        info.textSize=13*scale
        val a=prefs.getInt("anchor",1)
        if(a!=anchor){
            anchor=a
            val d=resources.displayMetrics
            params.x=prefs.getInt("x",if(a%2==1)d.widthPixels else 0)
            params.y=prefs.getInt("y",if(a>=2)d.heightPixels else dp(32))
        }
        box.post{position()}
        val show=!folded && prefs.getBoolean("metrics",false)
        val selected=fixed
        val pinned=manual
        work.post{
            val automatic=selected==null && prefs.getBoolean("auto",false) && usageGranted()
            val pkg=if(selected==null)runCatching{foreground.read()}.getOrDefault("") else ""
            val recent=if(automatic)foreground.recent else ""
            val p=selected?:selectProfile(pkg)
            if(Build.VERSION.SDK_INT>=31){
                if(hints==null)hints=Hints(this)
                hints?.begin(p,hot)
            }
            val start=System.nanoTime()
            val name=if(selected!=null)"Вручную · "+labelFor(pinned) else if(pkg.isEmpty())"" else labelFor(pkg)
            val data=if(show)runCatching{reading()}.getOrNull() else null
            if(Build.VERSION.SDK_INT>=31)hints?.end(start)
            hot=data!=null && (data.thermal=="Сильный нагрев" || data.thermal=="Умеренный")
            val delay=if(hot)maxOf(10000L,mode.interval(p)) else mode.interval(p)
            main.post ui@{
                if(stopped || seq!=generation)return@ui
                active=p.title
                if(selected==null){
                    if(!automatic || !prefs.getBoolean("auto",false) || !usageGranted()){
                        if(prefs.contains("lastPkg"))prefs.edit().remove("lastPkg").apply()
                    }else if(recent.isNotBlank() && recent!=prefs.getString("lastPkg","")){
                        prefs.edit().putString("lastPkg",recent).apply()
                    }
                }
                title.text=if(folded)"⠿  PULSE" else "⠿  ${p.title}"
                info.text=(if(name.isBlank())"" else "$name\n")+
                    (data?.let{"RAM ${it.used}%   ·   ${it.battery}   ·   ${it.temp}\n${it.thermal}"}?:if(show)"Нет показаний" else "Метрики отключены")
                main.postDelayed({refresh()},delay)
            }
        }
    }
    override fun onDestroy(){
        prefs.edit().remove("resumeApp").remove("resumeProfile").apply()
        stopped=true;running=false;active="";manual=""
        main.removeCallbacksAndMessages(null)
        work.removeCallbacksAndMessages(null)
        work.post{if(Build.VERSION.SDK_INT>=31)hints?.close()}
        worker.quitSafely()
        if(attached){attached=false;runCatching{wm.removeViewImmediate(box)}}
        stopForeground(STOP_FOREGROUND_REMOVE)
        super.onDestroy()
    }
}
