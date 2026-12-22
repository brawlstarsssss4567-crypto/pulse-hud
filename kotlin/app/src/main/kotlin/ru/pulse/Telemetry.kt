package ru.pulse

import android.app.*
import android.app.usage.*
import android.content.*
import android.content.pm.ApplicationInfo
import android.os.*
import java.util.Locale

fun Context.usageGranted():Boolean {
    val ops=getSystemService(AppOpsManager::class.java)?:return false
    return runCatching {
        val op=AppOpsManager.OPSTR_GET_USAGE_STATS
        @Suppress("DEPRECATION")
        val state=if(Build.VERSION.SDK_INT>=29)ops.unsafeCheckOpNoThrow(op,Process.myUid(),packageName)
            else ops.checkOpNoThrow(op,Process.myUid(),packageName)
        state==AppOpsManager.MODE_ALLOWED
    }.getOrDefault(false)
}
fun Context.labelFor(pkg:String)=runCatching{packageManager.getApplicationLabel(packageManager.getApplicationInfo(pkg,0)).toString()}.getOrDefault(pkg)
fun Context.selectProfile(pkg:String):Profile {
    if(pkg.isBlank() || !prefs.getBoolean("auto",false))return profile
    Profile.entries.find{it.name==prefs.getString("rule.$pkg",null)}?.let{return it}
    return when(runCatching{packageManager.getApplicationInfo(pkg,0).category}.getOrNull()){
        ApplicationInfo.CATEGORY_GAME -> Profile.GAME
        ApplicationInfo.CATEGORY_MAPS -> Profile.MAP
        ApplicationInfo.CATEGORY_AUDIO, ApplicationInfo.CATEGORY_VIDEO -> Profile.MEDIA
        ApplicationInfo.CATEGORY_IMAGE -> Profile.ART
        ApplicationInfo.CATEGORY_PRODUCTIVITY -> Profile.WORK
        else -> if(pkg.contains("browser") || pkg.contains("chrome")) Profile.WEB else profile
    }
}
class Foreground(private val context:Context){
    private var since=0L
    private val session=AppSession()
    private val home by lazy {
        val intent=Intent(Intent.ACTION_MAIN).addCategory(Intent.CATEGORY_HOME)
        context.packageManager.resolveActivity(intent,android.content.pm.PackageManager.MATCH_DEFAULT_ONLY)
            ?.activityInfo?.packageName.orEmpty()
    }
    val recent get()=session.recent
    @android.annotation.SuppressLint("InlinedApi")
    fun read():String{
        if(!context.prefs.getBoolean("auto",false)||!context.usageGranted()){
            session.reset();since=0L;return ""
        }
        val now=System.currentTimeMillis()
        if(since==0L || now<since || now-since>60000){
            since=now-300000
            session.reset()
        }
        val events=context.getSystemService(UsageStatsManager::class.java)?.queryEvents(since,now)
            ?:run{session.reset();return ""}
        val e=UsageEvents.Event()
        while(events.hasNextEvent()){
            events.getNextEvent(e)
            val pkg=e.packageName.orEmpty()
            when(e.eventType){
                UsageEvents.Event.ACTIVITY_RESUMED -> session.resume(pkg,e.className.orEmpty(),
                    externalApp(pkg,context.packageName,home))
                UsageEvents.Event.ACTIVITY_PAUSED -> session.pause(pkg,e.className.orEmpty())
                UsageEvents.Event.SCREEN_NON_INTERACTIVE,UsageEvents.Event.DEVICE_SHUTDOWN ->
                    session.resume("","",false)
            }
        }
        since=now-1000
        return session.current
    }
}
data class Reading(val battery:String,val temp:String,val used:Int,val free:String,val total:String,val thermal:String)
fun Context.reading():Reading {
    val mem=ActivityManager.MemoryInfo()
    getSystemService(ActivityManager::class.java)?.getMemoryInfo(mem)
    check(mem.totalMem>0)
    fun gb(v:Long)=String.format(Locale.US,"%.2f",v/1073741824.0)
    val bat=registerReceiver(null,IntentFilter(Intent.ACTION_BATTERY_CHANGED))
    val scale=bat?.getIntExtra(BatteryManager.EXTRA_SCALE,0)?:0
    val level=bat?.getIntExtra(BatteryManager.EXTRA_LEVEL,-1)?:-1
    val temp=bat?.getIntExtra(BatteryManager.EXTRA_TEMPERATURE,Int.MIN_VALUE)?:Int.MIN_VALUE
    val status=if(Build.VERSION.SDK_INT>=29)getSystemService(PowerManager::class.java)?.currentThermalStatus else null
    return Reading(if(level>=0 && scale>0)"${100*level/scale}%" else "—",
        if(temp==Int.MIN_VALUE)"—" else "${temp/10f} °C",
        (100-100*mem.availMem/mem.totalMem).toInt(),
        gb(mem.availMem),gb(mem.totalMem),
        when(status){0->"Норма";1->"Лёгкий нагрев";2->"Умеренный";null->"Нет данных";else->"Сильный нагрев"})
}

// Called exclusively by the telemetry thread. The session covers only our own work.
@android.annotation.TargetApi(31)
class Hints(context:Context) {
    private val manager=context.getSystemService(PerformanceHintManager::class.java)
    private var session:PerformanceHintManager.Session?=null
    private var target=0L
    fun begin(p:Profile,hot:Boolean){
        val goal=when{
            hot->20L
            p==Profile.GAME || p==Profile.ART->8L
            p==Profile.ECO->24L
            else->14L
        }*1_000_000L
        runCatching{
            if(session==null) session=manager?.createHintSession(intArrayOf(Process.myTid()),goal)
            else if(goal!=target) session?.updateTargetWorkDuration(goal)
            target=goal
        }.onFailure{close()}
    }
    fun end(start:Long){
        runCatching{session?.reportActualWorkDuration(maxOf(1L,System.nanoTime()-start))}
    }
    fun close(){runCatching{session?.close()};session=null}
}
