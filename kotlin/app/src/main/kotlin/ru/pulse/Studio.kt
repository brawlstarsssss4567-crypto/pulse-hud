package ru.pulse

import android.content.*
import android.graphics.Bitmap
import android.opengl.GLSurfaceView
import android.os.*
import android.view.*
import android.widget.*
import androidx.core.content.FileProvider
import org.json.*
import java.io.File
import java.util.Locale

fun sessionHistory(p:SharedPreferences)=runCatching{JSONArray(p.getString("scores","[]"))}.getOrDefault(JSONArray())
fun Double.fmt()=String.format(Locale.US,"%.1f",this)
fun Context.studioPreset()=mode.config.copy(eclipse=prefs.getBoolean("eclipse",true))
fun Context.customConfig():Config {
    val r=prefs.getBoolean("rays",true)
    return Config(prefs.getInt("height",540),Scale.entries.find{it.name==prefs.getString("scale","")}?:Scale.SR,
        r,r && prefs.getBoolean("soft",true),prefs.getBoolean("history",true),
        eclipse=prefs.getBoolean("eclipse",true),ao=prefs.getBoolean("ao",true),
        clean=prefs.getBoolean("clean",true),midpoint=prefs.getBoolean("mid",false))
}

class WideStudio:Studio()

open class Studio:Page(){
    private lateinit var surface:GLSurfaceView
    private lateinit var renderer:Renderer
    private lateinit var stats:TextView
    private lateinit var summary:TextView
    private lateinit var plot:FramePlot
    private lateinit var graphLabel:TextView
    private var active=false
    private var saved=false
    private var done=false
    private var sharing=false
    private val series=mutableListOf<Score>()
    private val paired by lazy { intent.getBooleanExtra("paired",false) }
    private val boost by lazy { intent.getBooleanExtra("boost",false) }
    private val custom by lazy { intent.getBooleanExtra("custom",false) }
    private val main=Handler(Looper.getMainLooper())
    private val thermal=object:Runnable {
        override fun run(){
            renderer.hot=Build.VERSION.SDK_INT>=29 && prefs.getBoolean("metrics",false) &&
                (getSystemService(PowerManager::class.java)?.currentThermalStatus?:0)>=3
            if(active && !done)main.postDelayed(this,2000)
        }
    }
    private fun record(c:Config,s:Score,name:String){
        val item=JSONObject().put("name",name).put("at",System.currentTimeMillis())
            .put("desc",c.size+" · "+c.summary).put("fps",s.fps).put("p95",s.p95)
            .put("eligible",s.eligible).put("midpoints",s.midpoints)
            .put("intervalsMs",JSONArray(s.times)).put("history",c.history).put("cap",c.cap).put("display",surface.width.toString()+"×"+surface.height)
        val old=sessionHistory(prefs)
        val list=JSONArray().put(item)
        for(i in 0 until minOf(19,old.length()))list.put(old.get(i))
        prefs.edit().putString("scores",list.toString()).apply()
    }
    private fun result(c:Config,s:Score,i:Int){
        if(!active || isFinishing || done)return
        val title=if(paired)"A/B  ·  ${"ABBA"[i]}  ·  ${i+1}/4" else if(boost)"SR ×2 + лучи" else if(custom)"Вручную" else mode.title
        stats.text="${s.fps.fmt()} FPS   /   p95 ${s.p95.fmt()} мс\n${c.size}  ·  ${c.scale.title}"+
            (if(c.history && c.scale==Scale.SR)"\nИстория доступна для ${s.eligible} из 60" else "")+
            (if(c.interpolate)"\nПромежуточных кадров · ${s.midpoints}" else "")
        summary.text=c.summary
        plot.show(s.times)
        graphLabel.text=(if(paired)"${"ABBA"[i]}  ·  " else "")+plot.contentDescription
        if(!paired){
            if(!saved){record(c,s,title);saved=true}
            return
        }
        if(i==0)series.clear()
        if(series.size!=i)return
        series+=s
        if(i<3){
            summary.text="Готово ${i+1} из 4  ·  Далее ${"ABBA"[i+1]}"
            return
        }
        done=true
        surface.renderMode=GLSurfaceView.RENDERMODE_WHEN_DIRTY
        val runs=pairedRuns(c.eclipse)
        series.forEachIndexed{j,v->record(runs[j],v,"A/B  ·  ${"ABBA"[j]}  ·  ${j+1}/4")}
        fun pair(key:String,x:Score,y:Score)="$key   ${((x.fps+y.fps)/2).fmt()} FPS   ·   ${((x.p95+y.p95)/2).fmt()} мс"
        stats.text="Серия завершена  ·  Средние FPS и p95\n"+
            pair("A",series[0],series[3])+"\n"+pair("B",series[1],series[2])
        summary.text="A  ·  Линейное ×2    /    B  ·  Mobile SR ×2\nРезультаты четырёх прогонов сохранены."
        prefs.edit().putString("pairedResult",stats.text.toString()+"\n"+c.size+" · "+if(c.eclipse)"Затмение" else "Сетка").apply()
    }
    override fun onCreate(state:Bundle?){
        super.onCreate(state)
        saved=state?.getBoolean("saved")?:false
        val c=when{
            paired->pairedRuns(studioPreset().eclipse).first()
            boost->orbitBoost(studioPreset().eclipse)
            custom->customConfig()
            else->studioPreset()
        }
        val name=if(paired)"A / B   ·   ABBA" else if(boost)"SR ×2 + лучи" else if(custom)"Вручную" else mode.title
        root.addView(LinearLayout(this).apply{
            gravity=Gravity.CENTER_VERTICAL
            pad(12,4)
            label("PULSE   /   $name",15,ember,true,0,1f)
            action("Закрыть"){ finish() }
        },0,LinearLayout.LayoutParams(-1,-2))
        renderer=Renderer(assets,c,!boost && !custom && !paired && mode==Mode.ADAPT,paired,
            {cfg,s,i->runOnUiThread{result(cfg,s,i)}},
            {msg->runOnUiThread{
                done=true
                surface.renderMode=GLSurfaceView.RENDERMODE_WHEN_DIRTY
                (stats.parent as? View)?.visibility=View.VISIBLE
                stats.text="Сцена остановлена. $msg"
                summary.text="Закройте Студию и выберите более лёгкий режим."
            }})
        surface=object:GLSurfaceView(this){
            override fun onMeasure(w:Int,h:Int){
                val width=if(boost)minOf(MeasureSpec.getSize(w),MeasureSpec.getSize(h)*16/9) else MeasureSpec.getSize(w)
                setMeasuredDimension(width,width*9/16)
            }
        }
        surface.setEGLContextClientVersion(3)
        body.add(surface)
        stats=body.label("Прогрев  ·  ${c.size}",17,mint,true,14)
        summary=body.label(c.summary,14,muted)
        plot=FramePlot(this)
        body.addView(plot,LinearLayout.LayoutParams(-1,dp(54)).apply{topMargin=dp(12)})
        graphLabel=body.label("Время кадра  ·  линия 16,7 мс",13,muted)
        body.card {
            if(paired){
                label("Четыре прохода  ·  A B B A",18,bold=true)
                label("A — линейное увеличение. B — сеть ×2 с историей. Одинаковая сцена, освещение, вывод 960×540 и 60 интервалов после прогрева. При уходе в фон незавершённая серия начнётся заново.",14,muted)
            }else{
                if(c.scale==Scale.SR && !c.interpolate){
                    var pos=.5f
                    renderer.split=if(boost)-1f else pos
                    toggle("Слева исходный кадр · справа SR",!boost){renderer.split=if(it)pos else -1f;surface.requestRender()}
                    slider("Разделитель",0,100,50){pos=it/100f;if(renderer.split>=0){renderer.split=pos;surface.requestRender()}}
                }
                toggle("Пауза",false){paused->
                    surface.renderMode=if(paused)GLSurfaceView.RENDERMODE_WHEN_DIRTY else GLSurfaceView.RENDERMODE_CONTINUOUSLY
                    if(!paused)surface.queueEvent{renderer.resetTiming()}
                }
                action("Поделиться кадром",true){shareFrame()}
                label("FPS учитывает только исходные кадры Студии. В журнал попадут первые 60 интервалов после 10 кадров прогрева.",14,muted)
            }
        }
        if(boost){
            body.removeView(surface)
            body.removeView(stats)
            val bar=LinearLayout(this).apply{gravity=Gravity.CENTER_VERTICAL}
            stats.textSize=13f
            stats.maxLines=2
            bar.add(stats,1f)
            var paused=false
            val pause=bar.action("Пауза"){}
            pause.setOnClickListener{
                paused=!paused
                pause.text=if(paused)"Продолжить" else "Пауза"
                surface.renderMode=if(paused)GLSurfaceView.RENDERMODE_WHEN_DIRTY else GLSurfaceView.RENDERMODE_CONTINUOUSLY
                if(!paused)surface.queueEvent{renderer.resetTiming()}
            }
            bar.action("Кадр"){shareFrame()}.contentDescription="Поделиться кадром"
            bar.action("Закрыть"){finish()}
            immersivePreview(surface,bar)
            surface.setOnClickListener{
                bar.visibility=if(bar.visibility==View.VISIBLE)View.GONE else View.VISIBLE
            }
        }
        surface.setRenderer(renderer)
    }
    private fun shareFrame(){
        if(sharing || done || surface.width<=0 || !surface.holder.surface.isValid)return
        sharing=true
        val w=surface.width.coerceAtMost(1920)
        val bitmap=Bitmap.createBitmap(w,w*9/16,Bitmap.Config.ARGB_8888)
        try {
            PixelCopy.request(surface,bitmap,{code->
                if(code!=PixelCopy.SUCCESS){
                    sharing=false
                    bitmap.recycle()
                    toast("Кадр пока недоступен")
                    return@request
                }
                Thread {
                    val file=runCatching{
                        val dir=File(cacheDir,"frames").apply{mkdirs()}
                        dir.listFiles()?.filter{System.currentTimeMillis()-it.lastModified()>86400000}?.forEach{it.delete()}
                        val f=File.createTempFile("Pulse-", ".png",dir)
                        f.outputStream().use{check(bitmap.compress(Bitmap.CompressFormat.PNG,100,it))}
                        FileProvider.getUriForFile(this,"$packageName.frames",f)
                    }.getOrNull()
                    bitmap.recycle()
                    runOnUiThread {
                        sharing=false
                        if(active && !isFinishing){
                            if(file==null)toast("Не удалось создать PNG")
                            else runCatching{
                                val send=Intent(Intent.ACTION_SEND).setType("image/png")
                                    .putExtra(Intent.EXTRA_STREAM,file).addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
                                startActivity(Intent.createChooser(send,"Кадр Pulse"))
                            }.onFailure{toast("Нет приложения для отправки")}
                        }
                    }
                }.start()
            },main)
        }catch(e:IllegalArgumentException){
            bitmap.recycle();sharing=false;toast("Кадр пока недоступен")
        }
    }
    override fun onSaveInstanceState(out:Bundle){out.putBoolean("saved",saved);super.onSaveInstanceState(out)}
    override fun onResume(){
        super.onResume();active=true
        if(!done){thermal.run();surface.onResume()}
    }
    override fun onPause(){
        active=false;main.removeCallbacks(thermal)
        surface.onPause()
        super.onPause()
    }
}
