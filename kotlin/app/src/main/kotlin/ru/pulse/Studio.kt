package ru.pulse

import android.opengl.GLSurfaceView
import android.os.Bundle
import android.view.*
import android.widget.*
import org.json.*
import java.util.Locale

fun sessionHistory(p:android.content.SharedPreferences)=runCatching{JSONArray(p.getString("scores","[]"))}.getOrDefault(JSONArray())
fun Double.fmt()=String.format(Locale.US,"%.1f",this)
class Studio:Page(){
    private lateinit var surface:GLSurfaceView
    private lateinit var renderer:Renderer
    private var paused=false
    private var active=false
    private var saved=false
    private lateinit var stats:TextView
    override fun onCreate(state:Bundle?){
        super.onCreate(state)
        val m=mode
        val custom=intent.getBooleanExtra("custom",false)
        val c=if(custom) customConfig() else m.config
        val name=if(custom)"Вручную" else m.title
        root.addView(LinearLayout(this).apply{
            gravity=Gravity.CENTER_VERTICAL
            pad(12,4)
            label("PULSE   /   $name",15,ember,true,0,1f)
            action("Закрыть"){ finish() }
        },0,LinearLayout.LayoutParams(-1,-2))
        stats=TextView(this).apply{pad(16,8);setTextColor(mint);text="Прогрев  ·  ${c.size}";textSize=16f}
        renderer=Renderer(assets,c,!custom && m==Mode.ADAPT,{cfg,score->
            runOnUiThread{
                if(active && !isFinishing && !paused){
                    val desc="${cfg.size}  ·  ${cfg.scale.title}  ·  "+when{cfg.soft->"мягкие тени";cfg.rays->"жёсткие тени";else->"без лучей"}
                    stats.text="${score.fps.fmt()} FPS   /   p95 ${score.p95.fmt()} мс\n$desc"+
                        if(cfg.scale==Scale.SR)"\nИстория доступна для ${score.eligible} из 60 кадров" else ""
                    if(!saved){
                        val item=JSONObject().put("name",name).put("at",System.currentTimeMillis()).put("desc",desc)
                            .put("fps",score.fps).put("p95",score.p95).put("eligible",score.eligible)
                            .put("history",cfg.history).put("cap",cfg.cap).put("display",surface.width.toString()+"×"+surface.height)
                        val old=sessionHistory(prefs)
                        val list=JSONArray().put(item)
                        for(i in 0 until minOf(19,old.length())) list.put(old.get(i))
                        prefs.edit().putString("scores",list.toString()).apply()
                        saved=true
                    }
                }
            }
        },{ msg->runOnUiThread{stats.text="Сцена остановлена. $msg\nПопробуйте линейный режим."} })
        surface=object:GLSurfaceView(this){
            override fun onMeasure(w:Int,h:Int){
                val width=MeasureSpec.getSize(w)
                setMeasuredDimension(width,width*9/16)
            }
        }
        surface.setEGLContextClientVersion(3)
        surface.setRenderer(renderer)
        body.add(surface)
        body.add(stats)
        body.card {
            lateinit var button:Button
            button=action("Пауза",true){
                paused=!paused
                if(paused)surface.onPause() else surface.onResume()
                button.text=if(paused)"Продолжить" else "Пауза"
            }
            if(c.scale==Scale.SR){
                var pos=.5f
                toggle("Слева линейное увеличение",false){renderer.split=if(it) pos else -1f}
                slider("Разделитель",0,100,50){pos=it/100f;if(renderer.split>=0)renderer.split=pos}
            }
            label("После 10 кадров прогрева первый замер за 60 интервалов попадёт в историю. Дальше показатели обновляются вживую.",14,muted,gap=12)
        }
    }
    override fun onResume(){super.onResume();active=true;if(!paused)surface.onResume()}
    override fun onPause(){active=false;if(!paused)surface.onPause();super.onPause()}
}
fun android.content.Context.customConfig():Config {
    val r=prefs.getBoolean("rays",true)
    return Config(prefs.getInt("height",540),Scale.entries.find{it.name==prefs.getString("scale","")}?:Scale.SR,
        r,r && prefs.getBoolean("soft",true),prefs.getBoolean("history",true))
}
