package ru.pulse

enum class Profile(val title:String, val delayMs:Long) {
    AUTO("Astra Adaptive",4000), GAME("Игровой контур",2000), WEB("Браузер",3500),
    WORK("Работа",5500), MEDIA("Мультимедиа",9000), MAP("Навигация",7000),
    ART("Творчество",2500), ECO("Экономия",18000)
}
enum class Scale(val title:String) { SR("Mobile SR ×2"), LINEAR("Линейный ×2"), NATIVE("Нативный") }
data class Config(val h:Int, val scale:Scale, val rays:Boolean=false, val soft:Boolean=false,
                  val history:Boolean=true, val cap:Int=0, val eclipse:Boolean=true,
                  val ao:Boolean=true, val clean:Boolean=true, val midpoint:Boolean=false) {
    val w get()=h*16/9
    val divisor get()=if(scale==Scale.NATIVE) 1 else 2
    val size get()="${w/divisor}×${h/divisor} → ${w}×$h"
    val interpolate get()=midpoint && scale==Scale.SR
    val lighting get()=rays && ao
    val summary get()=listOfNotNull(
        if(eclipse)"Затмение" else "Сетка",scale.title,
        if(rays) (if(soft)"мягкие тени" else "тени") + " и отражения" else null,
        if(lighting) (if(clean)"AO + сеть" else "AO") else null,
        if(scale==Scale.SR && history)"история" else null,
        if(interpolate)"промежуточные кадры" else null
    ).joinToString(" · ")
    fun lighter()=when {
        h>540 -> copy(h=540)
        h>360 -> copy(h=360)
        else -> copy(rays=false,soft=false)
    }
}
enum class Mode(val title:String,val config:Config,val description:String) {
    ADAPT("Адаптивный",Config(720,Scale.SR,true,true),"Снижает разрешение и отключает лучи при просадках"),
    FAST("Максимум FPS",Config(360,Scale.LINEAR),"Минимальная нагрузка без отражений"),
    PRO("Соревновательный",Config(540,Scale.LINEAR),"Чётче, с линейным увеличением"),
    BALANCE("Баланс",Config(540,Scale.SR,true),"Нейросетевое увеличение и жёсткие тени"),
    COOL("Термоконтроль",Config(360,Scale.SR,cap=30),"Ограничение до 30 кадров/с"),
    ECO("Экономия",Config(360,Scale.LINEAR,cap=24),"Ограничение до 24 кадров/с");
    fun interval(p:Profile)=if(p!=Profile.GAME) p.delayMs else when(this){
        FAST -> 6000L
        PRO -> 4000L
        else -> p.delayMs
    }
}
class Adaptive {
    private var slow=0
    fun sample(c:Config,fps:Double):Config {
        slow=if(fps<52) slow+1 else 0
        if(slow<2) return c
        slow=0
        return c.lighter()
    }
}
data class Score(val fps:Double,val p95:Double,val eligible:Int,val midpoints:Int=0,val times:List<Double> = emptyList())
fun measure(times:List<Double>, eligible:Int):Score {
    require(times.isNotEmpty() && times.all{it.isFinite() && it>0})
    return Score(1000/times.average(), times.sorted()[kotlin.math.ceil(times.size*.95).toInt()-1],eligible,times=times.toList())
}

fun pairedRuns(eclipse:Boolean):List<Config> {
    val a=Config(540,Scale.LINEAR,true,true,history=false,eclipse=eclipse)
    val b=a.copy(scale=Scale.SR,history=true)
    return listOf(a,b,b,a)
}
fun trajectory(frame:Int)=frame/60f

// Prefix-filter system surfaces before updating the remembered app.
fun externalApp(pkg:String,self:String,home:String)=pkg.isNotBlank() && pkg!=self &&
    pkg!=home && pkg !in setOf("com.android.systemui","com.android.settings",
        "com.android.permissioncontroller","com.google.android.permissioncontroller")

// A pause for the old activity can arrive after a new activity in the same package.
class AppSession {
    var current=""
        private set
    var recent=""
        private set
    private var screen=""
    fun resume(pkg:String,activity:String,external:Boolean){
        current=if(external)pkg else ""
        screen=activity
        if(external)recent=pkg
    }
    fun pause(pkg:String,activity:String){
        if(pkg==current && (screen==activity || screen.isEmpty() || activity.isEmpty()))current=""
    }
    fun reset(){current="";recent="";screen=""}
}

// Independent of the selected benchmark and custom profiles.
fun orbitBoost(eclipse:Boolean)=Config(540, Scale.SR, rays=true, soft=true,
    history=true, eclipse=eclipse, ao=true, clean=true)
