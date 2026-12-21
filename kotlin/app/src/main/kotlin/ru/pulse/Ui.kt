package ru.pulse

import android.app.*
import android.content.*
import android.graphics.*
import android.graphics.drawable.GradientDrawable
import android.view.*
import android.widget.*

val ink=Color.rgb(12,13,18)
val panel=Color.rgb(26,28,37)
val ember=Color.rgb(255,158,103)
val mint=Color.rgb(126,232,206)
val muted=Color.rgb(188,191,207)
val Context.prefs get()=getSharedPreferences("nova",Context.MODE_PRIVATE)
val Context.mode get()=Mode.entries.find{it.name==prefs.getString("mode","")}?:Mode.ADAPT
val Context.profile get()=Profile.entries.find{it.name==prefs.getString("profile","")}?:Profile.AUTO
fun Context.dp(i:Int)=(i*resources.displayMetrics.density+.5f).toInt()
fun Context.round(fill:Int,r:Int=20,line:Int=Color.TRANSPARENT)=GradientDrawable().apply{
    setColor(fill);cornerRadius=dp(r).toFloat();setStroke(dp(1),line)
}
fun View.pad(x:Int,y:Int=x)=setPadding(context.dp(x),context.dp(y),context.dp(x),context.dp(y))
fun LinearLayout.add(v:View,weight:Float=0f,gap:Int=0){
    val row=orientation==LinearLayout.HORIZONTAL
    addView(v,LinearLayout.LayoutParams(if(!row) -1 else if(weight>0) 0 else -2,-2,weight).apply{
        if(row) marginStart=context.dp(gap) else topMargin=context.dp(gap)
    })
}
fun LinearLayout.label(s:String,size:Int=15,color:Int=Color.WHITE,bold:Boolean=false,gap:Int=4,weight:Float=0f)=TextView(context).also{
    it.text=s;it.textSize=size.toFloat();it.setTextColor(color)
    it.setLineSpacing(0f,1.08f)
    if(bold)it.typeface=Typeface.DEFAULT_BOLD
    add(it,weight,gap)
}
fun LinearLayout.row()=LinearLayout(context).also{it.gravity=Gravity.CENTER_VERTICAL;add(it,gap=4)}
fun LinearLayout.card(block:LinearLayout.()->Unit)=LinearLayout(context).also{
    it.orientation=LinearLayout.VERTICAL
    it.background=context.round(panel,22,Color.rgb(47,50,62))
    it.pad(16);add(it,gap=12);it.block()
}
fun LinearLayout.action(title:String,primary:Boolean=false,weight:Float=0f,click:()->Unit)=Button(context).also{ v->
    v.text=title;v.isAllCaps=false;v.textSize=15f
    v.setTextColor(if(primary)ink else Color.WHITE)
    v.background=context.round(if(primary)ember else Color.rgb(45,48,61),15)
    v.pad(10,11);v.minimumHeight=context.dp(48)
    v.setOnClickListener{ v.animate().cancel();v.alpha=.65f;v.animate().alpha(1f).setDuration(180).start();click() }
    add(v,weight,8)
}
fun LinearLayout.toggle(title:String,on:Boolean,change:(Boolean)->Unit)=Switch(context).also{
    it.text=title;it.isChecked=on;it.textSize=15f;it.setTextColor(Color.WHITE)
    it.minimumHeight=context.dp(48);it.setPadding(0,0,context.dp(3),0)
    it.setOnCheckedChangeListener{_,b->change(b)}
    add(it,gap=6)
}
fun LinearLayout.slider(title:String,low:Int,high:Int,value:Int,change:(Int)->Unit){
    val text=label("$title  ·  $value%",14,muted,gap=12)
    val bar=SeekBar(context)
    bar.max=high-low;bar.progress=value-low;bar.minimumHeight=context.dp(44)
    bar.setOnSeekBarChangeListener(object:SeekBar.OnSeekBarChangeListener{
        override fun onProgressChanged(s:SeekBar,p:Int,user:Boolean){
            text.text="$title  ·  ${p+low}%"
            if(user) change(p+low)
        }
        override fun onStartTrackingTouch(s:SeekBar){}
        override fun onStopTrackingTouch(s:SeekBar){}
    })
    add(bar)
}
fun Activity.pick(title:String,options:List<String>,select:(Int)->Unit){
    AlertDialog.Builder(this).setTitle(title).setItems(options.toTypedArray()){_,i->select(i)}.show()
}
fun Context.toast(s:String)=Toast.makeText(this,s,Toast.LENGTH_SHORT).show()
open class Page:Activity(){
    lateinit var root:LinearLayout
    lateinit var scroll:ScrollView
    lateinit var body:LinearLayout
    override fun onCreate(state:android.os.Bundle?){
        super.onCreate(state)
        root=LinearLayout(this).apply{orientation=LinearLayout.VERTICAL;setBackgroundColor(ink)}
        @Suppress("DEPRECATION")
        if(android.os.Build.VERSION.SDK_INT in 30..34)window.setDecorFitsSystemWindows(false)
        root.setOnApplyWindowInsetsListener{v,i->
            if(android.os.Build.VERSION.SDK_INT>=30){
                val b=i.getInsets(WindowInsets.Type.systemBars() or WindowInsets.Type.displayCutout())
                v.setPadding(b.left,b.top,b.right,b.bottom)
            }
            i
        }
        scroll=ScrollView(this)
        body=LinearLayout(this).apply{orientation=LinearLayout.VERTICAL;pad(16,18)}
        scroll.addView(body,FrameLayout.LayoutParams(-1,-2))
        root.addView(scroll,LinearLayout.LayoutParams(-1,0,1f))
        setContentView(root)
    }
}
