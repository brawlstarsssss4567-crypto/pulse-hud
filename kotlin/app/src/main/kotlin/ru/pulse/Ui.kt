package ru.pulse

import android.app.*
import android.content.*
import android.graphics.*
import android.graphics.drawable.GradientDrawable
import android.view.*
import android.widget.*

val ink=Color.rgb(10,12,22)
val panel=Color.rgb(24,28,46)
val ember=Color.rgb(191,176,255)
val mint=Color.rgb(104,238,215)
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
    v.background=context.round(if(primary)ember else Color.rgb(42,48,72),22)
    v.pad(10,12);v.minimumHeight=context.dp(48)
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

// Each column is one measured source-frame interval. Scale extends to the
// slowest frame, with a 16.7 ms guide and a minimum 33.3 ms range.
class FramePlot(context:Context):View(context){
    private val paint=Paint(Paint.ANTI_ALIAS_FLAG)
    private var values=emptyList<Double>()
    fun show(times:List<Double>){
        values=times
        val misses=times.count{it>1000.0/60}
        contentDescription="Дольше 16,7 мс · $misses из ${times.size}"
        invalidate()
    }
    override fun onDraw(canvas:Canvas){
        if(values.isEmpty())return
        val ceiling=maxOf(1000.0/30,values.max())
        val step=width.toFloat()/values.size
        val unit=height/ceiling
        val limit=1000.0/60
        values.forEachIndexed{i,v->
            paint.color=if(v>limit)ember else mint
            canvas.drawRoundRect((i+.12f)*step,height-(v*unit).toFloat(),(i+.88f)*step,height.toFloat(),2f,2f,paint)
        }
        paint.color=Color.WHITE
        paint.strokeWidth=1.5f
        val y=height-(unit*limit).toFloat()
        canvas.drawLine(0f,y,width.toFloat(),y,paint)
    }
}

class NavGlyph(private val index:Int,private val size:Int):android.graphics.drawable.Drawable(){
    private val pen=Paint(Paint.ANTI_ALIAS_FLAG).apply{
        style=Paint.Style.STROKE
        strokeWidth=1.8f
        strokeJoin=Paint.Join.ROUND
        strokeCap=Paint.Cap.ROUND
    }
    private val shape=Path().apply{
        fun line(vararg p:Int){
            moveTo(p[0].toFloat(),p[1].toFloat())
            for(i in 2 until p.size step 2)lineTo(p[i].toFloat(),p[i+1].toFloat())
        }
        when(index){
            0->line(3,10,12,3,21,10,21,21,15,21,15,14,9,14,9,21,3,21,3,10)
            1->line(2,13,7,13,10,5,14,19,17,11,22,11)
            2->{
                addCircle(12f,12f,7f,Path.Direction.CW)
                addOval(1f,9f,23f,15f,Path.Direction.CW)
                transform(Matrix().apply{setRotate(-25f,12f,12f)})
            }
            3->{
                line(3,9,3,4,8,4);line(16,4,21,4,21,9)
                line(3,15,3,20,8,20);line(16,20,21,20,21,15)
                line(9,12,15,12);line(12,9,12,15)
            }
            else->{addRoundRect(5f,2f,19f,22f,3f,3f,Path.Direction.CW);line(11,18,13,18)}
        }
    }
    init{setBounds(0,0,size,size)}
    override fun draw(canvas:Canvas){
        canvas.save()
        canvas.scale(size/24f,size/24f)
        canvas.drawPath(shape,pen)
        canvas.restore()
    }
    fun select(selected:Boolean){pen.color=if(selected)ember else muted;invalidateSelf()}
    override fun setAlpha(alpha:Int){pen.alpha=alpha}
    override fun setColorFilter(filter:ColorFilter?){pen.colorFilter=filter}
    @Deprecated("Deprecated in Android")
    override fun getOpacity()=PixelFormat.TRANSLUCENT
}

// Keep the camera aspect on tablets, split screens and devices ignoring orientation requests.
fun Activity.immersivePreview(content:View,controls:LinearLayout){
    val stage=FrameLayout(this).apply{setBackgroundColor(Color.BLACK)}
    stage.addView(content,FrameLayout.LayoutParams(-1,-1,Gravity.CENTER))
    controls.setBackgroundColor(0x9a090b16.toInt())
    stage.addView(controls,FrameLayout.LayoutParams(-1,-2,Gravity.TOP))
    setContentView(stage)
    androidx.core.view.WindowCompat.setDecorFitsSystemWindows(window,false)
    val controller=androidx.core.view.WindowCompat.getInsetsController(window,stage)
    controller.systemBarsBehavior=androidx.core.view.WindowInsetsControllerCompat.BEHAVIOR_SHOW_TRANSIENT_BARS_BY_SWIPE
    controller.hide(androidx.core.view.WindowInsetsCompat.Type.systemBars())
    androidx.core.view.ViewCompat.setOnApplyWindowInsetsListener(stage){_,insets->
        val safe=insets.getInsets(androidx.core.view.WindowInsetsCompat.Type.displayCutout())
        controls.setPadding(dp(12)+safe.left,dp(4)+safe.top,dp(12)+safe.right,dp(4))
        insets
    }
}
