package ru.pulse

import android.content.Context
import android.graphics.Canvas
import android.graphics.Paint
import android.view.View
import kotlin.math.*

class Benchmark(context:Context, private val done:(String)->Unit):View(context) {
    private val paint=Paint(Paint.ANTI_ALIAS_FLAG)
    private var start=0L
    private var last=0L
    private val intervals=ArrayList<Double>()
    var running=false
        private set
    fun start(){
        start=0L;last=0L;intervals.clear();running=true;invalidate()
    }
    fun cancel(){running=false;invalidate()}
    override fun onDraw(canvas:Canvas){
        canvas.drawColor(ink)
        if(!running)return
        val now=System.nanoTime()
        if(start==0L) start=now
        if(last>0L && now>last)intervals.add((now-last)/1e6)
        last=now
        val t=(now-start)/1e9
        for(i in 0 until 1800){
            val x=(sin(i*12.9898+t*(.8+i%7*.03))*.5+.5)*width
            val y=(cos(i*78.233+t*(.7+i%5*.04))*.5+.5)*height
            paint.color=if(i%2==1)mint else ember
            paint.alpha=(255*(.25+i%6*.1)).toInt()
            canvas.drawCircle(x.toFloat(),y.toFloat(),1f+i%4,paint)
        }
        paint.color=ember
        canvas.drawRect(0f,height-8f,width*(t/20).toFloat(),height.toFloat(),paint)
        if(t<20.0)postInvalidateOnAnimation() else {
            running=false
            val score=measure(intervals,0)
            val low=1000.0/intervals.sorted()[ceil(.99*intervals.size).toInt()-1]
            done("${score.fps.fmt()} FPS   ·   p95 ${score.p95.fmt()} мс\n1% low (p99)  ·  ${low.fmt()} FPS")
        }
    }
}
