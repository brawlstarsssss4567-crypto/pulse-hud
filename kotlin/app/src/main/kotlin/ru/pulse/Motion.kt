package ru.pulse

import kotlin.math.*

// Estimate a translation in each block using sparse luminance samples.
// With ambiguous matches or abrupt changes prefer the new frame.
object Motion {
    fun size(w:Int,h:Int):Pair<Int,Int>{
        val scale=min(1.0,480.0/max(w,h).coerceAtLeast(1))
        return max(1,(w*scale).roundToInt()) to max(1,(h*scale).roundToInt())
    }
    private fun y(v:Int)=((v shr 16 and 255)+2*(v shr 8 and 255)+(v and 255)) shr 2
    private fun rgb(r:Int,g:Int,b:Int)=0xff000000.toInt() or (r.coerceIn(0,255) shl 16) or
        (g.coerceIn(0,255) shl 8) or b.coerceIn(0,255)
    fun sharpen(src:IntArray,out:IntArray,w:Int,h:Int,strength:Int=50){
        src.copyInto(out)
        val gain=strength.coerceIn(0,100)
        if(gain==0)return
        for(j in 1 until h-1)for(i in 1 until w-1){
            val p=j*w+i
            val v=src[p]
            val d=((4*y(v)-y(src[p-1])-y(src[p+1])-y(src[p-w])-y(src[p+w]))*gain/350).coerceIn(-24,24)
            out[p]=rgb((v shr 16 and 255)+d,(v shr 8 and 255)+d,(v and 255)+d)
        }
    }
    fun midpoint(a:IntArray,b:IntArray,out:IntArray,w:Int,h:Int):Boolean{
        b.copyInto(out)
        var accepted=0
        for(top in 6 until h-17 step 12)for(left in 6 until w-17 step 12){
            var best=Int.MAX_VALUE
            var offset=0
            var still=0
            for(dy in -3..3)for(dx in -3..3){
                val delta=dy*w+dx
                var cost=abs(dx)+abs(dy)
                for(j in 1..10 step 3)for(i in 1..10 step 3){
                    val p=(top+j)*w+left+i
                    cost+=abs(y(a[p-delta])-y(b[p+delta]))
                }
                if(delta==0)still=cost
                if(cost<best){best=cost;offset=delta}
            }
            if(best>240 || offset==0 || best+26>=still)continue
            accepted++
            for(j in 0..11)for(i in 0..11){
                val p=(top+j)*w+left+i
                val x=a[p-offset];val z=b[p+offset]
                if(abs(y(x)-y(z))<38)out[p]=(x and z)+(((x xor z) and 0xfefefe) ushr 1)
            }
        }
        return accepted>0
    }
}

// Fit a portrait or landscape frame in a QHD box without changing its aspect ratio.
fun liveInput(w:Int,h:Int,limited:Boolean,fast:Boolean=false):Pair<Int,Int>{
    require(w>0 && h>0)
    val ratio=min(1280.0/max(w,h),720.0/min(w,h)) * when{limited->.5;fast->.75;else->1.0}
    return max(1,(w*ratio).roundToInt()) to max(1,(h*ratio).roundToInt())
}
