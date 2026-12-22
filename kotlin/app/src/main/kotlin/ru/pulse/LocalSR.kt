package ru.pulse

import kotlin.math.*

// Self-supervised residual regression. Learn four subpixel phases on a
// downsampled copy. Hold out entire vertical strips with a guard band.
class LocalSR(private val rgb:IntArray,val width:Int,val height:Int) {
    init { require(width>=48 && height>=48 && width.toLong()*height==rgb.size.toLong()) }
    data class Fit(val kernels:Array<DoubleArray>,val baseline:Double,val learned:Double){
        val useModel get()=baseline>0 && learned < baseline*.995
    }
    private val w=width/2
    private val h=height/2
    private fun luma(c:Int)=((c ushr 16 and 255)*77+(c ushr 8 and 255)*150+(c and 255)*29)/256.0
    private fun low(x:Int,y:Int):Double {
        val i=2*(y*width+x)
        return (luma(rgb[i])+luma(rgb[i+1])+luma(rgb[i+width])+luma(rgb[i+width+1]))*.25
    }
    private fun base(p:DoubleArray,k:Int):Double{
        val x=if(k%2==0)-1 else 1
        val y=if(k<2)-3 else 3
        return (9*p[4]+3*(p[4+x]+p[4+y])+p[4+x+y])/16
    }
    private fun residual(p:DoubleArray,a:DoubleArray):Double{
        var v=0.0
        for(i in 0..8)v+=(p[i]-p[4])*a[i]
        return v.coerceIn(-28.0,28.0)
    }
    fun fit():Fit {
        val mat=Array(9){DoubleArray(13)}
        val patch=DoubleArray(9)
        val weights=Array(4){DoubleArray(9)}
        var linear=0.0
        var model=0.0
        var count=0
        val stride=when(sqrt(w.toDouble()*h/24000).toInt()){0,1->1;2,3->3;4,5->5;else->7}
        for(pass in 0..1){
            for(y in 1 until h-1 step stride){
                if(Thread.interrupted())throw InterruptedException()
                for(x in 1 until w-1 step stride){
                    val offset=x%24
                    if(if(pass==0)offset !in 2..16 else offset !in 19..22)continue
                    for(i in 0..8)patch[i]=low(x+i%3-1,y+i/3-1)
                    if(pass==0){
                        for(i in 0..8)for(j in 0..8)
                            mat[i][j]+=(patch[i]-patch[4])*(patch[j]-patch[4])
                    }
                    for(k in 0..3){
                        val target=luma(rgb[(2*y+k/2)*width+2*x+k%2])
                        val err=target-base(patch,k)
                        if(pass==0){
                            for(i in 0..8)mat[i][9+k]+=(patch[i]-patch[4])*err
                        }else{
                            linear+=err*err
                            val d=err-residual(patch,weights[k])
                            model+=d*d
                            count++
                        }
                    }
                }
            }
            if(pass==0){
                // Positive ridge keeps the normal equations invertible even on flat tiles.
                for(i in 0..8)mat[i][i]+=5000.0
                for(i in 0..8){
                    val pivot=mat[i][i]
                    for(j in i..12)mat[i][j]/=pivot
                    for(r in 0..8)if(i!=r){
                        val factor=mat[r][i]
                        for(j in i..12)mat[r][j]-=factor*mat[i][j]
                    }
                }
                for(k in 0..3)for(i in 0..8)weights[k][i]=mat[i][9+k]
            }
        }
        return Fit(weights,sqrt(linear/max(1,count)),sqrt(model/max(1,count)))
    }
    // One two-row batch per call so the caller can stream straight into a bitmap.
    fun renderRow(y:Int,fit:Fit,out:IntArray){
        val lum=DoubleArray(9)
        val colors=IntArray(9)
        for(x in 0 until width){
            for(i in 0..8){
                val c=rgb[(y+i/3-1).coerceIn(0,height-1)*width+(x+i%3-1).coerceIn(0,width-1)]
                colors[i]=c
                lum[i]=luma(c)
            }
            for(k in 0..3){
                val correction=if(fit.useModel)residual(lum,fit.kernels[k]).roundToInt() else 0
                val dx=if(k%2==0)-1 else 1
                val dy=if(k<2)-3 else 3
                var c=0
                for(j in 0..3){
                    val shift=j*8
                    val value=(9*(colors[4] ushr shift and 255)+3*(colors[4+dx] ushr shift and 255)+
                        3*(colors[4+dy] ushr shift and 255)+(colors[4+dx+dy] ushr shift and 255)+8)/16
                    val v=if(j==3)value else (value+correction).coerceIn(0,255)
                    c=c or (v shl shift)
                }
                out[k/2*2*width+2*x+k%2]=c
            }
        }
    }
}
