package ru.pulse

import android.content.Intent
import android.graphics.*
import android.net.Uri
import android.os.*
import android.view.View
import android.widget.*
import kotlin.math.*

// No library access or persistent URI grant. Files are read and written
// through the two documents the user explicitly chooses.
class Photo:Page(){
    private var worker:Thread?=null
    private var output:Bitmap?=null
    private lateinit var message:TextView
    private lateinit var open:Button
    private lateinit var result:LinearLayout
    private var busy=false

    override fun onCreate(state:Bundle?){
        super.onCreate(state)
        body.row().apply{
            label("PULSE   /   ECLIPSE",14,ember,true,0,1f)
            action("Закрыть"){finish()}
        }
        body.label("Свой кадр ×2",28,Color.WHITE,true,18)
        body.label("Выберите скриншот или фотографию. Pulse обучит локальный фильтр на уменьшенной копии и проверит его на других участках того же кадра.",15,muted, gap=12)
        open=body.action("Выбрать изображение",true){
            runCatching{
                startActivityForResult(Intent(Intent.ACTION_OPEN_DOCUMENT).setType("image/*")
                    .addCategory(Intent.CATEGORY_OPENABLE),11)
            }.onFailure{toast("Не удалось открыть выбор файлов")}
        }
        body.action("Попробовать на затмении"){if(!busy)process(null)}
        message=body.label("Большие файлы сначала уменьшаются с учётом доступной памяти. Для работы нужен кадр от 48×48.",14,mint,gap=12)
        result=LinearLayout(this).apply{orientation=LinearLayout.VERTICAL}
        body.add(result)
    }
    private fun setBusy(value:Boolean){
        busy=value
        open.isEnabled=!value
    }
    @Deprecated("Platform document result")
    override fun onActivityResult(requestCode:Int,resultCode:Int,data:Intent?){
        super.onActivityResult(requestCode,resultCode,data)
        if(resultCode!=RESULT_OK || busy)return
        val uri=data?.data?:return
        if(uri.scheme!="content"){toast("Выберите документ из хранилища");return}
        if(requestCode==11)process(uri)
        if(requestCode==12)save(uri)
    }
    private fun decode(uri:Uri):Bitmap {
        val maxPixels=(Runtime.getRuntime().maxMemory()/92).coerceIn(250000,2650000)
        fun fits(w:Int,h:Int)=w in 1..3840 && h in 1..3840 && w.toLong()*h<=maxPixels
        if(Build.VERSION.SDK_INT>=28){
            return ImageDecoder.decodeBitmap(ImageDecoder.createSource(contentResolver,uri)){ decoder,info,_->
                decoder.allocator=ImageDecoder.ALLOCATOR_SOFTWARE
                decoder.setTargetColorSpace(ColorSpace.get(ColorSpace.Named.SRGB))
                val w=info.size.width
                val h=info.size.height
                if(!fits(w,h)){
                    val scale=min(3840.0/max(w,h),sqrt(maxPixels.toDouble()/w/h))
                    decoder.setTargetSize(max(1,(w*scale).toInt()),max(1,(h*scale).toInt()))
                }
            }
        }
        val opts=BitmapFactory.Options().apply{inJustDecodeBounds=true}
        contentResolver.openInputStream(uri)?.use{BitmapFactory.decodeStream(it,null,opts)}
        require(opts.outWidth>0 && opts.outHeight>0)
        opts.inJustDecodeBounds=false
        while(!fits(opts.outWidth/opts.inSampleSize,opts.outHeight/opts.inSampleSize)){
            require(opts.inSampleSize<65536)
            opts.inSampleSize*=2
        }
        return requireNotNull(contentResolver.openInputStream(uri)?.use{BitmapFactory.decodeStream(it,null,opts)})
    }
    private fun process(uri:Uri?){
        result.removeAllViews()
        output=null
        setBusy(true)
        message.text="Подбор четырёх фильтров для субпикселей…"
        worker=Thread {
            try{
                val source=if(uri==null)requireNotNull(BitmapFactory.decodeResource(resources,R.drawable.eclipse)) else decode(uri)
                val w=source.width
                val h=source.height
                require(min(w,h)>=48 && w.toLong()*h<=2660000)
                val pixels=IntArray(w*h)
                source.getPixels(pixels,0,w,0,0,w,h)
                val model=LocalSR(pixels,w,h)
                val fit=model.fit()
                val bitmap=Bitmap.createBitmap(2*w,2*h,Bitmap.Config.ARGB_8888)
                val row=IntArray(w*4)
                for(y in 0 until h){
                    if(Thread.interrupted())return@Thread
                    model.renderRow(y,fit,row)
                    bitmap.setPixels(row,0,w*2,0,y*2,2*w,2)
                }
                runOnUiThread{
                    if(!isDestroyed && !isFinishing){
                        setBusy(false)
                        display(source,bitmap,fit)
                    }
                }
            }catch(_:InterruptedException){return@Thread}
            catch(_:OutOfMemoryError){failure("Не хватает памяти. Выберите кадр поменьше.")}
            catch(_:Exception){failure("Не удалось прочитать кадр. Попробуйте PNG или JPEG размером от 48×48.")}
        }.also{it.start()}
    }
    private fun failure(reason:String)=runOnUiThread{
        if(!isDestroyed){setBusy(false);message.text=reason}
    }
    private fun display(input:Bitmap,image:Bitmap,fit:LocalSR.Fit){
        output=image
        val mode=if(fit.useModel)"Применён обученный фильтр" else "Выбрано линейное ×2. У фильтра нет уверенного выигрыша."
        message.text="${input.width}×${input.height} → ${image.width}×${image.height}\n$mode"
        val preview=object:View(this){
            var split=.5f
            var zoom=false
            private val paint=Paint(Paint.FILTER_BITMAP_FLAG)
            private val line=Paint().apply{color=ember;strokeWidth=dp(2).toFloat()}
            private val bounds=RectF()
            override fun onDraw(canvas:Canvas){
                val scale=min(width.toFloat()/image.width,height.toFloat()/image.height)*(if(zoom)3f else 1f)
                val x=image.width*scale*.5f
                val y=image.height*scale*.5f
                bounds.set(width*.5f-x,height*.5f-y,width*.5f+x,height*.5f+y)
                canvas.drawBitmap(image,null,bounds,paint)
                canvas.save()
                canvas.clipRect(0f,0f,width*split,height.toFloat())
                canvas.drawBitmap(input,null,bounds,paint)
                canvas.restore()
                canvas.drawLine(width*split,0f,width*split,height.toFloat(),line)
            }
        }
        result.card{
            label("Слева оригинал  ·  Справа ×2",14,muted)
            addView(preview,LinearLayout.LayoutParams(-1,dp(244)))
            slider("Разделитель",0,100,50){preview.split=it/100f;preview.invalidate()}
            toggle("Рассмотреть центр",false){preview.zoom=it;preview.invalidate()}
            action("Сохранить PNG",true){
                if(!busy)runCatching{
                    startActivityForResult(Intent(Intent.ACTION_CREATE_DOCUMENT)
                        .addCategory(Intent.CATEGORY_OPENABLE).setType("image/png")
                        .putExtra(Intent.EXTRA_TITLE,"Pulse-Eclipse-x2.png"),12)
                }.onFailure{toast("Не удалось открыть сохранение")}
            }
            label("Ошибка яркости на контрольных участках уменьшенной копии. Меньше — лучше.",14,muted)
            label("Линейное ${fit.baseline.fmt()}   ·   Фильтр ${fit.learned.fmt()}",14,mint,true)
        }
    }
    private fun save(uri:Uri){
        val bitmap=output?:return
        setBusy(true)
        message.text="Сохранение PNG…"
        worker=Thread{
            val ok=runCatching{
                contentResolver.openOutputStream(uri,"wt")?.use{bitmap.compress(Bitmap.CompressFormat.PNG,100,it)}==true
            }.getOrDefault(false)
            failure(if(ok)"Кадр сохранён · ${bitmap.width}×${bitmap.height}" else "Ошибка записи. Выберите другой файл.")
        }.also{it.start()}
    }
    override fun onDestroy(){worker?.interrupt();super.onDestroy()}
}
