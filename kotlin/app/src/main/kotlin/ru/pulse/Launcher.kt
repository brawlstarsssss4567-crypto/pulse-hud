package ru.pulse

import android.app.*
import android.content.*
import android.content.pm.ApplicationInfo
import android.graphics.Color
import android.os.*
import android.view.*
import android.widget.*


class Launcher:Activity(){
    private data class Entry(val pkg:String,val title:String,val game:Boolean)
    private val catalog=mutableListOf<Entry>()
    private var shown=listOf<Entry>()
    private var category=0
    private lateinit var query:EditText
    private lateinit var count:TextView
    private lateinit var grid:GridView
    private val tabs=mutableListOf<Button>()
    private val modes=listOf("Быстрый SR","Чёткость 2К","Плавность","Без Live")
    private val tiles=object:BaseAdapter(){
        override fun getCount()=shown.size
        override fun getItem(i:Int)=shown[i]
        override fun getItemId(i:Int)=i.toLong()
        override fun getView(i:Int,old:View?,parent:ViewGroup):View{
            val g=shown[i]
            val tile=old as? LinearLayout?:LinearLayout(this@Launcher).apply{
                orientation=LinearLayout.VERTICAL
                gravity=Gravity.CENTER
                pad(5,12)
                addView(ImageView(context),LinearLayout.LayoutParams(dp(42),dp(42)))
                label("",13,Color.WHITE,true,8).apply{gravity=Gravity.CENTER;setLines(2);ellipsize=android.text.TextUtils.TruncateAt.END}
                label("",11,mint,false,2).apply{gravity=Gravity.CENTER;maxLines=1}
            }
            tile.background=round(if(isStar(g))0xff273b44.toInt() else panel,18)
            (tile.getChildAt(0) as ImageView).setImageDrawable(runCatching{packageManager.getApplicationIcon(g.pkg)}.getOrNull())
            (tile.getChildAt(1) as TextView).text=(if(isStar(g))"★ " else "")+g.title
            (tile.getChildAt(2) as TextView).text=modes[modeOf(g)]
            tile.contentDescription=g.title+" · "+modes[modeOf(g)]
            return tile
        }
    }
    private fun isStar(g:Entry)=prefs.getBoolean("star."+g.pkg,false)
    private fun modeOf(g:Entry)=prefs.getInt("launchMode."+g.pkg,if(Build.VERSION.SDK_INT>=34)0 else 3).coerceIn(0,3)
    override fun onCreate(state:Bundle?){
        super.onCreate(state)
        val root=LinearLayout(this).apply{orientation=LinearLayout.VERTICAL;setBackgroundColor(ink)}
        root.setOnApplyWindowInsetsListener{view,ins->
            if(Build.VERSION.SDK_INT>=30){
                val i=ins.getInsets(WindowInsets.Type.systemBars() or WindowInsets.Type.displayCutout())
                view.setPadding(i.left+dp(12),i.top+dp(8),i.right+dp(12),i.bottom)
            };ins
        }
        root.pad(12,6)
        setContentView(root)
        root.row().apply{
            label("Лаунчер",24,Color.WHITE,true,0,1f)
            action("Закрыть"){finish()}
        }
        query=EditText(this).apply{hint="Поиск приложений";setSingleLine(true);background=round(panel,16);pad(12,9)}
        root.add(query,gap=8)
        val filters=root.row()
        listOf("Все","Игры","★").forEachIndexed{i,name->
            tabs+=filters.action(name,false,1f){category=i;refresh()}.apply{
                if(i==2)contentDescription="Избранное"
            }
        }
        count=root.label("Поиск…",13,mint,gap=10)
        root.label("Касание — запуск. Удержание — режим и избранное. Для Live подтвердите окно в Android.",13,muted)
        grid=GridView(this).apply{
            numColumns=GridView.AUTO_FIT;columnWidth=dp(92);stretchMode=GridView.STRETCH_COLUMN_WIDTH
            verticalSpacing=dp(9);horizontalSpacing=dp(8);adapter=tiles
            setOnItemClickListener{_,_,i,_->launch(shown[i])}
            setOnItemLongClickListener{_,_,i,_->options(shown[i]);true}
        }
        root.addView(grid,LinearLayout.LayoutParams(-1,0,1f).apply{topMargin=dp(10)})
        query.addTextChangedListener(object:android.text.TextWatcher{
            override fun afterTextChanged(s:android.text.Editable?){refresh()}
            override fun beforeTextChanged(s:CharSequence?,start:Int,count:Int,after:Int){}
            override fun onTextChanged(s:CharSequence?,start:Int,before:Int,count:Int){}
        })
        Thread{
            val apps=runCatching{
                packageManager.queryIntentActivities(Intent(Intent.ACTION_MAIN).addCategory(Intent.CATEGORY_LAUNCHER),0)
                    .filter{it.activityInfo.packageName!=packageName}.distinctBy{it.activityInfo.packageName}
                    .map{Entry(it.activityInfo.packageName,it.loadLabel(packageManager).toString(),
                        it.activityInfo.applicationInfo.category==ApplicationInfo.CATEGORY_GAME)}
            }.getOrDefault(emptyList())
            runOnUiThread{if(!isFinishing && !isDestroyed){catalog.addAll(apps);refresh()}}
        }.start()
    }
    private fun refresh(){
        val term=query.text.toString().trim()
        val last=prefs.getString("lastLaunch","")
        shown=catalog.filter{(category==0 || category==1 && it.game || category==2 && isStar(it)) &&
            (it.title.contains(term,true)||it.pkg.contains(term,true))}
            .sortedWith(compareByDescending<Entry>{it.pkg==last}.thenByDescending{isStar(it)}.thenByDescending{it.game}.thenBy{it.title.lowercase()})
        count.text=if(shown.isEmpty())"Здесь пока пусто · проверьте «Все»" else "Доступно · "+shown.size
        tabs.forEachIndexed{i,v->v.background=round(if(i==category)ember else panel,18);v.setTextColor(if(i==category)ink else Color.WHITE)}
        tiles.notifyDataSetChanged()
        grid.setSelection(0)
    }
    private fun options(g:Entry){
        val labels=modes.mapIndexed{i,s->if(modeOf(g)==i)"✓ $s" else s}+
            if(isStar(g))"Убрать из избранного" else "В избранное"
        pick(g.title,labels){i->
            if(i==4)prefs.edit().putBoolean("star."+g.pkg,!isStar(g)).apply()
            else prefs.edit().putInt("launchMode."+g.pkg,i).apply()
            refresh()
        }
    }
    private fun launch(g:Entry){
        val mode=modeOf(g)
        if(mode==3){
            val target=packageManager.getLaunchIntentForPackage(g.pkg)
            if(target==null){toast("Приложение недоступно");return}
            runCatching{startActivity(target)}.onSuccess{prefs.edit().putString("lastLaunch",g.pkg).apply();refresh()}
                .onFailure{toast("Не удалось открыть приложение")}
            return
        }
        if(Build.VERSION.SDK_INT<34){toast("Live требует Android 14+. Удерживайте значок и выберите «Без Live».");return}
        if(LiveLens.running){toast("Завершите предыдущий сеанс кнопкой ×");return}
        setResult(RESULT_OK,Intent().putExtra("pkg",g.pkg).putExtra("preset",mode))
        finish()
    }
}
