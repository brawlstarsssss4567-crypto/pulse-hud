package ru.pulse

import android.app.*
import android.content.*
import android.content.pm.PackageManager
import android.graphics.*
import android.graphics.drawable.GradientDrawable
import android.hardware.*
import android.net.Uri
import android.os.*
import android.provider.Settings
import android.view.*
import android.widget.*
import org.json.JSONObject
import java.text.DateFormat
import java.util.Date

class MainActivity:Page(),SensorEventListener {
    private val sections=listOf("Обзор","Все","Студия","HUD","Система")
    private val nav=mutableListOf<TextView>()
    private var pendingGame:String?=null
    private var guide=-1
    private lateinit var navigation:LinearLayout
    private var tab=0
    private var visible=false
    private val handler=Handler(Looper.getMainLooper())
    private val sensors by lazy{getSystemService(SensorManager::class.java)!!}
    private val displays=mutableMapOf<Int,TextView>()
    private val updates=mutableListOf<(Reading?)->Unit>()
    private var expanded=false
    private var bench:Benchmark?=null
    private var offset=0
    private val anchors=listOf("Сверху слева","Сверху справа","Снизу слева","Снизу справа")
    private val clock=object:Runnable{
        override fun run(){
            val r=if(metrics() && (tab==0 || tab==4 || tab==3)) runCatching{reading()}.getOrNull() else null
            updates.forEach{it(r)}
            if(visible)handler.postDelayed(this,2500)
        }
    }
    private fun metrics()=prefs.getBoolean("metrics",false)
    override fun onCreate(state:Bundle?){
        super.onCreate(state)
        tab=state?.getInt("tab")?:0
        offset=state?.getInt("offset")?:0
        pendingGame=state?.getString("pendingGame")
        guide=state?.getInt("guide")?:if(prefs.getBoolean("introDone",false))-1 else 0
        val bar=root.row()
        navigation=bar
        if(guide<0)installShortcuts()
        bar.setBackgroundColor(panel)
        bar.pad(4,6)
        for((i,s) in sections.withIndex()){
            nav+=bar.label(s,12,muted,true,0,1f).apply{
                gravity=Gravity.CENTER;minimumHeight=dp(58)
                setCompoundDrawables(null,NavGlyph(i,dp(22)),null,null)
                compoundDrawablePadding=dp(3)
                pad(1,6)
                setOnClickListener{open(i)}
            }
        }
    }
    override fun onSaveInstanceState(out:Bundle){
        out.putString("pendingGame",pendingGame)
        out.putInt("guide",guide)
        out.putInt("tab",tab);out.putInt("offset",scroll.scrollY);super.onSaveInstanceState(out)
    }
    override fun onResume(){
        super.onResume()
        visible=true
        if(tab==1)scan()
        if(!usageGranted())prefs.edit().remove("lastPkg").apply()
        render(offset)
        val quick=intent.action
        if(guide<0 && (quick==RAYS || quick==UPSCALE)){
            intent.action=Intent.ACTION_MAIN
            if(quick==RAYS) launch(boost=true)
            else if(!liveActive())enableLive(true)
        }
    }
    override fun onNewIntent(next:Intent){
        super.onNewIntent(next)
        setIntent(next)
    }
    override fun onPause(){
        visible=false;offset=scroll.scrollY;bench?.cancel()
        sensors.unregisterListener(this);handler.removeCallbacks(clock);super.onPause()
    }
    private fun open(i:Int){tab=i;expanded=false;render(0)}
    private fun render(y:Int=scroll.scrollY){
        if(!visible)return
        handler.removeCallbacks(clock)
        sensors.unregisterListener(this);displays.clear();updates.clear()
        bench?.cancel();bench=null
        body.removeAllViews()
        navigation.visibility=if(guide>=0)View.GONE else View.VISIBLE
        if(guide>=0){
            tutorial()
            scroll.post{scroll.scrollTo(0,0)}
            return
        }
        nav.forEachIndexed{i,v->
            v.isSelected=i==tab
            (v.compoundDrawables[1] as NavGlyph).select(i==tab)
            v.setTextColor(if(i==tab)ember else muted)
            v.background=if(i==tab)round(0xff323051.toInt(),14) else null
        }
        body.label("PULSE    /    V6 HEPHAESTUS     ·     3.6",12,ember,true,0)
        body.label(when(tab){0->"Твой Pulse";1->"Приложения";else->sections[tab]},32,Color.WHITE,true,8)
        when(tab){0->overview();1->modes();2->studio();3->hud();4->system()}
        body.label("PULSE    /    KOTLIN     •     Локальные данные",12,muted,gap=24)
        scroll.post{scroll.scrollTo(0,y)}
        if(y==0){body.alpha=.6f;body.translationY=dp(7).toFloat();body.animate().alpha(1f).translationY(0f).setDuration(220).start()}
        clock.run()
    }
    private fun status()=when{
        Hud.running && Hud.manual.isNotBlank()->"HUD вручную  ·  ${Hud.active}"
        Hud.running->"HUD работает  ·  ${Hud.active}"
        prefs.contains("hud_error")->"HUD не запустился. Проверьте разрешение на показ поверх окон."
        else->"HUD выключен"
    }
    private fun launch(custom:Boolean=false,paired:Boolean=false,boost:Boolean=false){
        if(getSystemService(ActivityManager::class.java)!!.deviceConfigurationInfo.reqGlEsVersion<0x30000){
            toast("Для Студии нужен OpenGL ES 3.0");return
        }
        startActivity(Intent(this,if(boost)WideStudio::class.java else Studio::class.java).putExtra("custom",custom).putExtra("paired",paired).putExtra("boost",boost))
    }
    private companion object {
        const val RAYS="ru.pulse.STUDIO_RAYS"
        const val UPSCALE="ru.pulse.START_SR"
        const val PROJECT="https://github.com/brawlstarsssss4567-crypto/pulse-hud/tree/pulse-eclipse-android17"
    }
    private fun installShortcuts(){
        runCatching{
            val manager=getSystemService(android.content.pm.ShortcutManager::class.java)?:return
            if(manager.dynamicShortcuts.map{it.id}.toSet()==setOf("qhd34","light34"))return
            fun item(id:String,title:String,key:String)=android.content.pm.ShortcutInfo.Builder(this,id)
                .setShortLabel(title).setIcon(android.graphics.drawable.Icon.createWithResource(this,R.drawable.pulse))
                .setIntent(Intent(this,MainActivity::class.java).setAction(key)
                    .addFlags(Intent.FLAG_ACTIVITY_CLEAR_TOP or Intent.FLAG_ACTIVITY_SINGLE_TOP)).build()
            manager.setDynamicShortcuts(listOf(item("qhd34","Улучшить до 2К",UPSCALE),item("light34","Сцена с лучами",RAYS)))
        }
    }
    private fun enableLive(sr:Boolean){
        if(pendingGame==null)prefs.edit().putBoolean("fastSR",false).apply()
        if(!liveActive()){
            val edit=prefs.edit().putBoolean("liveSR",sr)
            if(!sr)edit.putBoolean("liveMotion",true)
            if(prefs.getInt("liveSharp",50)==0)edit.putInt("liveSharp",50)
            edit.apply()
        }
        lens()
    }
    private fun finishGuide(){
        prefs.edit().putBoolean("introDone",true).apply()
        guide=-1
        installShortcuts()
        open(0)
    }
    private fun tutorial(){
        val titles=listOf("Знакомьтесь, Pulse","Улучшите картинку","Включите лучи")
        val tips=listOf(
            "Начните с примера. На нём можно проверить чёткость без доступа к экрану и без регистрации.",
            "Нажмите «Улучшить до 2К» и выберите одно приложение в Android. Кнопка «Окно» свернёт изображение, «Экран» развернёт его обратно. Крестик остановит показ.",
            "«Сцена с лучами» открывается на весь экран. Коснитесь сцены, чтобы убрать или вернуть кнопки. Лучи работают в Студии Pulse. Для быстрого запуска удерживайте значок Pulse на рабочем столе."
        )
        body.row().apply{
            label("PULSE    /    ${guide+1} из 3",14,mint,true,0,1f)
            action("Пропустить"){finishGuide()}
        }
        body.row().apply{
            repeat(3){i->
                addView(View(this@MainActivity).apply{background=round(if(i<=guide)mint else panel,4)},
                    LinearLayout.LayoutParams(0,dp(4),1f).apply{marginEnd=dp(5)})
            }
        }
        body.card{
            background=GradientDrawable(GradientDrawable.Orientation.TL_BR,intArrayOf(0xff303760.toInt(),0xff11282e.toInt())).apply{cornerRadius=dp(24).toFloat()}
            if(guide==0)add(ImageView(context).apply{
                setImageResource(R.drawable.eclipse);adjustViewBounds=true
                background=round(ink,14);clipToOutline=true;contentDescription="Затмение в Студии"
            })
            label(titles[guide],24,Color.WHITE,true,12)
            label(tips[guide],16,muted, gap=10)
            when(guide){
                0->action("Попробовать без разрешений"){startActivity(Intent(this@MainActivity,LiveExample::class.java))}
                1->label("Для Live понадобится разрешение поверх окон. Подтверждайте только то окно, которое хотите показать.",14,mint,gap=12)
                2->label("Pulse использует собственные эффекты. Графика и FPS сторонней игры остаются прежними.",14,mint,gap=12)
            }
        }
        body.action(if(guide==2)"Начать" else "Далее",true){
            if(guide==2)finishGuide() else {guide++;render(0)}
        }
        if(guide>0)body.action("Назад"){guide--;render(0)}
    }
    private fun invite(){
        val send=Intent(Intent.ACTION_SEND).setType("text/plain")
            .putExtra(Intent.EXTRA_TEXT,"Как выглядит затмение с лучами на твоём телефоне? Открой Pulse Orbit, нажми «Сцена с лучами» и поделись кадром. Бесплатный тест для Android.\n$PROJECT")
        runCatching{startActivity(Intent.createChooser(send,"Поделиться Pulse"))}.onFailure{toast("Нет приложения для отправки")}
    }
    private fun overview(){
        body.action("Лаунчер",true){
            startActivityForResult(Intent(this,Launcher::class.java),93)
        }
        body.card{
            background=GradientDrawable(GradientDrawable.Orientation.TL_BR,intArrayOf(0xff303760.toInt(),0xff123436.toInt())).apply{cornerRadius=dp(24).toFloat()}
            label("ПРИЛОЖЕНИЯ   /   LIVE",12,mint,true)
            val live=action("Улучшить до 2К",true){enableLive(true)}
            val smooth=action("Сделать движение плавнее"){enableLive(false)}
            val size=toggle("На весь экран",prefs.getBoolean("liveFull",true)){
                prefs.edit().putBoolean("liveFull",it).apply()
            }
            val hint=label("",14,muted)
            updates+={
                val active=liveActive()
                live.text=if(active)"Остановить Live" else "Улучшить до 2К"
                size.visibility=if(active)View.GONE else View.VISIBLE
                smooth.visibility=if(active)View.GONE else View.VISIBLE
                hint.text=if(active)"Live работает. Изображение появится, когда выбранное окно видно." else "Выберите одно приложение. Для управления игрой полноэкранный слой частично прозрачен."
            }
        }
        body.card{
            label("СТУДИЯ   /   БЕЗ РАЗРЕШЕНИЙ",12,mint,true)
            action("Сцена с лучами",true){launch(boost=true)}
            row().apply{
                action("Пример 2К",false,1f){startActivity(Intent(this@MainActivity,LiveExample::class.java))}
                action("Свой кадр ×2",false,1f){startActivity(Intent(this@MainActivity,Photo::class.java))}
            }
        }
        body.row().apply{
            action("Обучение",false,1f){guide=0;render(0)}
            action("Поделиться",false,1f){invite()}
        }
        body.action("Приложения и настройки"){open(1)}
        body.card {
            background=GradientDrawable(GradientDrawable.Orientation.TL_BR,intArrayOf(0xff292239.toInt(),panel,0xff142332.toInt())).apply{cornerRadius=dp(22).toFloat()}
            val hero=ImageView(context).apply{
                setImageResource(R.drawable.eclipse)
                adjustViewBounds=true
                background=round(ink,14)
                clipToOutline=true
                contentDescription="Сцена «Затмение»"
            }
            add(hero)
            label("СТУДИЯ    /    "+if(studioPreset().eclipse)"ЗАТМЕНИЕ" else "СЕТКА",12,ember,true,14)
            label(mode.title,20,Color.WHITE,true,12)
            label(mode.config.size+"   ·   "+mode.config.scale.title,14,muted)
            action("Запустить сцену"){launch()}
            action("Сравнить замеры"){open(2)}
        }
        sessionHistory(prefs).optJSONObject(0)?.let{last->
            body.card{
                label("Последний тест  ·  "+last.optString("name"),13,muted)
                label(scoreText(last),19,mint,true)
                label(last.optString("desc"),14,muted)
            }
        }
        body.card{
            val line=label("",18,mint,true)
            val vitals=label("",15,muted)
            updates+={r->
                line.text=status()
                vitals.text=r?.let{"Батарея ${it.battery}   /   ${it.temp}\nЗанято RAM ${it.used}%   /   ${it.thermal}"}?:"Показания можно включить в разделе «Система»."
            }
            action("Настроить HUD"){open(3)}
        }
        body.card{
            label("V6 Hephaestus  ·  Что нового",19,Color.WHITE,true)
            label("Лаунчер запоминает режим каждой игры. Быстрый SR даёт приоритет свежему кадру. В Студии фильтр затенения обучен на 48 кадрах с эталоном в 128 лучей.",15,muted)
        }
    }
    private fun applyChanges(){
        if(Hud.running) runCatching{startService(Intent(this,Hud::class.java))}
        render()
    }
    private data class Game(val pkg:String,val title:String,val detected:Boolean)
    private var games:List<Game>?=null
    private var searching=false
    private fun scan(){
        if(searching)return
        searching=true
        Thread{
            val list=runCatching{
                packageManager.queryIntentActivities(Intent(Intent.ACTION_MAIN).addCategory(Intent.CATEGORY_LAUNCHER),0)
                    .filter{it.activityInfo.packageName!=packageName}.distinctBy{it.activityInfo.packageName}
                    .map{Game(it.activityInfo.packageName,it.loadLabel(packageManager).toString(),
                        it.activityInfo.applicationInfo.category==android.content.pm.ApplicationInfo.CATEGORY_GAME)}
                    .sortedBy{it.title.lowercase()}
            }.getOrDefault(emptyList())
            runOnUiThread{
                searching=false;games=list
                if(visible && tab==1 && !isDestroyed)render()
            }
        }.start()
    }
    private fun play(g:Game){
        val intent=packageManager.getLaunchIntentForPackage(g.pkg)
        if(intent==null){toast("Обновите список приложений");return}
        runCatching{startActivity(intent)}.onSuccess{
            prefs.edit().putString("lastLaunch",g.pkg).apply()
        }.onFailure{toast("Не удалось запустить игру")}
    }
    private fun chooseApp(){
        val all=games.orEmpty()
        if(all.isEmpty()){toast("Обновляю список");scan();return}
        pick("Выберите приложение",all.map{it.title}){rule(all[it].pkg)}
    }
    private fun gameOptions(g:Game){
        val pinned=prefs.getBoolean("star."+g.pkg,false)
        val options=listOf("Открыть","Открыть с HUD","Выбрать профиль HUD",
            if(pinned)"Убрать из избранного" else "В избранное",if(liveActive())"Остановить Live" else "Выбрать окно в Android")
        pick(g.title,options){i->
            when(i){
                0->play(g)
                1->launchPinned(g.pkg,Profile.entries.find{it.name==prefs.getString("rule."+g.pkg,"")}?:Profile.GAME)
                2->rule(g.pkg)
                3->{prefs.edit().putBoolean("star."+g.pkg,!pinned).apply();render(0)}
                4->lens()
            }
        }
    }
    private fun browseApps(all:List<Game>){
        if(all.isEmpty()){toast("Обновляю список");scan();return}
        val layout=LinearLayout(this).apply{orientation=LinearLayout.VERTICAL;pad(16,8)}
        val query=EditText(this).apply{hint="Поиск по названию";setSingleLine(true)}
        layout.add(query)
        val list=ListView(this)
        layout.addView(list,LinearLayout.LayoutParams(-1,dp(300)))
        val dialog=AlertDialog.Builder(this).setTitle("Поиск приложений").setView(layout).setNegativeButton("Закрыть",null).create()
        fun showMatches(){
            val term=query.text.toString().trim()
            val found=all.filter{it.title.contains(term,true) || it.pkg.contains(term,true)}
            list.adapter=ArrayAdapter(this,android.R.layout.simple_list_item_1,found.map{it.title})
            list.setOnItemClickListener{_,_,i,_->dialog.dismiss();gameOptions(found[i])}
        }
        query.addTextChangedListener(object:android.text.TextWatcher{
            override fun afterTextChanged(s:android.text.Editable?){showMatches()}
            override fun beforeTextChanged(s:CharSequence?,start:Int,count:Int,after:Int){}
            override fun onTextChanged(s:CharSequence?,start:Int,before:Int,count:Int){}
        })
        showMatches()
        dialog.show()
    }
    private fun hub(){
        fun starred(g:Game)=prefs.getBoolean("star."+g.pkg,false)
        val all=games.orEmpty()
        val recent=prefs.getString("lastLaunch","")
        val library=all.filter{starred(it) || prefs.contains("rule."+it.pkg) || it.pkg==recent || it.detected}
            .sortedWith(compareByDescending<Game>{starred(it)}.thenByDescending{it.pkg==recent})
        val featured=library.find{it.pkg==recent}?:library.firstOrNull()
        body.card{
            background=GradientDrawable(GradientDrawable.Orientation.TL_BR,intArrayOf(0xff303760.toInt(),0xff17203a.toInt(),0xff123436.toInt())).apply{cornerRadius=dp(28).toFloat()}
            label(if(featured==null)"БИБЛИОТЕКА" else if(featured.pkg==recent)"ПРОДОЛЖИТЬ" else "БЫСТРЫЙ СТАРТ",12,mint,true)
            label(featured?.title?:if(games==null)"Поиск приложений…" else "Игры и приложения",23,Color.WHITE,true)
            if(featured!=null)action("Открыть",true){play(featured)}
            action("Все приложения",featured==null){browseApps(all)}
            label("Нажмите на название, чтобы открыть приложение или добавить его в избранное.",14,muted)
        }
        body.card{
            val sr=prefs.getBoolean("liveSR",true)
            label("Качество изображения",20,Color.WHITE,true)
            label(if(sr)"Чёткость · нейросеть ×2 до 2560×1440. В маленьком окне коснитесь картинки для приближения. При нагреве качество снижается." else "Плавность · промежуточные кадры для небольшого окна.",14,muted)
            action(if(sr)"Перейти на плавность" else "Перейти на чёткость · 2К"){
                prefs.edit().putBoolean("liveSR",!sr).apply()
                if(liveActive())toast("Новый режим включится в следующем сеансе")
                render()
            }
            if(!sr)toggle("Промежуточные кадры",prefs.getBoolean("liveMotion",true)){
                prefs.edit().putBoolean("liveMotion",it).apply()
            }
            slider("Сила обработки",0,100,prefs.getInt("liveSharp",50)){
                prefs.edit().putInt("liveSharp",it).apply()
            }
            val control=action("Выбрать окно",true){lens()}
            updates+={control.text=if(liveActive())"Остановить обработку" else "Выбрать окно"}
            label("Обработка локальная. Разрешение и FPS исходного приложения не меняются.",13,muted)
        }
        if(games==null)scan()
        if(library.isNotEmpty()){
            body.row().apply{
                label("Быстрый доступ  ·  ${library.size}",19,Color.WHITE,true,0,1f)
                action("Обновить"){scan()}
            }
            library.take(12).forEach{g->
                val tile=body.row().apply{pad(12,9);background=round(panel,18)}
                tile.addView(ImageView(this).apply{
                    setImageDrawable(runCatching{packageManager.getApplicationIcon(g.pkg)}.getOrNull())
                },LinearLayout.LayoutParams(dp(46),dp(46)))
                val copy=LinearLayout(this).apply{orientation=LinearLayout.VERTICAL}
                tile.add(copy,1f,12)
                copy.label((if(starred(g))"★  " else "")+g.title,16,Color.WHITE,true)
                copy.label(Profile.entries.find{it.name==prefs.getString("rule."+g.pkg,"")}?.title?:
                    if(g.detected)"Игра" else "Добавлено вручную",13,muted)
                tile.label("•••",18,mint,true,10)
                tile.setOnClickListener{gameOptions(g)}
                tile.contentDescription="Управление · "+g.title
            }
        }
    }
    private fun liveActive()=Build.VERSION.SDK_INT>=34 && LiveLens.running
    private fun lens(){
        if(Build.VERSION.SDK_INT<34){toast("Для выбора одного окна нужен Android 14 или новее");return}
        if(liveActive()){
            stopService(Intent(this,LiveLens::class.java))
            handler.postDelayed({if(visible)render()},250)
            return
        }
        if(!Settings.canDrawOverlays(this)){
            toast("Разрешите показ поверх окон для Pulse и вернитесь")
            runCatching{startActivityForResult(Intent(Settings.ACTION_MANAGE_OVERLAY_PERMISSION,
                Uri.parse("package:$packageName")),91)}.onFailure{pendingGame=null;settings(Settings.ACTION_MANAGE_OVERLAY_PERMISSION)}
            return
        }
        fun choose(){
            runCatching{
                val m=getSystemService(android.media.projection.MediaProjectionManager::class.java)!!
                startActivityForResult(m.createScreenCaptureIntent(),92)
            }.onFailure{pendingGame=null;toast("Выбор окна недоступен")}
        }
        val selected=pendingGame
        toast(if(selected==null)"Выберите одно приложение. Захват всего экрана может дать чёрную картинку." else "Подтвердите окно · "+labelFor(selected))
        choose()
    }
    @Deprecated("Platform permission result")
    override fun onActivityResult(requestCode:Int,resultCode:Int,data:Intent?){
        super.onActivityResult(requestCode,resultCode,data)
        if(requestCode==93 && resultCode==RESULT_OK && data!=null && !liveActive()){
            val pkg=data.getStringExtra("pkg")?:return
            val preset=data.getIntExtra("preset",0)
            if(packageManager.getLaunchIntentForPackage(pkg)==null){toast("Приложение недоступно");return}
            pendingGame=pkg
            prefs.edit().putBoolean("fastSR",preset==0).putBoolean("liveFull",true).apply()
            enableLive(preset!=2)
            return
        }
        if(requestCode==91){
            if(Settings.canDrawOverlays(this) && !liveActive())lens() else pendingGame=null
            return
        }
        if(requestCode!=92)return
        val launch=pendingGame
        pendingGame=null
        if(requestCode==92 && resultCode==RESULT_OK && data!=null && Build.VERSION.SDK_INT>=34){
            runCatching{startForegroundService(Intent(this,LiveLens::class.java).putExtra("grant",data))}
                .onSuccess{
                    if(launch!=null){
                        val target=packageManager.getLaunchIntentForPackage(launch)
                        if(target!=null)runCatching{startActivity(target)}
                            .onSuccess{prefs.edit().putString("lastLaunch",launch).apply()}
                            .onFailure{stopService(Intent(this,LiveLens::class.java));toast("Не удалось открыть приложение")}
                    }
                }.onFailure{toast("Не удалось запустить Pulse Live")}
        }
    }
    private fun modes(){
        hub()
        if(prefs.all.keys.any{it.startsWith("rule.")})body.card{
            label("Правила HUD",18,bold=true)
            for(key in prefs.all.keys.filter{it.startsWith("rule.")}){
                action("Удалить · "+labelFor(key.removePrefix("rule."))){
                    prefs.edit().remove(key).apply()
                    if(Hud.manual==key.removePrefix("rule."))normalHud()
                    applyChanges()
                }
            }
        }
        body.card {
            label("Профили Astra",21,Color.WHITE,true)
            label("Профиль по умолчанию задаёт интервал обновления HUD.",14,muted)
            action(profile.title+"  ·  ${mode.interval(profile)/1000f} с"){
                select{p->prefs.edit().putString("profile",p.name).apply();applyChanges()}
            }
            val auto=prefs.getBoolean("auto",false)
            label("С вашего разрешения HUD читает события использования и запоминает последнее приложение на телефоне. Отключение стирает эту запись.",14,muted)
            toggle("Распознавать приложения",auto){b->
                val edit=prefs.edit().putBoolean("auto",b)
                if(!b)edit.remove("lastPkg")
                edit.apply()
                applyChanges()
            }
            if(auto){
                when{
                    !usageGranted()->action("Разрешить доступ к статистике"){settings(Settings.ACTION_USAGE_ACCESS_SETTINGS)}
                    !Settings.canDrawOverlays(this@MainActivity)->action("Разрешить поверх окон"){settings(Settings.ACTION_MANAGE_OVERLAY_PERMISSION)}
                    !Hud.running || Hud.manual.isNotBlank()->action("Запустить авто-HUD"){normalHud()}
                    else->{
                        val last=action("Откройте игру или выберите вручную"){
                            val pkg=prefs.getString("lastPkg","").orEmpty()
                            if(pkg.isBlank())chooseApp() else rule(pkg)
                        }
                        updates+={
                            val pkg=prefs.getString("lastPkg","").orEmpty()
                            if(pkg.isNotBlank())last.text="Последнее  ·  "+labelFor(pkg)
                        }
                    }
                }
            }
        }
        body.card {
            label("Графика Студии",21,Color.WHITE,true)
            label(mode.description,15,muted)
            label(mode.config.size+"  ·  "+mode.config.scale.title,14,mint)
            action("Режим  ·  "+mode.title){
                pick("Графический режим",Mode.entries.map{it.title+"\n"+it.description}){i->
                    prefs.edit().putString("mode",Mode.entries[i].name).apply();applyChanges()
                }
            }
            action("Испытать режим",true){launch()}
        }
        body.card{
            label("Игры на Samsung",18,Color.WHITE,true)
            label("Для настройки самой игры откройте Game Booster. Pulse управляет только собственным рендерером и оверлеем.",14,muted)
            packageManager.getLaunchIntentForPackage("com.samsung.android.game.gamehome")?.let{intent->
                action("Открыть Gaming Hub"){runCatching{startActivity(intent)}.onFailure{toast("Gaming Hub недоступен")}}
            }
        }
    }
    private fun select(block:(Profile)->Unit)=pick("Профиль HUD",Profile.entries.map{it.title+"  ·  ${mode.interval(it)/1000f} с"}){block(Profile.entries[it])}
    private fun rule(pkg:String)=select{p->
        prefs.edit().putString("rule.$pkg",p.name).apply()
        if(Hud.manual==pkg)startPinned(pkg,p)
        applyChanges()
    }
    private fun startPinned(pkg:String,p:Profile)=runCatching{
        startForegroundService(Intent(this,Hud::class.java).setAction("manual")
            .putExtra("app",pkg).putExtra("profile",p.name))!=null
    }.getOrDefault(false)
    private fun launchPinned(pkg:String,p:Profile){
        val launch=packageManager.getLaunchIntentForPackage(pkg)
        if(launch==null){toast("Приложение недоступно");return}
        if(!Settings.canDrawOverlays(this)){settings(Settings.ACTION_MANAGE_OVERLAY_PERMISSION);return}
        if(!startPinned(pkg,p)){toast("Сервис HUD не запустился");return}
        handler.postDelayed({
            if(visible && !isFinishing && Hud.running && Hud.manual==pkg){
                runCatching{startActivity(launch)}.onSuccess{prefs.edit().putString("lastLaunch",pkg).apply()}.onFailure{normalHud();toast("Не удалось открыть приложение")}
            }else if(visible)toast("Дождитесь появления HUD и повторите запуск")
        },600)
    }
    private fun normalHud(){
        runCatching{startForegroundService(Intent(this,Hud::class.java).setAction("normal"))}
            .onFailure{toast("Запуск недоступен")}
        handler.postDelayed({if(visible)render()},550)
    }
    private fun scoreText(j:JSONObject)="${j.optDouble("fps").fmt()} FPS   ·   p95 ${j.optDouble("p95").fmt()} мс"
    private fun studio(){
        body.card {
            label("Серия A / B",21,Color.WHITE,true)
            label("Линейное ×2 и Mobile SR ×2 на одной траектории. Два прогона каждого варианта с обратным порядком.",14,muted)
            prefs.getString("pairedResult",null)?.let{label(it,15,mint,true)}
            action("Начать серию",true){launch(paired=true)}
            action("Увеличить свой кадр"){startActivity(Intent(this@MainActivity,Photo::class.java))}
            action("Сцена  ·  "+if(studioPreset().eclipse)"Затмение" else "Сетка"){
                pick("Сцена",listOf("Затмение","Сетка")){i->prefs.edit().putBoolean("eclipse",i==0).apply();render()}
            }
        }
        body.card {
            label("Сравнение замеров",20,Color.WHITE,true)
            val last=sessionHistory(prefs)
            if(last.length()==0)label("Запустите сцену для первого замера",14,muted)
            else label(scoreText(last.getJSONObject(0)),17,mint,true)
            action("Журнал  ·  ${last.length()} из 20"){scroll.smoothScrollTo(0,body.findViewWithTag<View>("journal").top)}
        }
        body.card {
            label("Графика и ИИ",21,Color.WHITE,true)
            label("Три сети встроены в шейдеры. Mobile SR восстанавливает детали, вторая сеть рассчитывает полутень, третья очищает шум затенения от лучей. Всё работает локально в сценах Pulse.",14,muted)
            label(studioPreset().summary,14,mint)
            action("Запуск  ·  "+mode.title,true){launch()}
            action(if(expanded)"Свернуть настройки" else "Настроить вручную"){expanded=!expanded;render()}
            if(expanded){
                val c=customConfig()
                action(c.scale.title){pick("Масштабирование",Scale.entries.map{it.title}){prefs.edit().putString("scale",Scale.entries[it].name).apply();render()}}
                val heights=listOf(360,540,720,1080,1440)
                action(c.size){pick("Высота кадра",heights.map{"$it p"}){prefs.edit().putInt("height",heights[it]).apply();render()}}
                if(c.scale==Scale.SR){
                    toggle("История кадров",c.history){prefs.edit().putBoolean("history",it).apply()}
                    toggle("Промежуточные кадры",c.interpolate){prefs.edit().putBoolean("mid",it).apply()}
                    label("При интерполяции между двумя кадрами добавляется один расчётный. Возрастает задержка, сравнение разделителем отключается.",13,muted)
                }
                toggle("Тени и отражения",c.rays){prefs.edit().putBoolean("rays",it).apply();render()}
                if(c.rays){
                    toggle("Мягкие тени",c.soft){prefs.edit().putBoolean("soft",it).apply()}
                    toggle("Затенение лучами · AO",c.ao){prefs.edit().putBoolean("ao",it).apply();render()}
                    if(c.ao)toggle("Очистка шума · ИИ",c.clean){prefs.edit().putBoolean("clean",it).apply()}
                }
                action("Запуск вручную",true){launch(true)}
            }
        }
        body.card{
            label("Тест Canvas  ·  20 секунд",18,Color.WHITE,true)
            label("1 800 частиц. Замер частоты отрисовки Android View, отдельно от 3D-сцены.",14,muted)
            val result=label(prefs.getString("canvas","Нет замера").orEmpty(),15,mint)
            lateinit var button:Button
            val view=Benchmark(this@MainActivity){value->
                prefs.edit().putString("canvas",value).apply()
                result.text=value
                button.text="Повторить"
            }
            bench=view
            view.minimumHeight=dp(126)
            addView(view,LinearLayout.LayoutParams(-1,dp(126)))
            button=action("Начать тест"){
                if(view.running){
                    view.cancel();button.text="Начать тест";result.text="Остановлено"
                }else{
                    view.start();button.text="Остановить";result.text="Идёт замер…"
                    scroll.smoothScrollTo(0,(view.parent as View).top)
                }
            }
        }
        val list=sessionHistory(prefs)
        body.card{
            tag="journal"
            label("Журнал Студии",20,Color.WHITE,true)
            label("В каждом запуске сохраняется одно окно из 60 интервалов. Чем ниже p95, тем быстрее проходят 95% интервалов.",14,muted)
            if(list.length()<2)label("Запустите два теста и дождитесь появления FPS в каждом.",15,mint)
            else {
                val a=list.getJSONObject(0);val b=list.getJSONObject(1)
                fun delta(k:String)=String.format(java.util.Locale.US,"%+.1f",a.getDouble(k)-b.getDouble(k))
                label("Последний к предыдущему",14,muted,gap=14)
                if(a.optString("desc")!=b.optString("desc"))label("Настройки сцены различаются.",14,ember)
                label("${delta("fps")} FPS  /  ${delta("p95")} мс p95",18,mint,true)
                if(a.optString("display")!=b.optString("display"))label("Размер области вывода различается.",14,ember)
            }
            if(list.length()>0){
                action("Поделиться JSON"){
                    startActivity(Intent.createChooser(Intent(Intent.ACTION_SEND).setType("text/plain").putExtra(Intent.EXTRA_TEXT,list.toString(2)),"Результаты Pulse"))
                }
                action("Очистить историю"){
                    AlertDialog.Builder(this@MainActivity).setMessage("Удалить все замеры?").setPositiveButton("Удалить"){_,_->prefs.edit().remove("scores").remove("pairedResult").apply();render()}.setNegativeButton("Отмена",null).show()
                }
            }
        }
        for(i in 0 until list.length()){
            val j=list.getJSONObject(i)
            body.card{
                label(DateFormat.getDateTimeInstance(DateFormat.SHORT,DateFormat.SHORT).format(Date(j.getLong("at"))),13,muted)
                label(j.getString("name"),18,Color.WHITE,true)
                label(scoreText(j),17,mint,true)
                label(j.getString("desc"),14,muted)
            }
        }
    }
    private fun settings(key:String){
        val direct=Intent(key,Uri.parse("package:$packageName"))
        runCatching{startActivity(direct)}.onFailure{
            runCatching{startActivity(Intent(key))}.onFailure{toast("Раздел настроек недоступен")}
        }
    }
    private fun LinearLayout.consent(){
        toggle("Батарея, нагрев и память",metrics()){
            prefs.edit().putBoolean("metrics",it).apply();applyChanges()
        }
    }
    private fun hud(){
        body.card{
            val line=label(status(),20,mint,true)
            updates+={line.text=status()}
            val granted=Settings.canDrawOverlays(this@MainActivity)
            if(!granted)action("Разрешить поверх окон",true){settings(Settings.ACTION_MANAGE_OVERLAY_PERMISSION)}
            if(Build.VERSION.SDK_INT>=33 && checkSelfPermission(android.Manifest.permission.POST_NOTIFICATIONS)!=PackageManager.PERMISSION_GRANTED)
                action("Разрешить уведомления"){requestPermissions(arrayOf(android.Manifest.permission.POST_NOTIFICATIONS),10)}
            consent()
            if(granted)action(if(Hud.manual.isEmpty())"Запустить HUD" else "Вернуть обычный режим",true){normalHud()}
            action("Остановить HUD"){stopService(Intent(this@MainActivity,Hud::class.java));handler.postDelayed({line.text=status()},250)}
            label("Перетащите окно за заголовок. Нажмите «−», чтобы свернуть его.",14,muted)
            label("HUD остаётся в фоне. Если Samsung его выгружает, проверьте настройки батареи приложения. После завершения захвата Live нужно снова выбрать окно.",14,muted)
            action("Настройки Pulse в Android"){settings(Settings.ACTION_APPLICATION_DETAILS_SETTINGS)}
        }
        body.card{
            label("Предпросмотр",19,Color.WHITE,true)
            val preview=label("",15,mint,true,12).apply{background=round(ink,15,ember);pad(14)}
            updates+={r->preview.text="⠿  ${profile.title}\n"+(r?.let{"RAM ${it.used}%   ·   ${it.battery}   ·   ${it.temp}"}?:"Метрики отключены")}
            val alpha=prefs.getInt("opacity",92)
            val zoom=prefs.getInt("zoom",100)
            preview.alpha=alpha/100f;preview.textSize=15*zoom/100f
            slider("Непрозрачность",40,100,alpha){prefs.edit().putInt("opacity",it).apply();preview.alpha=it/100f}
            slider("Размер текста",80,130,zoom){prefs.edit().putInt("zoom",it).apply();preview.textSize=15*it/100f}
            action("Положение  ·  "+anchors[prefs.getInt("anchor",1)]){
                pick("Начальное положение",anchors){
                    prefs.edit().putInt("anchor",it).remove("x").remove("y").apply()
                    if(Hud.running)startService(Intent(this@MainActivity,Hud::class.java).setAction("position"))
                    render()
                }
            }
            action("Применить к HUD"){applyChanges();toast("Настройки сохранены")}
        }
    }
    private fun system(){
        body.card{
            label("${Build.MANUFACTURER}  ·  ${Build.MODEL}",20,Color.WHITE,true)
            val soc=if(Build.VERSION.SDK_INT>=31)Build.SOC_MODEL else Build.HARDWARE
            val d=resources.displayMetrics
            val hz=root.display?.refreshRate?:0f
            val gl=getSystemService(ActivityManager::class.java)?.deviceConfigurationInfo?.glEsVersion
            label("Android ${Build.VERSION.RELEASE}   ·   API ${Build.VERSION.SDK_INT}\n$soc   ·   ${Runtime.getRuntime().availableProcessors()} ядер\n${Build.SUPPORTED_ABIS.joinToString()}\nОбласть окна ${d.widthPixels}×${d.heightPixels}   ·   ${hz.toInt()} Гц\nOpenGL ES $gl",15,muted)
            label("Доступ к статистике  ·  "+if(usageGranted())"есть" else "нет",14,mint)
            label("Оверлей  ·  "+if(Settings.canDrawOverlays(this@MainActivity))"разрешён" else "выключен",14,mint)
        }
        body.card{
            consent()
            val live=label("",16,mint)
            updates+={r->live.text=r?.let{"Заряд ${it.battery}   /   Батарея ${it.temp}\nНагрев системы · ${it.thermal}\nRAM свободно ${it.free} из ${it.total} ГБ\nПамять процесса · ${Debug.getPss()/1024} МБ"}?:"Опрос отключён"}
        }
        body.card{
            val enabled=prefs.getBoolean("sensors",false)
            toggle("Показания датчиков",enabled){prefs.edit().putBoolean("sensors",it).apply();render()}
            label("Опрос только на этом экране. Показания не сохраняются.",14,muted)
            if(enabled){
                for((id,title) in mapOf(Sensor.TYPE_ACCELEROMETER to "Ускорение, м/с²",Sensor.TYPE_GYROSCOPE to "Гироскоп, рад/с",Sensor.TYPE_LIGHT to "Освещение, лк",Sensor.TYPE_PRESSURE to "Давление, гПа",Sensor.TYPE_MAGNETIC_FIELD to "Магнитное поле, мкТл",Sensor.TYPE_PROXIMITY to "Приближение, см")){
                    val sensor=sensors.getDefaultSensor(id)?:continue
                    label(title,14,muted,gap=12)
                    val value=label("Нет показаний",16,mint)
                    if(runCatching{sensors.registerListener(this@MainActivity,sensor,350000)}.getOrDefault(false))displays[id]=value
                }
                if(displays.isEmpty())label("Доступных датчиков нет",15,muted)
            }
            action("Все датчики устройства"){
                val items=sensors.getSensorList(Sensor.TYPE_ALL).map{it.name}.distinct()
                AlertDialog.Builder(this@MainActivity).setTitle("Оборудование · ${items.size}").setMessage(items.joinToString("\n\n")).setPositiveButton("Закрыть",null).show()
            }
        }
    }
    override fun onSensorChanged(e:SensorEvent){
        displays[e.sensor.type]?.text=e.values.take(3).joinToString("   /   "){it.toDouble().fmt()}
    }
    override fun onAccuracyChanged(s:Sensor?,accuracy:Int){}
}
