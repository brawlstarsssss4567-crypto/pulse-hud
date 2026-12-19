(() => {
  const KEY = "pulse.whatsNew.seen.2026-12";
  const slides = [
    ["PULSE / BLACK HOLE","Большое обновление уже здесь","PULSE становится мощнее: системный HUD, игровые сценарии, Graphics Lab и отдельная AI Lab.",["Device Profile с прозрачными источниками данных","Black Hole Overlay с управлением разрешениями","Gaming Engine с шестью профилями","Graphics Lab для DLSS-style и RTX-style; AI Lab для диагностики и подготовки обучения"],"Знакомство с обновлением","Листай в своём темпе. Презентацию можно пропустить и открыть снова кнопкой «Что нового».","intro"],
    ["НОВОЕ · DEVICE PROFILE","Устройство — больше не загадка","Понятный профиль устройства на основе доступных Android API.",["Модель устройства, версия Android и API","CPU, память, экран и частота обновления","Доступные графические API и ABI","Метки REAL / ESTIMATED / UNAVAILABLE"],"Внутренняя проверка пройдена","Недоступные показатели не подменяются выдуманными значениями. Уникальные идентификаторы не собираются.","device"],
    ["НОВОЕ · BLACK HOLE OVERLAY","Оверлей под твоим контролем","HUD поверх приложений — только после явного согласия и системного разрешения Android.",["Быстрый запуск и остановка","Настройка положения, размера и прозрачности","Контроль фактического состояния окна","Реакция на отзыв разрешений и остановку сервиса"],"Реализовано · нужна проверка на разных телефонах","Оверлей не должен показывать фиктивный статус, если Android не подтвердил его запуск.","overlay"],
    ["НОВОЕ · GAMING ENGINE","Шесть режимов. Разные сценарии.","Игровые профили меняют поведение самого PULSE HUD и его нагрузку.",["BLACK HOLE MAX · COMPETITIVE · BALANCED","BATTERY SAVER · THERMAL SHIELD · AI ADAPTIVE","Учет длительных игровых сеансов","Thermal Guard помогает снизить нагрузку PULSE"],"Внутренние тесты пройдены","Режимы не разгоняют CPU/GPU и не гарантируют прирост FPS в сторонних играх.","modes"],
    ["PULSE DLSS · 01 / 03","Умнее восстанавливать изображение","Исследовательское направление PULSE по spatial и temporal reconstruction для совместимого рендерера.",["Пространственное увеличение разрешения","Temporal reconstruction и reprojection","Depth-aware denoising","Общий контракт кадров для будущей интеграции"],"Экспериментальная разработка","Это собственное направление в стиле DLSS, а не технология NVIDIA DLSS и не универсальная функция для любой игры.","dlss"],
    ["PULSE DLSS · 02 / 03","AI-модель: фундамент готовится","Архитектура PULSE x2 и безопасный контур загрузки модели подготовлены, но обученные веса пока не включены.",["Проверка формата, версии, размера и подписи","Android-провайдеры NNAPI / XNNPACK / CPU по доступности","Thermal Guard и RAM Guard","Обучение и независимая оценка качества впереди"],"AI-модель не активна · весов нет","Не заявляем улучшение качества или ускорение FPS до обучения и измерений на реальном устройстве.","model"],
    ["PULSE DLSS · 03 / 03","Frame Generation — больше, чем интерполяция","Для корректной генерации промежуточных кадров нужны данные от самого графического движка.",["Соседние кадры и motion vectors","Depth и корректная reprojection","Точный frame pacing","Измерения задержки, артефактов и энергопотребления"],"Прототип · нужна интеграция с рендерером","Сгенерированные кадры не ускоряют игровую симуляцию и могут добавить задержку.","frames"],
    ["PULSE RTX · 01 / 02","Свет, тени и отражения","Graphics Lab исследует экранные эффекты, которые можно подключить к совместимому графическому конвейеру.",["Screen-space ambient occlusion","Screen-space reflections","Depth-aware denoising и контактные тени","Композиция отдельных графических проходов"],"Shader-прототипы · не применяются ко всем играм","Для этих эффектов нужны цвет, глубина, нормали и точка подключения к рендереру.","light"],
    ["PULSE RTX · 02 / 02","Vulkan Ray Query","Экспериментальная основа для проверки видимости и контактных теней по геометрии, предоставленной рендерером.",["Проверка поддержки ray query GPU и драйвером","Acceleration Structures и TLAS от рендерера","Синхронизация ресурсов и render graph","Интеграция с совместимым Unity / Unreal или своим движком"],"Исследовательский прототип · live backend не подключён","Это не полноценный path tracing и не универсальный RTX для чужих игр. Без геометрии и интеграции трассировка не запускается.","ray"],
    ["ЧЕСТНЫЙ СТАТУС","Что уже работает, а что впереди","Разделяем готовые компоненты и графические исследования — чтобы статус каждой функции был понятен.",["Core, Device Profile, Overlay и Gaming Engine прошли внутренние проверки","Graphics Lab и shader-прототипы прошли CI-проверки","Нужны дополнительные тесты на физических устройствах","AI-веса и интеграция RTX с рендерером ещё впереди"],"Спасибо, что ты с PULSE","Никаких обещаний прироста FPS без измерений. Открой Graphics Lab, чтобы изучить доступные функции и их статус.","end"]
  ];
  function init() {
    if (!document.body || document.getElementById("pulseWhatsNewRoot")) return;
    const root = document.createElement("div");
    root.id = "pulseWhatsNewRoot";
    root.innerHTML = '<button class="pwn-trigger" type="button"><i></i>Что нового</button><div class="pwn" hidden><div class="pwn-backdrop" data-close></div><section class="pwn-dialog" role="dialog" aria-modal="true" aria-labelledby="pwn-title" tabindex="-1"><header class="pwn-head"><div class="pwn-brand"><b>P</b><span>PULSE <small>BLACK HOLE</small></span></div><button class="pwn-close" data-close aria-label="Закрыть">×</button></header><div class="pwn-progress"><span></span></div><div class="pwn-stage"><div class="pwn-art"><div class="pwn-nebula"></div><div class="pwn-ring pwn-ring-a"></div><div class="pwn-ring pwn-ring-b"></div><div class="pwn-hole"></div><div class="pwn-art-label">PULSE GRAPHICS LAB <em>·</em> EVENT HORIZON</div></div><article class="pwn-copy"><p class="pwn-kicker"></p><h1 id="pwn-title"></h1><p class="pwn-body"></p><ul class="pwn-list"></ul><div class="pwn-status"></div><p class="pwn-note"></p></article></div><footer class="pwn-foot"><span class="pwn-count" aria-live="polite"></span><nav><button class="pwn-skip">Пропустить</button><button class="pwn-prev">Назад</button><button class="pwn-next">Далее <b>→</b></button></nav></footer></section></div>';
    document.body.appendChild(root);
    const overlay=root.querySelector(".pwn"), dialog=root.querySelector(".pwn-dialog"), trigger=root.querySelector(".pwn-trigger");
    const q=s=>root.querySelector(s), title=q("#pwn-title"), kicker=q(".pwn-kicker"), body=q(".pwn-body"), list=q(".pwn-list"), status=q(".pwn-status"), note=q(".pwn-note"), count=q(".pwn-count"), bar=q(".pwn-progress span"), prev=q(".pwn-prev"), next=q(".pwn-next");
    let at=0, focusBack=null;
    function draw(){
      const s=slides[at]; overlay.classList.remove("is-entering"); void dialog.offsetWidth; overlay.classList.add("is-entering");
      kicker.textContent=s[0]; title.textContent=s[1]; body.textContent=s[2]; list.replaceChildren();
      s[3].forEach(t=>{const li=document.createElement("li");li.textContent=t;list.appendChild(li);});
      status.textContent=s[4]; note.textContent=s[5]; count.textContent=String(at+1).padStart(2,"0")+" / "+String(slides.length).padStart(2,"0");
      bar.style.width=((at+1)/slides.length*100)+"%"; prev.disabled=at===0;
      next.innerHTML=at===slides.length-1?"Завершить <b>✓</b>":'Далее <b>→</b>';
      dialog.dataset.theme=s[6]; dialog.setAttribute("aria-label","PULSE — слайд "+(at+1)+" из "+slides.length);
    }
    function finish(){overlay.hidden=true;document.body.classList.remove("pwn-open");try{localStorage.setItem(KEY,"1");}catch(e){}if(focusBack&&focusBack.focus)focusBack.focus();else trigger.focus();}
    function open(){focusBack=document.activeElement;at=0;draw();overlay.hidden=false;document.body.classList.add("pwn-open");dialog.focus();}
    trigger.addEventListener("click",open);
    root.querySelectorAll("[data-close]").forEach(b=>b.addEventListener("click",finish));
    q(".pwn-skip").addEventListener("click",finish);
    prev.addEventListener("click",()=>{if(at>0){at--;draw();}});
    next.addEventListener("click",()=>{if(at<slides.length-1){at++;draw();}else finish();});
    document.addEventListener("keydown",e=>{if(overlay.hidden)return;if(e.key==="Escape")finish();if(e.key==="ArrowRight"&&at<slides.length-1){at++;draw();}if(e.key==="ArrowLeft"&&at>0){at--;draw();}});
    let seen=false;try{seen=localStorage.getItem(KEY)==="1";}catch(e){}
    if(!seen)window.setTimeout(open,650);
  }
  if(document.readyState==="loading")document.addEventListener("DOMContentLoaded",init,{once:true});else init();
})();