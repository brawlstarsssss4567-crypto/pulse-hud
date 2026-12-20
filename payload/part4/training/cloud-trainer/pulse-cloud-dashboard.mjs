const REPOSITORY = "brawlstarsssss4567-crypto/pulse-hud";
const BRANCH = "pulse-black-hole-foundation";
const STATS_KEY = "pulse-cloud-trainer.dashboard.v2";
const $ = id => document.getElementById(id);
const lastMessages = new Map();
const logItems = [];
const MAX_LOG_ITEMS = 30;

function readStats() {
  const empty = { images:0,batches:0,bytes:0,lastCommit:"",lastUrl:"",lastAt:0 };
  try {
    const value = JSON.parse(localStorage.getItem(STATS_KEY) || "null");
    if (!value || typeof value !== "object") return empty;
    return {
      images:Number.isSafeInteger(value.images)&&value.images>=0?value.images:0,
      batches:Number.isSafeInteger(value.batches)&&value.batches>=0?value.batches:0,
      bytes:Number.isSafeInteger(value.bytes)&&value.bytes>=0?value.bytes:0,
      lastCommit:typeof value.lastCommit==="string"&&/^[a-f0-9]{7,40}$/i.test(value.lastCommit)?value.lastCommit:"",
      lastUrl:typeof value.lastUrl==="string"&&/^https:\/\/github\.com\/[A-Za-z0-9_.-]+\/[A-Za-z0-9_.-]+\/tree\/[A-Za-z0-9._/-]+$/.test(value.lastUrl)?value.lastUrl:"",
      lastAt:Number.isSafeInteger(value.lastAt)&&value.lastAt>0?value.lastAt:0
    };
  } catch (_) { return empty; }
}
let stats=readStats();
function formatBytes(bytes){const n=Math.max(0,Number(bytes)||0);if(n<1024)return n+" B";if(n<1048576)return(n/1024).toFixed(1)+" KB";if(n<1073741824)return(n/1048576).toFixed(2)+" MB";return(n/1073741824).toFixed(2)+" GB";}
function formatAge(time){if(!time)return"—";const d=Math.max(0,Date.now()-time);if(d<60000)return"сейчас";if(d<3600000)return Math.floor(d/60000)+" мин. назад";if(d<86400000)return Math.floor(d/3600000)+" ч. назад";return new Date(time).toLocaleDateString("ru-RU");}
function saveStats(){try{localStorage.setItem(STATS_KEY,JSON.stringify(stats));}catch(_){}}
function renderStats(){
  $("sessionImages").textContent=stats.images.toLocaleString("ru-RU");
  $("sessionBatches").textContent=stats.batches.toLocaleString("ru-RU");
  $("sessionVolume").textContent=formatBytes(stats.bytes);
  $("sessionLast").textContent=formatAge(stats.lastAt);
  const a=$("lastCommitLink");
  if(stats.lastUrl){a.href=stats.lastUrl;a.classList.remove("hidden");}else{a.removeAttribute("href");a.classList.add("hidden");}
}
function addLog(message,kind){
  const entry={time:new Date(),message:String(message||"").slice(0,360),kind:kind||"info"};
  if(!entry.message)return;
  logItems.unshift(entry);if(logItems.length>MAX_LOG_ITEMS)logItems.length=MAX_LOG_ITEMS;
  const feed=$("activityFeed");feed.replaceChildren();
  for(const item of logItems){
    const row=document.createElement("div");row.className="activity-item "+item.kind;
    const time=document.createElement("time");time.className="activity-time";time.dateTime=item.time.toISOString();
    time.textContent=item.time.toLocaleTimeString("ru-RU",{hour:"2-digit",minute:"2-digit",second:"2-digit"});
    const marker=document.createElement("span");marker.className="activity-marker";
    const text=document.createElement("div");text.className="activity-message";text.textContent=item.message;
    row.append(time,marker,text);feed.appendChild(row);
  }
  $("activitySummary").textContent=logItems.length+" событий · до "+MAX_LOG_ITEMS+" последних";
}
function classify(text){
  if(/ошиб|не удалось|отклон|недоступ|превышен лимит/i.test(text))return"error";
  if(/останов|предупреж|пропущен|повтор через|ожидает/i.test(text))return"warn";
  if(/готово|успеш|отправлен|проверены|подключён|добавлено/i.test(text))return"good";
  return"info";
}
function observeStatus(id,title){
  const node=$(id);if(!node)return;
  let scheduled=false;
  const read=()=>{
    if(scheduled)return;
    scheduled=true;
    setTimeout(()=>{
      scheduled=false;
      const value=(node.textContent||"").trim();
      if(!value||lastMessages.get(id)===value)return;
      lastMessages.set(id,value);addLog(title+": "+value,classify(value));
    },140);
  };
  read();new MutationObserver(read).observe(node,{childList:true,characterData:true,subtree:true});
}
function setHealth(prefix,value,detail,state){
  $(prefix+"Health").textContent=value;$(prefix+"HealthDetail").textContent=detail;
  const badge=$(prefix+"HealthState");
  badge.textContent=state==="good"?"ДОСТУПНО":state==="bad"?"ОШИБКА":state==="warn"?"ВНИМАНИЕ":"ОЖИДАНИЕ";
  badge.className="health-state"+(state?" "+state:"");
}
async function fetchJson(url,token){
  const ctl=new AbortController();const timer=setTimeout(()=>ctl.abort(),9000);
  const headers={Accept:"application/json"};if(token)headers.Authorization="Bearer "+token;
  try{
    const response=await fetch(url,{method:"GET",headers,cache:"no-store",signal:ctl.signal});
    let body=null;try{body=await response.json();}catch(_){}
    if(!response.ok){const error=new Error("HTTP "+response.status);error.status=response.status;throw error;}
    return body;
  }finally{clearTimeout(timer);}
}
function explain(error,service){
  if(error&&error.name==="AbortError")return service+": превышено время ожидания.";
  if(error&&error.status===401)return service+": токен не принят (401).";
  if(error&&error.status===403)return service+": доступ ограничен (403); проверь права токена или лимит API.";
  if(error&&error.status===404)return service+": объект не найден или недоступен этому токену.";
  return service+": "+(error&&error.message?error.message:"ошибка сети или CORS.");
}
async function checkServices(){
  const button=$("healthCheckBtn");const ghToken=($("githubToken").value||"").trim();
  const hfToken=($("hfToken").value||"").trim();const dataset=($("hfDatasetId").value||"").trim();
  const valid=/^[A-Za-z0-9._-]+\/[A-Za-z0-9._-]+$/.test(dataset);
  button.disabled=true;button.textContent="Проверяю…";$("healthTimestamp").textContent="Проверка выполняется";
  setHealth("github","Проверяю GitHub API…","Читаю актуальную ветку","");
  if(valid)setHealth("hf","Проверяю датасет…",dataset,"");else setHealth("hf","Укажи датасет","Формат owner/dataset-name нужен для проверки","");
  const github=fetchJson("https://api.github.com/repos/"+REPOSITORY+"/branches/"+encodeURIComponent(BRANCH),ghToken).then(data=>{
    const sha=data&&data.commit&&data.commit.sha?String(data.commit.sha).slice(0,8):"доступно";
    setHealth("github","API доступен",ghToken?"Ветка доступна по токену · SHA "+sha+" · запись проверится при публикации":"Публичная ветка доступна · SHA "+sha+" · token нужен для записи","good");
    return{ok:true};
  }).catch(error=>{setHealth("github","Нет доступа",explain(error,"GitHub"),"bad");return{ok:false};});
  let hf=Promise.resolve({skipped:true});
  if(valid){
    const parts=dataset.split("/");
    hf=fetchJson("https://huggingface.co/api/datasets/"+parts[0]+"/"+parts[1],hfToken).then(data=>{
      const license=String(data&&data.cardData&&data.cardData.license||data&&data.license||"не указана").toLowerCase();
      const count=Array.isArray(data&&data.siblings)?" · файлов: "+data.siblings.length:"";
      const cc0=license==="cc0-1.0";
      setHealth("hf","Датасет найден","Лицензия: "+license+count+(cc0?"":" · авто-публикация требует CC0-1.0"),cc0?"good":"warn");
      return{ok:true,license};
    }).catch(error=>{setHealth("hf","Нет доступа",explain(error,"Hugging Face"),"bad");return{ok:false};});
  }
  const results=await Promise.all([github,hf]);
  const allGood=results[0].ok&&(!valid||(results[1].ok&&results[1].license==="cc0-1.0"));
  $("healthTimestamp").textContent="Проверено "+new Date().toLocaleTimeString("ru-RU",{hour:"2-digit",minute:"2-digit",second:"2-digit"});
  button.disabled=false;button.textContent="Проверить снова";
  addLog(allGood?"Проверка сервисов завершена: проверки пройдены.":"Проверка сервисов завершена: проверь статусы GitHub / Hugging Face.",allGood?"good":"warn");
}
function updateRuntime(){
  const mode=($("deviceBadge").textContent||"Browser").trim();const online=navigator.onLine!==false;
  const compact=/МОБИЛЬНЫЙ|КОМПАКТНЫЙ/i.test(mode);
  $("networkHealth").textContent=online?(compact?"Компактный режим":"Рабочий режим"):"Нет сети";
  $("networkHealthDetail").textContent=mode+" · "+(online?"браузер сообщает, что сеть доступна":"браузер сообщает об отключении");
  $("networkHealthState").textContent=online?"ГОТОВО":"OFFLINE";
  $("networkHealthState").className="health-state "+(online?"good":"bad");
}
function batchPublished(event){
  const d=event&&event.detail?event.detail:{};
  const images=Number(d.imageCount),bytes=Number(d.totalBytes);
  if(!Number.isSafeInteger(images)||images<=0||!Number.isSafeInteger(bytes)||bytes<0)return;
  stats.images+=images;stats.batches++;stats.bytes+=bytes;stats.lastAt=Date.now();
  stats.lastCommit=typeof d.commitSha==="string"&&/^[a-f0-9]{7,40}$/i.test(d.commitSha)?d.commitSha:"";
  const url=typeof d.url==="string"?d.url:"";
  stats.lastUrl=/^https:\/\/github\.com\/[A-Za-z0-9_.-]+\/[A-Za-z0-9_.-]+\/tree\/[A-Za-z0-9._/-]+$/.test(url)?url:"";
  saveStats();renderStats();
  addLog("GitHub подтвердил публикацию: "+images+" изображений · "+formatBytes(bytes)+(stats.lastCommit?" · commit "+stats.lastCommit.slice(0,8):"")+" · "+String(d.source||"набор данных").slice(0,50),"good");
}
function initialize(){
  renderStats();updateRuntime();
  observeStatus("hfStatus","Hugging Face");observeStatus("scanStatus","Локальная проверка");
  observeStatus("publishStatus","GitHub публикация");observeStatus("hfMeta","Метаданные датасета");
  $("healthCheckBtn").addEventListener("click",checkServices);
  $("clearActivityBtn").addEventListener("click",()=>{
    logItems.length=0;$("activityFeed").replaceChildren();
    const empty=document.createElement("div");empty.className="activity-empty";
    empty.textContent="Журнал очищен. Новые операции появятся здесь.";
    $("activityFeed").appendChild(empty);$("activitySummary").textContent="0 событий";
  });
  window.addEventListener("pulse:batch-published",batchPublished);
  window.addEventListener("online",updateRuntime);window.addEventListener("offline",updateRuntime);
  new MutationObserver(updateRuntime).observe($("deviceBadge"),{childList:true,characterData:true,subtree:true});
  $("lastCommitLine").prepend(document.createTextNode("Статистика хранится только в этом браузере и содержит счётчики публикаций, не токены. "));
  checkServices().catch(error=>addLog("Проверка сервисов не завершена: "+error.message,"warn"));
}
initialize();