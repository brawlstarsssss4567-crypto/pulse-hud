const assert=require('node:assert/strict'), vm=require('node:vm'),fs=require('node:fs');
const src=fs.readFileSync('forge/runtime.js','utf8');
let stored='{',sender={},listener,rendered={};
function boot(){
 const win={addEventListener:(k,fn)=>listener=fn};
 vm.runInNewContext(src,{location:{origin:'https://localhost',protocol:'https:'},window:win,document:{querySelector:()=>({contentWindow:sender}),querySelectorAll:()=>[rendered]},localStorage:{getItem:()=>stored,setItem:(k,v)=>stored=v,removeItem:()=>stored=null}});
 return win.PulseSession;
}
let api=boot();
const empty=api.describe();
const sample={v:1,mode:'sr',height:360,at:Date.now(),fps:60,p95:17,frames:40,reused:39,soft:true,rays:true};
const send=(patch={},source=sender,origin='https://localhost')=>listener({source,origin,data:{type:'pulse-sample',sample:{...sample,...patch}}});
send({},{});send({},sender,'https://other.invalid');send({fps:NaN});send({reused:41});send({height:0});send({mode:'x'});assert.equal(api.describe(),empty);
send();assert.match(rendered.textContent,/60.0 FPS/);
api=boot();assert.match(api.describe(),/39 из 40/);api.clear();assert.equal(boot().describe(),empty);
console.log('session checks passed')
