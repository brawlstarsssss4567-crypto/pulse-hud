// Run after Capacitor sync. Preserve the Java namespace while isolating the test build.
import fs from 'node:fs/promises';
const app='android/app/';
const build=app+'build.gradle';
let gradle=await fs.readFile(build,'utf8');
if (!gradle.includes('applicationIdSuffix ".hephaestus11"')) {
  if(!/buildTypes\s*\{/.test(gradle)) throw Error('Android buildTypes missing');
  gradle=gradle.replace(/buildTypes\s*\{/,s=>s+'\n        debug { applicationIdSuffix ".hephaestus11" }');
  gradle=gradle.replace(/versionName\s+"[^"]+"/,'versionName "Hephaestus 1.1"');
  await fs.writeFile(build,gradle);
}
const res=app+'src/main/res/';
async function resource(name,xml){
  await fs.mkdir(res+name.split('/')[0],{recursive:true});
  await fs.writeFile(res+name+'.xml',xml);
}
const mark='<path android:fillColor="#FF884E" android:pathData="M26,61 L44,29 H59 L41,61 Z M42,79 L62,44 H77 L57,79 Z"/><path android:fillColor="#FFF3EA" android:pathData="M59,39 L66,29 H81 L74,39 Z"/>';
const vector=(bg='')=>'<vector xmlns:android="http://schemas.android.com/apk/res/android" android:width="108dp" android:height="108dp" android:viewportWidth="108" android:viewportHeight="108">'+bg+mark+'</vector>';
await resource('drawable/forge_mark',vector());
await resource('values/forge_colors','<resources><color name="forge_dark">#151317</color></resources>');
for(const name of ['ic_launcher','ic_launcher_round']){
 await resource('mipmap-anydpi-v26/'+name,'<adaptive-icon xmlns:android="http://schemas.android.com/apk/res/android"><background android:drawable="@color/forge_dark"/><foreground android:drawable="@drawable/forge_mark"/></adaptive-icon>');
 await resource('mipmap-anydpi/'+name,vector('<path android:fillColor="#151317" android:pathData="M0,0 H108 V108 H0 Z"/>'));
}
const values=res+'values/strings.xml';
let strings=await fs.readFile(values,'utf8');
strings=strings.replace(/(<string name="(?:app_name|title_activity_main)">)[^<]*/g,'$1Pulse: Hephaestus');
await fs.writeFile(values,strings);
