from pathlib import Path
import re,base64,json
root=Path('pulsehud_work/www')
def data(s):
 return 'data:text/javascript;base64,'+base64.b64encode(s.encode()).decode()
def module(p):
 return data(re.sub(r"from '(\.{1,2}/[^']+)'",lambda m:"from '"+module(p.parent/m[1])+"'",p.read_text()))
scene=root/'hephaestus'
lab=re.sub(r'<script src="([^"]+)"></script>',lambda m:'<script>'+ (scene/m[1]).read_text()+'</script>',(scene/'index.html').read_text())
lab=lab.replace("postMessage('pulse-close',location.origin)","postMessage('pulse-close','*')").replace('new URLSearchParams(location.search)','new URLSearchParams("FORGE_PARAMS")')
def embed(m):
 p=root/m[1]
 if 'type="module"' in m[0]:
  return '<script type="module" src="'+module(p)+'"></script>'
 s=p.read_text()
 # In a local file the sender origin can serialize as "null". Require the
 # exact iframe window as before. Only the close message is handled.
 s=s.replace("e.origin===location.origin&&e.data","(e.origin===location.origin||(location.protocol==='file:'&&e.origin==='null'))&&e.data")
 s=s.replace("event.origin !== location.origin || event.data","(event.origin !== location.origin && !(location.protocol==='file:'&&event.origin==='null')) || event.data")
 if p.name=='forge.js':
  s=s.replace("f.src='hephaestus/index.html?'+new URLSearchParams(opts);","f.addEventListener('load',()=>{try{f.contentDocument.getElementById('exit').onclick=()=>box.close()}catch{}});f.srcdoc=window.studioSource.replace('FORGE_PARAMS',new URLSearchParams(opts).toString());")
 if p.name=='pulse-graphics-lab.js':
  s=s.replace("frame.src = 'hephaestus/index.html';","frame.srcdoc=window.studioSource;")
 return '<script'+(' defer' if ' defer' in m[0] else '')+' src="'+data(s)+'"></script>'
html=(root/'index.html').read_text()
html=re.sub(r'<link rel="stylesheet" href="([^"]+)">',lambda m:'<style>'+ (root/m[1]).read_text()+'</style>',html)
html=re.sub(r'<script[^>]*src="([^"]+)"[^>]*></script>',embed,html)
html=html.replace('</head>','<script>window.studioSource='+json.dumps(lab).replace('<','\\u003c')+'</script></head>')
assert not re.search(r'<script[^>]*src="(?!data:)',html)
Path('Hephaestus-Preview.html').write_text(html)
