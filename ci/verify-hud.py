"""Start and stop the actual overlay in the disposable AOSP test emulator."""
import os
import runpy
import time

scene=runpy.run_path("kotlin/smoke.py")
find,shell,shot=(scene[key] for key in ("find","shell","shot"))
pkg=os.environ.get('PULSE_PACKAGE','ru.pulse.hud.native20')
find('Закрыть')
shell('appops','set',pkg,'SYSTEM_ALERT_WINDOW','allow')
shell('pm','grant',pkg,'android.permission.POST_NOTIFICATIONS')
find('\nHUD')
find('Запустить HUD')
time.sleep(3)
def running():
    data=shell('dumpsys','activity','services',pkg)
    return 'ru.pulse.Hud' in data and 'isForeground=true' in data
shot('overlay')
if pkg.endswith('.orbit36'):
    shell('input','keyevent',3)
    time.sleep(3)
    assert running(), 'HUD stopped in background'
    shot('background')
    shell('am','start','-W','--activity-single-top','-n',pkg+'/ru.pulse.MainActivity')
    time.sleep(1)
assert running(), 'HUD did not enter foreground'
find('Остановить HUD')
time.sleep(2)
assert not running(), 'HUD was still in foreground'
shot('stopped')
print('HUD start and stop passed')

# A successful timing sample can still be a normal buffer in place of RGB.
from PIL import Image
with Image.open('proof/scene.png') as shot_image:
    pixels=list(shot_image.convert('RGB').getdata())
    violet=sum(95<r<163 and 95<g<163 and b>236 for r,g,b in pixels)
    warm=sum(r>150 and g>45 and r>b*1.35 for r,g,b in pixels)
    cold=sum(b>150 and b>r*1.5 for r,g,b in pixels)
    print("Scene colors",violet,warm,cold)
    assert violet<len(pixels)*.035 and warm>800 and cold>800

if pkg.endswith('.orbit36'):
    for path in ('qhd','scene','immersive'):
        with Image.open('proof/'+path+'.png') as capture:
            assert capture.width>capture.height, 'Expected landscape '+path
