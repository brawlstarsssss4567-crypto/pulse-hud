"""Start and stop the actual overlay in the disposable AOSP test emulator."""
import runpy
import time

scene=runpy.run_path("kotlin/smoke.py")
find,shell,shot=(scene[key] for key in ("find","shell","shot"))
pkg='ru.pulse.hud.native20'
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
assert running(), 'HUD did not enter foreground'
find('Остановить HUD')
time.sleep(2)
assert not running(), 'HUD was still in foreground'
shot('stopped')
print('HUD start and stop passed')
