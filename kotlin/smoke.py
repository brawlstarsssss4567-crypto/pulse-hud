import subprocess as sp, re, time, xml.etree.ElementTree as ET
from pathlib import Path
out=Path('proof')
out.mkdir(exist_ok=True)
def shell(*args):
    return sp.check_output(['adb','shell',*map(str,args)]).decode()
def dump():
    info=shell('uiautomator','dump','/sdcard/pulse.xml')
    if 'ERROR' in info:
        return []
    data=shell('cat','/sdcard/pulse.xml')
    (out/'last.xml').write_text(data)
    return list(ET.fromstring(data).iter('node'))
def shot(name):
    (out/(name+'.png')).write_bytes(sp.check_output(['adb','exec-out','screencap','-p']))
def find(text,tap=True,tries=3):
    for _ in range(tries):
        time.sleep(1)
        try:
            nodes=dump()
        except (ET.ParseError,sp.CalledProcessError):
            nodes=[]
        # Android shows this instructional tip on the first immersive launch.
        if any(n.get('text')=='Viewing full screen' for n in nodes):
            for tip in nodes:
                if tip.get('text')=='Got it':
                    x,y,r,b=map(int,re.findall(r'\d+',tip.get('bounds')))
                    shell('input','tap',(x+r)//2,(y+b)//2)
                    print('Dismissed Android immersive help')
                    break
            continue
        for n in nodes:
            s=n.get('text','')
            if (s.endswith(text.strip()) and (not text.startswith('\n') or (s==text.strip() and n.get('clickable')=='true'))) or (text.startswith('p95') and 'p95' in s and 'FPS' in s):
                print('found',s)
                if tap:
                    x,y,r,b=map(int,re.findall(r'\d+',n.get('bounds')))
                    shell('input','tap',(x+r)//2,(y+b)//2)
                return
    shot('failure')
    print(shell('dumpsys','activity','top')[:500])
    raise AssertionError([n.get('text') for n in nodes])
import os
if os.environ.get('PULSE_PACKAGE','').endswith('.orbit36'):
    find('Знакомьтесь, Pulse',False)
    shot('welcome')
    find('Далее')
    find('Улучшите картинку',False)
    find('Далее')
    find('Включите лучи',False)
    find('Назад')
    find('Далее')
    find('Начать')
    find('\nЛаунчер')
    find('Игры',False)
    time.sleep(2)
    shot('launcher')
    find('Закрыть')
    find('Улучшить до 2К',False)
    find('Сделать движение плавнее',False)
    find('На весь экран',False)
    shell('input','swipe',360,1120,360,760,450)
    find('Обучение')
    find('Пропустить')
find('Твой Pulse',False)
shot('home')
hub='Все' if os.environ.get('PULSE_PACKAGE','').endswith(('.orbit','.orbit36')) else 'Режимы'
for page in (hub,'HUD','Система','Студия','Обзор'):
    find('\n'+page)
    time.sleep(1)
    shot(page)
    if page=='Все':
        find('Все приложения')
        find('Поиск приложений',False)
        shot('picker')
        shell('input','keyevent',4)
if os.environ.get('PULSE_PACKAGE','').endswith('.orbit36'):
    shell('input','swipe',360,1120,360,850,450)
    find('Пример 2К')
    find('Готово · 2560×1440',False,12)
    shot('qhd')
    find('Закрыть')
    find('Сцена с лучами')
else:
    shell("input","swipe",360,1130,360,760,350)
    find('Запустить сцену')
# A software GPU can take over one second per frame. Keep the 60 samples
# and ten warm-up frames unchanged, and allow time for shader compilation.
find('p95',False,60)
shot('scene')
if os.environ.get('PULSE_PACKAGE','').endswith('.orbit36'):
    shell('input','tap',780,360)
    time.sleep(1)
    shot('immersive')
    shell('input','tap',780,360)
find('Закрыть')
find('\nСтудия')
find('Начать серию',False)
find('Сравнение замеров',False)
shot('history')
find('Увеличить свой кадр')
find('Попробовать на затмении')
find('Справа ×2',False,6)
shot('photo')
