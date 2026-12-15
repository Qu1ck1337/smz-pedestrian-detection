"""Иллюстрации результатов и локальный просмотр любого случая пропуска."""
from __future__ import annotations
import json
from pathlib import Path
import cv2
import numpy as np
from PIL import Image,ImageDraw,ImageFont
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path('reports/technical/2026-12-01_mac_val')
LEVELS=(320,640,960,1280)

def main() -> None:
    a=json.loads((R/'analysis.json').read_text())
    fig,ax=plt.subplots(figsize=(7.1,3.8))
    for g,label,col,marker in [('S','Малые (S)','#b34726','o'),('L','Крупные (L)','#184c72','s'),('C','Подгруппа C','#34735e','^')]:
        v=[a['metrics'][f'R_{g}_{z}'] for z in LEVELS]
        p=np.array([item['estimate']*100 for item in v])
        lo=np.array([item['lo95']*100 for item in v]);hi=np.array([item['hi95']*100 for item in v])
        ax.plot(LEVELS,p,marker=marker,color=col,label=label,lw=2,ms=5)
        ax.fill_between(LEVELS,lo,hi,color=col,alpha=.13)
    ax.set(ylim=(0,100),xticks=LEVELS,xlabel='Длинная сторона входа, пиксели',ylabel='Найденные пешеходы, %')
    ax.spines[['top','right']].set_visible(False);ax.grid(axis='y',alpha=.2);ax.legend(loc='best',frameon=False)
    fig.tight_layout();fig.savefig(R/'recall.png',dpi=180);plt.close(fig)
    errors=json.loads((R/'errors.json').read_text())
    # Первый подходящий по имени кадра, без ранжирования по confidence.
    example=next(e for e in errors if 'S' in e['groups'] and 'C' in e['groups'] and e['outcomes'][1]=='0' and e['outcomes'][3]=='1' and e['light']=='daytime' and not e['border'])
    name=example['name']
    info=json.loads((R/'images.json').read_text())['images']
    i=sorted(info).index(name)
    rows={r['level']:r for r in json.loads((R/'run'/f'block_{i//100:03}.json').read_text()) if r['name']==name}
    original=cv2.imread(str(Path('data/mac_val')/name))
    x,y,x2,y2=example['box'];cx,cy=int((x+x2)/2),int((y+y2)/2);x0=np.clip(cx-90,0,1100);y0=np.clip(cy-75,0,570)
    panels=[]
    for z in (640,1280):
        arr=original.copy()
        cv2.rectangle(arr,(round(x),round(y)),(round(x2),round(y2)),(20,180,255),2)
        for box in rows[z]['boxes']:
            b=np.rint(box).astype(int);cv2.rectangle(arr,tuple(b[:2]),tuple(b[2:]),(255,135,25),1)
        tile=cv2.resize(arr[y0:y0+150,x0:x0+180],(360,300));cv2.putText(tile,str(z),(8,27),0,.8,(0,0,0),4);cv2.putText(tile,str(z),(8,27),0,.8,(255,255,255),1)
        panels.append(tile)
    cv2.imwrite(str(R/'example.png'),np.hstack(panels))
    (R/'example.json').write_text(json.dumps(example,ensure_ascii=False,indent=2))
    # Локальная автономная страница: браузеру не нужен локальный HTTP-сервер.
    out=Path('data/mac_val/errors');out.mkdir(exist_ok=True)
    byname={}
    for e in errors: byname.setdefault(e['name'],[]).append(e)
    for i in range(100):
        batch=json.loads((R/'run'/f'block_{i:03}.json').read_text())
        byframe={}
        for row in batch:
            if row['name'] in byname:
                byframe.setdefault(row['name'],{})[row['level']]=row['boxes']
        for n,levels in byframe.items():
            body='''<!doctype html><meta charset="utf-8"><title>Проверка пропусков</title><p>Выберите размер входа. Жёлтый контур — выбранный объект GT, голубые — предсказания person. Масштаб равен длине входа, делённой на 1280.</p><select id="z"><option>320</option><option>640</option><option>960</option><option selected>1280</option></select> <select id="o"></select><p id="stat"></p><canvas width="1280" height="720" style="max-width:100%"></canvas><script>'''
            data='const cases='+json.dumps(byname[n],ensure_ascii=False)+'; const boxes='+json.dumps(levels)+';'
            js="""const img=new Image(),c=document.querySelector('canvas').getContext('2d');for(const [i,e] of cases.entries()){o.add(new Option('GT '+e.id,i))}
            function box(b,color){c.strokeStyle=color;c.lineWidth=2;c.strokeRect(b[0],b[1],b[2]-b[0],b[3]-b[1]);}
            function draw(){c.drawImage(img,0,0);const e=cases[+o.value];for(const b of boxes[z.value])box(b,'#30bbff');box(e.box,'#ffb900');stat.textContent='Группы '+e.groups+' • s='+e.s.toFixed(1)+' • h='+e.h.toFixed(1)+' • обнаружение 320/640/960/1280: '+e.outcomes;}
            z.onchange=o.onchange=draw;img.onload=draw;img.src='../'+"""+json.dumps(n)+';</script>'
            (out/(n+'.html')).write_text(body+data+js)
    (out/'index.html').write_text('<meta charset="utf-8"><h1>Кадры с пропусками</h1>'+''.join(f'<p><a href="{n}.html">{n}</a> ({len(v)} объектов)</p>' for n,v in byname.items()))
if __name__=='__main__': main()
