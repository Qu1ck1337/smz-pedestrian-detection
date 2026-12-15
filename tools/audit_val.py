"""Полные сцены независимой от ответов детектора выборки. Рамки исходной разметки."""
from __future__ import annotations
from pathlib import Path
import json
import zipfile
import cv2
import numpy as np
R=Path('reports/technical/2026-12-01_mac_val')
def main() -> None:
    out=Path('data/mac_val/audit');out.mkdir(exist_ok=True)
    names=json.loads((R/'audit_plan.json').read_text())
    if len(set(names))!=200: raise ValueError('Нужно ровно 200 уникальных кадров')
    sections=[];tiles=[]
    with zipfile.ZipFile('data/annotations/legacy_2018/bdd100k_labels.zip') as archive:
        for i,n in enumerate(names,1):
            image=cv2.imread(str(Path('data/mac_val')/n))
            frame=json.loads(archive.read('bdd100k/labels/100k/val/'+Path(n).stem+'.json'))
            for o in frame['frames'][0]['objects']:
                if o['category'] not in ('person','rider'):continue
                b=o['box2d'];a,c=(int(b['x1']),int(b['y1'])),(int(b['x2']),int(b['y2']))
                cv2.rectangle(image,a,c,(50,255,255) if o['category']=='person' else (255,100,255),2)
            cv2.imwrite(str(out/n),image)
            sections.append(f'<section><p>{i}. {n}</p><a href="../{n}">Исходный JPEG</a><br><img loading="lazy" src="{n}" width="100%"></section>')
            tile=cv2.resize(image,(512,288));cv2.putText(tile,str(i),(6,24),cv2.FONT_HERSHEY_SIMPLEX,.7,(0,255,255),2);tiles.append(tile)
            if i%8==0:
                cv2.imwrite(str(out/f'sheet_{i//8:02}.jpg'),np.vstack([np.hstack(tiles[k:k+2]) for k in range(0,8,2)]))
                tiles=[]
    (out/'index.html').write_text('<meta charset="utf-8"><h1>Проверка 200 кадров val</h1><p>Жёлтый — person, фиолетовый — rider.</p>'+''.join(sections))
if __name__=='__main__': main()
