"""Технический прогон на закреплённых 20 кадрах, CPU FP32. Запуск из корня проекта."""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
from dataclasses import asdict
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np
import torch
import ultralytics
from ultralytics import YOLO
from ultralytics.utils.nms import non_max_suppression

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from smz.evaluation import evaluate_frame
from smz.geometry import LEVELS, GROUPS, prepare_image, legacy_bdd_box_to_xyxy
from smz.legacy_bdd import normalize_legacy_frame, exclude_degenerate_boxes

REPORT = ROOT / 'reports/technical/2026-12-01_mac20'
DATA = ROOT / 'data/mac_smoke'
WEIGHT_HASH = '85a76fe86dd8afe384648546b56a7a78580c7cb7b404fc595f97969322d502d5'


def checked_input(image: np.ndarray, name: str) -> None:
    if image is None or image.shape != (720, 1280, 3) or image.dtype != np.uint8:
        raise ValueError(f'Некорректный кадр {name}')


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pilot', action='store_true', help='Использовать закреплённый список из 1000 train-кадров')
    parser.add_argument('--val', action='store_true', help='Основная выборка val')
    args = parser.parse_args()
    pilot, val = args.pilot, args.val
    if val and pilot:
        parser.error('Выберите один split')
    report = ROOT/'reports/technical/2026-12-01_mac_pilot' if pilot else REPORT
    data_dir = ROOT/'data/mac_pilot' if pilot else DATA
    if val:
        report = ROOT/'reports/technical/2026-12-01_mac_val'
        data_dir = ROOT/'data/mac_val'
    names = json.loads((report/'images.json').read_text())['images']
    if pilot and list(names) != json.loads((report/'selection.json').read_text())['names']:
        raise ValueError('Несовпадение выборки с предзаданным пилотом')
    if len(names) != (10000 if val else 1000 if pilot else 20) or any(Path(n).name != n or not n.endswith('.jpg') for n in names):
        raise ValueError('Некорректный состав выборки')
    weights = ROOT/'weights/mac_smoke_yolo11s.pt'
    if hashlib.sha256(weights.read_bytes()).hexdigest() != WEIGHT_HASH:
        raise ValueError('Контрольная сумма весов отличается')
    run = report/'run'
    run.mkdir(exist_ok=val)
    torch.set_num_threads(4)
    model = YOLO(str(weights)).model.cpu().float().eval()
    if model.names[0] != 'person':
        raise ValueError('Некорректная схема классов')
    overlay_dir = data_dir/'overlays'
    overlay_dir.mkdir(exist_ok=True)
    split = 'val' if val else 'train'
    records = []
    first_inputs = []
    model.model[0].register_forward_pre_hook(lambda module, args: first_inputs.append(tuple(args[0].shape)))
    archive = ROOT/'data/annotations/legacy_2018/bdd100k_labels.zip'
    with archive.open('rb') as src:
        if hashlib.file_digest(src,'sha256').hexdigest() != 'a8bed9c8f4371f85a57cbd7aec5d7d40f5723cecfa611de0923e01a18c39822a':
            raise ValueError('Некорректный архив аннотаций')
    with ZipFile(archive) as labels, torch.inference_mode():
        if val and {Path(k).stem for k in labels.namelist() if k.startswith('bdd100k/labels/100k/val/') and k.endswith('.json')} != {Path(n).stem for n in names}:
            raise ValueError('Различается состав val')
        for index, (name, digest) in enumerate(names.items()):
            if val and (run/f'block_{index//100:03}.json').exists():
                continue
            raw = (data_dir/name).read_bytes()
            if hashlib.sha256(raw).hexdigest() != digest:
                raise ValueError(name)
            image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
            checked_input(image, name)
            member = f'bdd100k/labels/100k/{split}/'+Path(name).stem+'.json'
            frame = normalize_legacy_frame(json.loads(labels.read(member)),member)
            frames, excluded = exclude_degenerate_boxes([frame])
            gt, riders = [], []
            for item in frames[0]['labels']:
                if item['category'] in ('person','rider'):
                    box = legacy_bdd_box_to_xyxy(item['box2d'])
                    if item['category'] == 'rider':
                        riders.append(box)
                    else:
                        gt.append(dict(id=item['id'], xyxy=box, **item['attributes']))
            for level in LEVELS:
                array, mapping = prepare_image(image,level)
                before = len(first_inputs)
                output = model(torch.from_numpy(array))
                if first_inputs[before:] != [array.shape]:
                    raise RuntimeError('Размер на входе первого слоя отличается')
                pred = output[0] if isinstance(output,tuple) else output
                if not (pilot or val):
                    np.savez_compressed(DATA/f'{name}.{level}.pre_nms.npz', prediction=pred.numpy())
                detections = non_max_suppression(pred.clone(),conf_thres=.25,iou_thres=.7,max_det=300,nc=80)[0].numpy()
                person = detections[detections[:,5]==0]
                boxes = mapping.inverse(person[:,:4])
                scores = person[:,4]
                metrics = evaluate_frame(boxes,scores,gt,riders)
                records.append(dict(name=name,level=level,shape=list(first_inputs[-1]),gt_ids=[g['id'] for g in gt],
                                    gt=metrics['gt'].tolist(),tp=metrics['tp'].tolist(),fp=metrics['fp'],
                                    matches=asdict(metrics['matches']),excluded=excluded,boxes=boxes.tolist(),
                                    scores=scores.tolist(),all_postnms_input_xyxy=detections.tolist()))
                if val:
                    continue
                if pilot:
                    if len(records) % 400 == 0:
                        print(f'{len(records)}/4000', flush=True)
                    continue
                overlay = image.copy()
                for box,color in [(g['xyxy'],(255,230,30)) for g in gt]+[(r,(0,150,255)) for r in riders]+[(b,(40,230,40)) for b in boxes]:
                    coords=np.rint(box).astype(int)
                    cv2.rectangle(overlay,coords[:2],coords[2:],color,2)
                if not cv2.imwrite(str(overlay_dir/f'{name}.{level}.jpg'),overlay):
                    raise OSError('Не удалось записать визуализацию')
            if val and (index+1)%100==0:
                path=run/f'block_{index//100:03}.json'
                temp=path.with_suffix('.tmp')
                temp.write_text(json.dumps(records))
                temp.replace(path)
                records.clear()
                print(f'{index+1}/10000',flush=True)
    if val:
        return
    (run/'records.json').write_text(json.dumps(records,ensure_ascii=False))
    summary = {}
    for level in LEVELS:
        rows=[r for r in records if r['level']==level]
        summary[level]={g:[sum(r[k][i] for r in rows) for k in ('tp','gt')] for i,g in enumerate(GROUPS)}
        summary[level]['fp']=sum(r['fp'] for r in rows)
    manifest=dict(python=sys.version,os=platform.platform(),device='CPU',torch=torch.__version__,ultralytics=ultralytics.__version__,
                  cv2=cv2.__version__,numpy=np.__version__,weights_sha256=WEIGHT_HASH,groups=GROUPS,summary=summary)
    (run/'summary.json').write_text(json.dumps(manifest,indent=2))
    print(summary,flush=True)


if __name__ == '__main__':
    main()
