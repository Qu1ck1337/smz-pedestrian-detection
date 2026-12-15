"""Дополнительная проверка установленных Ultralytics/PyTorch без весов модели."""
from __future__ import annotations
import argparse
from datetime import datetime
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
from smz.geometry import LEVELS, prepare_image
from smz.manifest import collect_manifest, write_json_new


def main() -> None:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=ROOT/'reports/technical'/('target_'+datetime.now().strftime('%Y%m%d_%H%M%S')))
    args=parser.parse_args()
    if args.output.exists(): parser.exit(2,'Выберите новую папку отчёта\n')
    args.output.mkdir(parents=True)
    result={'kind':'target_integration_no_model_weights','status':'failed','checks':[],
            'not_tested':['YOLO_forward','NMS','actual_model_input_no_second_resize','latency','dataset']}
    try:
        import cv2
        import torch
        from ultralytics.data.augment import LetterBox
        rng=np.random.default_rng(20261012)
        for h,w in ((720,1280),(101,203),(719,1279)):
            bgr=rng.integers(0,256,(h,w,3),dtype=np.uint8)
            for level in LEVELS:
                prepared,_=prepare_image(bgr,level)
                official=LetterBox(new_shape=(level,level),auto=True,scaleup=False,
                                   scale_fill=False,stride=32,center=True,
                                   padding_value=114,interpolation=cv2.INTER_LINEAR)(image=bgr)
                reference=np.ascontiguousarray(official[:,:,::-1].transpose(2,0,1)[None],dtype=np.float32)/255.
                np.testing.assert_array_equal(prepared,reference)
                result['checks'].append({'shape_hw':[h,w],'imgsz':level,'matches_official_LetterBox':True})
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA недоступна; GPU-эксперимент пока не готов')
        x=torch.tensor([1.,2.,3.],device='cuda')
        torch.cuda.synchronize()
        np.testing.assert_array_equal((x*2).cpu().numpy(),[2,4,6])
        result['cuda_small_operation']=True
        result['status']='passed'
    except (ImportError,RuntimeError,AssertionError,TypeError,OSError) as exc:
        result['error']=str(exc)
    write_json_new(args.output/'integration.json',result)
    write_json_new(args.output/'manifest.json',collect_manifest('target',inspect_torch=True))
    print(f"{result['status']}: {args.output}")
    if result['status']!='passed':
        print(result.get('error'))
        raise SystemExit(1)


if __name__=='__main__': main()
