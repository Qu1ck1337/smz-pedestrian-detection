"""Решение по таблице подтверждённых границ и измеренной задержке указанного стенда."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from smz.selection import choose_mode
def main() -> None:
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--analysis',type=Path,required=True)
    p.add_argument('--mac-timing',type=Path,help='Отдельный результат для CPU Mac')
    args=p.parse_args()
    rows=json.loads(args.analysis.read_text())['selection_inputs']
    if args.mac_timing:
        times=json.loads(args.mac_timing.read_text())
        for row in rows:
            row['pipeline_p95_ms']=times[str(row['imgsz'])]['pooled']['pipe95']
    print(json.dumps(choose_mode(rows),ensure_ascii=False,indent=2))
if __name__=='__main__':main()
