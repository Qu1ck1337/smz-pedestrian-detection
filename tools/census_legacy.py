"""Перепись закреплённого архивного BDD100K 2018; без изображений и модели."""
from __future__ import annotations
import argparse
from pathlib import Path, PurePosixPath
import sys
from zipfile import ZipFile, BadZipFile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from smz.legacy_bdd import read_legacy_split, exclude_degenerate_boxes
from smz.census import census_frames
from smz.manifest import sha256_file, write_json_new

# SHA256 конкретного полученного архива, не эталон официальной редакции det_20.
EXPECTED_SHA256 = 'a8bed9c8f4371f85a57cbd7aec5d7d40f5723cecfa611de0923e01a18c39822a'


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--split', choices=['train', 'val'], required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.output.exists():
            raise FileExistsError('Существующий отчёт не перезаписывается')
        digest = sha256_file(args.archive)
        if digest != EXPECTED_SHA256:
            raise ValueError('SHA256 не совпадает с закреплённой копией; требуется проверка источника')
        with ZipFile(args.archive) as z:
            names = [i.filename for i in z.infolist() if not i.is_dir()]
            split_names = {s: {PurePosixPath(n).stem for n in names
                              if PurePosixPath(n).parent.name == s and n.endswith('.json')}
                           for s in ('train', 'val')}
            if len(names) != 80000 or len(split_names['train']) != 70000 or len(split_names['val']) != 10000:
                raise ValueError('Неожиданный состав архива')
            if split_names['train'] & split_names['val']:
                raise ValueError('Пересечение train и val')
        frames = read_legacy_split(args.archive, args.split)
        frames, excluded = exclude_degenerate_boxes(frames)
        result = census_frames(frames, coordinate_convention='bdd-legacy-continuous', target_category='person')
        result.update(annotation_file=args.archive.name, annotation_sha256=digest,
                      source_url='https://archive.org/download/bdd100k/bdd100k_labels.zip',
                      declared_split=args.split, protocol_data_amendment='v4-2026-11-24',
                      train_val_name_overlap=0, equivalent_to_det20=False)
        result['excluded_degenerate_person_rider'] = excluded
        write_json_new(args.output, result)
        print(f'Сохранено: {args.output}')
        print({k: result[k] for k in ('images', 'negative_images', 'GT', 'images_with_group')})
    except (OSError, ValueError, TypeError, KeyError, BadZipFile) as exc:
        parser.exit(2, f'Ошибка: {exc}\n')


if __name__ == '__main__':
    main()
