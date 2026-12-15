"""Команды подготовки: python -m smz --help. Нет скачивания или запуска YOLO."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
from smz.manifest import collect_manifest, sha256_file, write_json_new


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    manifest = commands.add_parser('manifest', help='Сведения о текущем компьютере')
    manifest.add_argument('--role', choices=['development', 'target'], required=True)
    manifest.add_argument('--inspect-torch', action='store_true')
    manifest.add_argument('--output', type=Path, required=True)
    census = commands.add_parser('census', help='Перепись JSON-разметки без загрузки изображений')
    census.add_argument('--annotations', type=Path, required=True)
    census.add_argument('--coordinate-convention', choices=['scalabel-inclusive'], required=True)
    census.add_argument('--target-category', choices=['pedestrian', 'person'], default='pedestrian')
    census.add_argument('--split', choices=['train', 'val'], required=True)
    census.add_argument('--output', type=Path, required=True)
    selection = commands.add_parser('select', help='Выбор по проверенным доверительным границам')
    selection.add_argument('--input', type=Path, required=True)
    selection.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.output.exists():
            raise FileExistsError('Выберите новый путь: существующий отчёт сохраняется')
        if args.command == 'manifest':
            result = collect_manifest(args.role, inspect_torch=args.inspect_torch)
        elif args.command == 'census':
            from smz.census import census_frames
            payload = json.loads(args.annotations.read_text(encoding='utf-8'))
            result = census_frames(payload, coordinate_convention=args.coordinate_convention,
                                   target_category=args.target_category)
            result.update(annotation_file=args.annotations.name, annotation_sha256=sha256_file(args.annotations),
                          declared_split=args.split)
        else:
            from smz.selection import choose_mode
            result = choose_mode(json.loads(args.input.read_text(encoding='utf-8')))
        write_json_new(args.output, result)
        print(f'Сохранено: {args.output}')
    except (OSError, ValueError, TypeError, KeyError, ImportError) as exc:
        parser.exit(2, f'Ошибка: {exc}\n')


if __name__ == '__main__':
    main()
