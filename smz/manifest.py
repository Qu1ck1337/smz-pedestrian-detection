"""Фактическое окружение текущего процесса; планируемый ПК не подставляется."""
from __future__ import annotations
from datetime import datetime, timezone
import hashlib
from importlib import metadata
import json
from pathlib import Path
import platform
import shutil
import subprocess
import sys
from typing import Any


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def run_readonly(command: list[str]) -> dict[str, Any]:
    try:
        p = subprocess.run(command, capture_output=True, text=True, timeout=15, check=False)
        return {'returncode': p.returncode, 'stdout': p.stdout.strip(), 'stderr': p.stderr.strip()}
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {'error': str(exc)}


def collect_manifest(role: str, *, inspect_torch: bool = False) -> dict[str, Any]:
    if role not in ('development', 'target'):
        raise ValueError('Роль окружения: development или target')
    versions = {}
    for package in ('numpy', 'scipy', 'opencv-python-headless', 'opencv-python', 'PyYAML', 'torch', 'torchvision', 'ultralytics'):
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            versions[package] = None
    report = {'captured_at_utc': datetime.now(timezone.utc).isoformat(), 'role': role,
              'platform': platform.platform(), 'machine': platform.machine(),
              'processor': platform.processor() or None, 'python': sys.version,
              'packages': versions, 'experiment_run': False, 'torch_probe': None}
    if platform.system() == 'Windows':
        report['windows_hardware'] = run_readonly([
            'powershell.exe', '-NoProfile', '-Command',
            '$c=Get-CimInstance Win32_Processor; $s=Get-CimInstance Win32_ComputerSystem; '
            '@{cpu=($c.Name -join "; ");ram_bytes=$s.TotalPhysicalMemory}|ConvertTo-Json -Compress'])
    elif platform.system() == 'Darwin':
        report['cpu_probe'] = run_readonly(['sysctl', '-n', 'machdep.cpu.brand_string'])
        report['ram_bytes_probe'] = run_readonly(['sysctl', '-n', 'hw.memsize'])
    smi = shutil.which('nvidia-smi')
    report['nvidia_smi'] = run_readonly([smi, '--query-gpu=name,memory.total,driver_version,temperature.gpu,clocks.sm',
                                      '--format=csv,noheader,nounits']) if smi else {'available': False}
    if inspect_torch:
        try:
            import torch
            report['torch_probe'] = {
                'cuda_available': torch.cuda.is_available(), 'cuda_build': torch.version.cuda,
                'cudnn': torch.backends.cudnn.version(),
                'deterministic_algorithms': torch.are_deterministic_algorithms_enabled(),
                'cudnn_benchmark': torch.backends.cudnn.benchmark,
                'cudnn_deterministic': torch.backends.cudnn.deterministic,
                'matmul_allow_tf32': torch.backends.cuda.matmul.allow_tf32,
                'cudnn_allow_tf32': torch.backends.cudnn.allow_tf32,
                'devices': [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]}
        except (ImportError, RuntimeError, OSError) as exc:
            report['torch_probe'] = {'error': str(exc)}
    return report


def write_json_new(path: Path, payload: object) -> None:
    """Не перезаписывать предыдущий отчёт молча."""
    text = json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + '\n'
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8') as stream:
        stream.write(text)
