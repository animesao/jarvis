#!/usr/bin/env python3
"""Install J.A.R.V.I.S. Python dependencies into the repository .venv."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
VENV = ROOT / '.venv'
VENV_PYTHON = VENV / ('Scripts/python.exe' if os.name == 'nt' else 'bin/python')


def install(*, release: bool = False) -> Path:
    if not VENV_PYTHON.is_file():
        subprocess.run([sys.executable, '-m', 'venv', str(VENV)], cwd=ROOT, check=True)
    requirements = ROOT / ('requirements-release.txt' if release else 'requirements.txt')
    subprocess.run([str(VENV_PYTHON), '-m', 'pip', 'install', '-r', str(requirements)], cwd=ROOT, check=True)
    return VENV_PYTHON


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--release', action='store_true', help='install pinned desktop build dependencies')
    args = parser.parse_args()
    try:
        python = install(release=args.release)
    except (OSError, subprocess.CalledProcessError) as error:
        print(f'Local installation failed: {error}', file=sys.stderr)
        return 1
    print(f'Environment ready: {python}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
