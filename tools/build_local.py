#!/usr/bin/env python3
"""Build the native runtime, or explicitly request an approved desktop bundle."""
from __future__ import annotations

import argparse
import subprocess
import sys

from setup_assets import AssetError, require_distribution_approval
from tools.install_local import ROOT, VENV_PYTHON, install


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--desktop', action='store_true', help='build a frozen desktop bundle (requires asset approval)')
    args = parser.parse_args()
    try:
        if args.desktop:
            require_distribution_approval()
            python = install(release=True)
            for flags in ([], ['--verify']):
                subprocess.run([str(python), 'setup_assets.py', *flags], cwd=ROOT, check=True)
        else:
            python = VENV_PYTHON if VENV_PYTHON.is_file() else sys.executable
        flags = [] if args.desktop else ['--native-only']
        return subprocess.run([str(python), 'tools/build_desktop.py', *flags], cwd=ROOT).returncode
    except (AssetError, OSError, subprocess.CalledProcessError) as error:
        print(f'Local build failed: {error}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
