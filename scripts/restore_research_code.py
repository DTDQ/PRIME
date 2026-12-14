#!/usr/bin/env python3
"""Restore archived research scripts to their original, data-relative locations."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import sys


ROOT = Path(__file__).resolve().parents[1]


def contained(root: Path, name: str, prefix: str | None = None) -> Path:
    relative = PurePosixPath(name)
    if relative.is_absolute() or '..' in relative.parts:
        raise ValueError(f'Unsafe relative path: {name}')
    if prefix and (not relative.parts or relative.parts[0] != prefix):
        raise ValueError(f'Expected {prefix}/ path: {name}')
    path = root.joinpath(*relative.parts)
    if not path.resolve().is_relative_to(root.resolve()):
        raise ValueError(f'Path escapes repository through a symlink: {name}')
    return path


def restore(root: Path, workflows: list[str] | None, dry_run: bool = False) -> dict:
    manifest = json.loads((root / 'research/manifest.json').read_text())
    requested = set(workflows or manifest['workflows'])
    unknown = requested - set(manifest['workflows'])
    if unknown:
        raise ValueError(f'Unknown workflows: {", ".join(sorted(unknown))}')
    prepared = []
    unchanged = 0
    # Validate all inputs and conflicts before writing any files.
    for entry in manifest['files']:
        if entry['workflow'] not in requested:
            continue
        source = contained(root, entry['source'])
        target = contained(root, entry['destination'], prefix='outputs')
        if not source.is_file():
            raise FileNotFoundError(source)
        payload = source.read_bytes()
        if hashlib.sha256(payload).hexdigest() != entry['sha256']:
            raise ValueError(f'Archived source checksum mismatch: {entry["source"]}')
        if target.is_symlink() and not target.exists():
            raise ValueError(f'Broken destination symlink: {entry["destination"]}')
        if target.exists():
            if not target.is_file() or target.read_bytes() != payload:
                raise FileExistsError(f'Existing file differs; preserve or move it first: {entry["destination"]}')
            unchanged += 1
        else:
            prepared.append((target, payload))
    if not dry_run:
        for target, payload in prepared:
            target.parent.mkdir(parents=True, exist_ok=True)
            # Exclusive creation prevents replacing a file created after preflight.
            with target.open('xb') as handle:
                handle.write(payload)
    return {'workflows': len(requested), 'new_files': len(prepared),
            'unchanged_files': unchanged, 'dry_run': dry_run}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument('--list', action='store_true', help='List available historical workflows')
    choice.add_argument('--all', action='store_true', help='Restore every archived workflow')
    choice.add_argument('--workflow', action='append', help='Workflow name; may be repeated')
    parser.add_argument('--dry-run', action='store_true', help='Verify all sources and conflicts without writing')
    args = parser.parse_args()
    try:
        if args.list:
            print('\n'.join(json.loads((ROOT / 'research/manifest.json').read_text())['workflows']))
        else:
            print(json.dumps(restore(ROOT, args.workflow, args.dry_run), ensure_ascii=False, indent=2))
    except (OSError, ValueError) as error:
        print(f'Restore failed: {error}', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
