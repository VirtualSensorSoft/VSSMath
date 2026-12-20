#!/usr/bin/env python3
"""Select conservative CI components from the complete Git change set."""
import argparse
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]


def select(paths, mapping):
    if not paths:
        return {'full': True, 'documentation_only': False, 'components': [], 'qualification': True, 'reason': 'empty or unavailable diff'}
    changed = set()
    for path in paths:
        matches = [(len(prefix), name) for name, component in mapping.items()
                   for prefix in component['paths'] if path.startswith(prefix)]
        if not matches:
            return {'full': True, 'documentation_only': False, 'components': [], 'qualification': True, 'reason': 'unclassified: ' + path}
        longest = max(n for n, _ in matches)
        owners = {name for n, name in matches if n == longest}
        if len(owners) != 1 or 'core' in owners:
            return {'full': True, 'documentation_only': False, 'components': [], 'qualification': True, 'reason': 'shared or ambiguous: ' + path}
        changed.update(owners)
    while True:
        expanded = changed | {name for name, item in mapping.items() if changed.intersection(item['depends'])}
        if expanded == changed:
            break
        changed = expanded
    return {'full': False, 'documentation_only': changed == {'documentation'},
            'components': sorted(changed), 'qualification': 'probability' in changed,
            'reason': 'classified changes'}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--base', required=True)
    parser.add_argument('--head', required=True)
    parser.add_argument('--event', required=True)
    args = parser.parse_args()
    mapping = json.loads((ROOT / 'cmake/MathTestComponents.json').read_text())
    try:
        base = args.base
        if args.event == 'pull_request':
            base = subprocess.check_output(['git', 'merge-base', base, args.head], cwd=ROOT, text=True).strip()
        elif args.event != 'push':
            raise ValueError('unsupported event')
        raw = subprocess.check_output(['git', 'diff', '--no-renames', '--name-only', '-z', base, args.head, '--'], cwd=ROOT)
        result = select(raw.decode().split('\0')[:-1], mapping)
    except (ValueError, UnicodeError, subprocess.CalledProcessError):
        result = select([], mapping)
    prefixes = sorted({prefix for name in result['components'] for prefix in mapping[name].get('tests', [])})
    import re
    result['regex'] = '' if result['full'] else '^(' + '|'.join(re.escape(p) for p in prefixes + ['math.version', 'math.status', 'math.result', 'math.platform_contract']) + ')(\\.|$)'
    print(json.dumps(result, sort_keys=True))


if __name__ == '__main__':
    main()
