#!/usr/bin/env python3
"""Select conservative CI components from a complete Git diff."""
import argparse
import json
from pathlib import Path
import re
import subprocess

ROOT = Path(__file__).resolve().parents[1]
BASELINE = ('math.version', 'math.status', 'math.result', 'math.platform_contract', 'math.installed_consumer')


def full(reason):
    return dict(version=1, full=True, documentation_only=False, components=[],
                qualification=True, reason=reason, regex='')


def select(paths, mapping):
    if not paths:
        return full('empty or unavailable diff')
    changed = set()
    implementation_changed = False
    for path in paths:
        exact = [name for name, item in mapping.items() if path in item.get('test_paths', [])]
        matches = [(len(prefix), name) for name, item in mapping.items()
                   for prefix in item['paths'] if path.startswith(prefix)]
        if len(exact) == 1:
            changed.add(exact[0])
            continue
        if exact or not matches:
            return full('unclassified or ambiguous: ' + path)
        longest = max(n for n, _ in matches)
        owners = {name for n, name in matches if n == longest}
        if len(owners) != 1 or 'core' in owners:
            return full('shared or ambiguous: ' + path)
        changed.update(owners)
        implementation_changed = True
    while True:
        expanded = changed | {name for name, item in mapping.items()
                              if changed.intersection(item['depends'])}
        if expanded == changed:
            break
        changed = expanded
    prefixes = sorted({test for name in changed for test in mapping[name].get('tests', []) + mapping[name].get('additional_tests', [])}
                      | set(BASELINE))
    regex = '^(' + '|'.join(re.escape(p) for p in prefixes) + ')$'
    return dict(version=1, full=False, documentation_only=changed == {'documentation'},
                # Registered tests do not change sampler implementation or shared
                # references. Unknown test inputs still select full validation.
                components=sorted(changed), qualification=implementation_changed and 'probability' in changed,
                reason='classified changes', regex=regex)


def diff_paths(base, head, event, root=ROOT):
    if event == 'pull_request':
        base = subprocess.check_output(['git', 'merge-base', base, head], cwd=root,
                                       text=True).strip()
    elif event not in ('push', 'probe'):
        raise ValueError('unsupported event')
    raw = subprocess.check_output(['git', 'diff', '--no-renames', '--name-only', '-z',
                                   base, head, '--'], cwd=root)
    return raw.decode().split('\0')[:-1]


def main():
    parser = argparse.ArgumentParser()
    for arg in ('base', 'head', 'event'):
        parser.add_argument('--' + arg, required=True)
    args = parser.parse_args()
    mapping = json.loads((ROOT / 'cmake/MathTestComponents.json').read_text())
    try:
        paths = diff_paths(args.base, args.head, args.event)
        if args.event == 'probe' and (not paths or not all(p.startswith(('src/signal/', 'include/vss/math/signal/')) for p in paths)):
            raise ValueError('probe must contain only signal changes')
        result = select(paths, mapping)
    except (ValueError, UnicodeError, subprocess.CalledProcessError):
        result = full('diff unavailable')
    result['targets'] = sorted({target for name in result['components'] for target in mapping[name].get('targets', []) + mapping[name].get('additional_targets', [])} | {'test_version', 'test_status', 'test_result', 'test_platform_contract'}) if not result['full'] else []
    print(json.dumps(result, sort_keys=True))


if __name__ == '__main__':
    main()
