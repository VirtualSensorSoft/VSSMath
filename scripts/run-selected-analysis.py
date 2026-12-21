#!/usr/bin/env python3
"""Run the configured analyzer on selected translation units in a compilation database."""
import argparse
import json
from pathlib import Path
import subprocess

parser = argparse.ArgumentParser()
parser.add_argument('build', type=Path)
parser.add_argument('--components', required=True)
parser.add_argument('--targets', required=True)
parser.add_argument('--analyzer', required=True)
args = parser.parse_args()
root = Path(__file__).resolve().parents[1]
mapping = json.loads((root / 'cmake/MathTestComponents.json').read_text())
components = json.loads(args.components)
targets = set(json.loads(args.targets))
test_paths = {root / path for name in components for path in mapping[name].get('test_paths', [])}
database = json.loads((args.build / 'compile_commands.json').read_text())
selected = []
for entry in database:
    source = Path(entry['file']).resolve()
    relative = source.relative_to(root) if source.is_relative_to(root) else None
    if relative is None:
        continue
    paths = [root / prefix for name in components for prefix in mapping[name]['paths']]
    source_selected = relative.parts[0] == 'src' and any(source.is_relative_to(p) for p in paths if p.is_dir())
    test_selected = source in test_paths or any('/' + target + '.dir/' in entry.get('command', '') for target in targets)
    if source_selected or test_selected:
        selected.append(source)
if not selected or len(selected) != len(set(selected)):
    raise SystemExit('empty or duplicate analyzer selection')
for source in selected:
    subprocess.run([args.analyzer, '-p', str(args.build), '--config-file=' + str(root / '.clang-tidy'),
                    '--header-filter=^' + str(root) + '/(include|src|tests)/', str(source)], check=True)
print('Analyzed', len(selected), 'translation units')
