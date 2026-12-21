#!/usr/bin/env python3
"""Check the exact set of required CI job results against the selection plan."""
import json
import os

JOBS = {
    'selection', 'documentation-policy', 'build-and-test', 'format',
    'full-suite-inventory', 'documentation', 'performance-contract',
    'algorithm-performance-contract', 'static-analysis', 'coverage',
    'security', 'thread-safety',
}


def expected(plan):
    if plan.get('version') != '1' or plan.get('full') not in ('true', 'false'):
        raise ValueError('invalid selection output')
    full = plan['full'] == 'true'
    docs = plan.get('documentation_only') == 'true'
    components = set(json.loads(plan.get('components', '[]')))
    broad = full or bool(components & {'linear', 'statistics', 'covariance', 'differentiation', 'probability'})
    optional = set()
    if docs and not full:
        optional.update({'full-suite-inventory', 'documentation', 'static-analysis', 'coverage',
                         'performance-contract', 'algorithm-performance-contract', 'thread-safety'})
    elif not broad:
        optional.update({'performance-contract', 'algorithm-performance-contract', 'thread-safety'})
    return optional


def verify(jobs):
    if set(jobs) != JOBS:
        raise ValueError('unexpected or absent jobs: ' + str(sorted(set(jobs) ^ JOBS)))
    if jobs['selection']['result'] != 'success':
        raise ValueError('selection failed')
    optional = expected(jobs['selection']['outputs'])
    for name in sorted(JOBS):
        result = jobs[name]['result']
        print(name, result, '(not selected)' if name in optional else '(required)')
        if result != 'success' and not (result == 'skipped' and name in optional):
            raise ValueError(f'{name}: {result}')


if __name__ == '__main__':
    verify(json.loads(os.environ['NEEDS']))
