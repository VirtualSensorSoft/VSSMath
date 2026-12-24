import importlib.util
import json
import re
from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]


def load(name, file):
    spec = importlib.util.spec_from_file_location(name, ROOT / file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


selector = load('selector', 'scripts/select-ci-tests.py')
summary = load('summary', 'scripts/check-ci-summary.py')
mapping = json.loads((ROOT / 'cmake/MathTestComponents.json').read_text())


class SelectionTests(unittest.TestCase):
    def test_components(self):
        select = lambda *paths: selector.select(paths, mapping)
        signal = select('src/signal/Fourier.cpp')
        self.assertEqual(signal['components'], ['signal'])
        self.assertFalse(signal['qualification'])
        self.assertRegex('math.signal.fourier', signal['regex'])
        probability = select('src/probability/Distribution.cpp')
        self.assertTrue(probability['qualification'])
        self.assertIn('signal', probability['components'])
        self.assertIn('covariance', select('src/linear/LU.cpp')['components'])
        self.assertEqual(select('tests/algorithms/test_fourier.cpp')['components'], ['signal'])
        summary_test = 'tests/algorithms/test_order_statistics.cpp'
        probability_test = 'tests/algorithms/test_truncated_normal.cpp'
        for path in (summary_test, probability_test):
            plan = select(path)
            self.assertFalse(plan['full'])
            self.assertFalse(plan['qualification'])
            self.assertRegex('math.probability.truncated_normal', plan['regex'])
        self.assertTrue(select(summary_test, 'src/probability/Distribution.cpp')['qualification'])
        self.assertTrue(select(probability_test, 'tests/algorithms/unknown_reference.cpp')['full'])
        for path in ('include/vss/math/Core.hpp', 'unknown.cpp', 'tests/unit/unknown.cpp',
                     'cmake/MathTestComponents.json', 'scripts/select-ci-tests.py'):
            self.assertTrue(select(path)['full'], path)
        self.assertTrue(select()['full'])
        self.assertTrue(select('docs/guide.md')['documentation_only'])
        self.assertTrue(select('docs/guide.md', 'src/probability/Distribution.cpp')['qualification'])

    def test_git_history_renames_deletions_and_missing_base(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            def git(*args):
                return subprocess.check_output(['git', *args], cwd=root, text=True,
                                               stderr=subprocess.DEVNULL).strip()
            git('init')
            git('config', 'user.name', 'Fixture')
            git('config', 'user.email', 'fixture@example.invalid')
            (root / 'src/signal').mkdir(parents=True)
            (root / 'src/signal/a.cpp').write_text('a')
            git('add', '.')
            git('commit', '-m', 'base')
            base = git('rev-parse', 'HEAD')
            git('mv', 'src/signal/a.cpp', 'src/signal/b.cpp')
            git('commit', '-m', 'rename')
            (root / 'src/signal/b.cpp').unlink()
            (root / 'unknown').write_text('b')
            git('add', '-A')
            git('commit', '-m', 'delete and add')
            head = git('rev-parse', 'HEAD')
            for event in ('pull_request', 'push'):
                paths = selector.diff_paths(base, head, event, root)
                self.assertEqual(set(paths), {'src/signal/a.cpp', 'unknown'})
                self.assertTrue(selector.select(paths, mapping)['full'])
            with self.assertRaises(subprocess.CalledProcessError):
                selector.diff_paths('missing', head, 'pull_request', root)

    def test_summary_requires_all_selected_jobs(self):
        plan = dict(version='1', full='false', documentation_only='false',
                    components='["signal"]', qualification='false')
        jobs = {name: {'result': 'success'} for name in summary.JOBS}
        jobs['selection']['outputs'] = plan
        summary.verify(jobs)
        for result in ('failure', 'cancelled', 'skipped'):
            jobs['coverage']['result'] = result
            with self.assertRaises(ValueError):
                summary.verify(jobs)
        jobs['coverage']['result'] = 'success'
        del jobs['coverage']
        with self.assertRaises(ValueError):
            summary.verify(jobs)

    def test_documentation_skips_are_explicit(self):
        jobs = {name: {'result': 'success'} for name in summary.JOBS}
        jobs['selection']['outputs'] = dict(version='1', full='false',
            documentation_only='true', components='["documentation"]')
        for name in summary.expected(jobs['selection']['outputs']):
            jobs[name]['result'] = 'skipped'
        summary.verify(jobs)
        jobs['static-analysis']['result'] = 'failure'
        with self.assertRaises(ValueError):
            summary.verify(jobs)


if __name__ == '__main__':
    unittest.main()
