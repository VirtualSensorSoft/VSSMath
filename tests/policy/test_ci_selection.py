import importlib.util
import json
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location('selector', ROOT / 'scripts/select-ci-tests.py')
selector = importlib.util.module_from_spec(spec)
spec.loader.exec_module(selector)
MAPPING = json.loads((ROOT / 'cmake/MathTestComponents.json').read_text())


class SelectionTests(unittest.TestCase):
    def test_components(self):
        select = lambda *paths: selector.select(paths, MAPPING)
        self.assertIn('signal', select('src/signal/Fourier.cpp')['components'])
        probability = select('src/probability/Distribution.cpp')
        self.assertTrue(probability['qualification'])
        self.assertIn('signal', probability['components'])
        self.assertTrue(select('include/vss/math/Core.hpp')['full'])
        self.assertTrue(select('unknown.cpp')['full'])
        self.assertTrue(select()['full'])
        self.assertTrue(select('docs/guide.md')['documentation_only'])
        self.assertTrue(select('tests/unit/unknown.cpp')['full'])
        self.assertTrue(select('docs/guide.md', 'src/probability/Distribution.cpp')['qualification'])


if __name__ == '__main__':
    unittest.main()
