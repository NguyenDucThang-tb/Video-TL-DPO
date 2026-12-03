import importlib.util
from pathlib import Path
import sys

scripts = Path(__file__).resolve().parents[1] / 'scripts'
sys.path.insert(0, str(scripts))
spec = importlib.util.spec_from_file_location('reviewed_eh', scripts / 'eval_reviewed_eventhallusion.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_summary_counts_ties_as_incorrect():
    rows = [{'results': {'base': {'prediction': None, 'correct': False},
                         'adapter': {'prediction': 'yes', 'correct': True}}}]
    result = module.score_summary(rows)
    assert result['base'] == {'n': 1, 'correct': 0, 'ties': 1}
    assert result['adapter'] == {'n': 1, 'correct': 1, 'ties': 0}
