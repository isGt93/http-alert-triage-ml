import csv
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]


class ReleaseTests(unittest.TestCase):
    def test_dataset_contains_three_classes_and_only_the_demo_host(self):
        from evaluate_csv import read_cases
        from predict import LABELS

        cases = read_cases(ROOT / 'examples' / 'test100.csv')
        self.assertEqual(len(cases), 100)
        self.assertEqual({label for _, _, label in cases}, set(LABELS))
        for request, response, _ in cases:
            self.assertIn('Host: triage-demo.invalid', request)
            self.assertTrue(response.startswith('HTTP/1.1 '))

    def test_single_and_batch_predictions_match(self):
        from evaluate_csv import read_cases

        source = ROOT / 'examples' / 'test100.csv'
        request, response, expected = read_cases(source)[0]
        with tempfile.TemporaryDirectory() as temporary:
            result_path = Path(temporary) / 'result.csv'
            single = subprocess.run([sys.executable, str(ROOT / 'predict.py')], cwd=temporary,
                                    input=json.dumps({'request': request, 'response': response}),
                                    capture_output=True, encoding='utf-8', check=True, timeout=30)
            result = json.loads(single.stdout)
            subprocess.run([sys.executable, str(ROOT / 'evaluate_csv.py'), '--csv', str(source),
                            '--output', str(result_path)], cwd=temporary, capture_output=True,
                           encoding='utf-8', check=True, timeout=30)
            with result_path.open(encoding='utf-8-sig', newline='') as stream:
                rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 100)
        self.assertEqual(rows[0]['预期结果'], expected)
        self.assertEqual(rows[0]['预测结果'], result['label'])
        self.assertAlmostEqual(float(rows[0]['置信度']), result['confidence'], places=7)
        self.assertAlmostEqual(sum(result['probabilities'].values()), 1.0)


if __name__ == '__main__':
    unittest.main()
