import json
import unittest
from pathlib import Path
from check_progress import parse_report
from collect_results import render

class Checks(unittest.TestCase):
    def setUp(self):
        self.data = json.loads(Path(__file__).with_name('example-report.json').read_text())
    def test_template_and_mismatched_number(self):
        self.assertEqual(parse_report(json.dumps(self.data), 1)[0], 'in progress')
        self.assertTrue(parse_report(json.dumps(self.data), 2)[0].startswith('invalid'))
    def test_bad_json_and_invalid_field(self):
        self.assertTrue(parse_report('{', 1)[0].startswith('invalid'))
        self.data['intuition'] = 2
        self.assertTrue(parse_report(json.dumps(self.data), 1)[0].startswith('invalid'))
    def test_nonfinite_json_numbers(self):
        for number in ('1e999', '-1e999', 'NaN', 'Infinity', '-Infinity'):
            with self.subTest(number=number):
                text = '{"exercise":1,"status":"completed","results":{"score":' + number + '}}'
                self.assertTrue(parse_report(text, 1)[0].startswith('invalid'))
        self.assertEqual(parse_report('{"exercise":1,"status":"completed","results":{"score":1e2}}', 1)[0], 'completed')
    def test_completed_and_blocked(self):
        for status in ('completed', 'blocked'):
            self.data['status'] = status
            self.assertEqual(parse_report(json.dumps(self.data), 1)[0], status)
    def test_render_escapes_untrusted_table(self):
        report = render([('student|x', 1, 'completed', '<script>', 'line\nbreak')])
        self.assertIn('student\\|x', report)
        self.assertIn('&lt;script&gt;', report)
        self.assertIn('line break', report)
