"""Unit tests for the benchmark leaderboard collector (stdlib unittest, no network).

Run: python3 -m unittest discover -s tests/backend -v
"""

import importlib.util
import json
import tempfile
import unittest
import urllib.error
from pathlib import Path
from unittest import mock

COLLECTOR_PATH = (
    Path(__file__).resolve().parents[2]
    / 'src' / 'backend' / 'collectors' / 'leaderboard_collector.py'
)
_spec = importlib.util.spec_from_file_location('leaderboard_collector', COLLECTOR_PATH)
lc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(lc)


def _model(name, score, creator='Lab', nested=True):
    record = {'id': name.lower(), 'name': name, 'model_creator': {'name': creator}}
    if nested:
        record['evaluations'] = {'artificial_analysis_intelligence_index': score}
    else:
        record['artificial_analysis_intelligence_index'] = score
    return record


def _page(models, page, total_pages):
    return {
        'tier': 'free',
        'pagination': {'page': page, 'page_size': 200, 'total_pages': total_pages,
                       'has_more': page < total_pages},
        'data': models,
    }


class FetchModelsTest(unittest.TestCase):
    def test_follows_pagination_and_combines_pages(self):
        pages = {
            lc.DEFAULT_MODELS_URL: _page([_model('Model A', 50)], 1, 2),
            lc.DEFAULT_MODELS_URL + '?page=2': _page([_model('Model B', 60)], 2, 2),
        }
        calls = []

        def fake_fetch(url, key):
            calls.append(url)
            return pages[url]

        models = lc.fetch_models('k', fetch=fake_fetch)
        self.assertEqual([m['name'] for m in models], ['Model A', 'Model B'])
        self.assertEqual(calls, [lc.DEFAULT_MODELS_URL, lc.DEFAULT_MODELS_URL + '?page=2'])

    def test_first_page_http_error_returns_none(self):
        def gone(url, key):
            raise urllib.error.HTTPError(url, 410, 'Gone', {}, None)

        self.assertIsNone(lc.fetch_models('k', fetch=gone))

    def test_later_page_error_keeps_earlier_pages(self):
        def flaky(url, key):
            if 'page=2' in url:
                raise urllib.error.URLError('timeout')
            return _page([_model('Model A', 50)], 1, 3)

        self.assertEqual(len(lc.fetch_models('k', fetch=flaky)), 1)

    def test_default_url_is_current_free_endpoint(self):
        self.assertTrue(lc.DEFAULT_MODELS_URL.endswith('/api/v2/language/models/free'))


class BuildRowsTest(unittest.TestCase):
    def test_sorts_dedupes_variants_and_caps(self):
        models = [
            _model('Old Model 1', 40),
            _model('New Model X (max)', 66.04, 'Lab X'),
            _model('New Model X (high)', 63),
            _model('New Model Y', 64.5, nested=False),
            _model('Unscored', None),
            _model('Mid 1', 55), _model('Mid 2', 54), _model('Mid 3', 53),
        ]
        rows = lc.build_rows(models)
        self.assertEqual(len(rows), lc.MAX_MODELS)
        self.assertEqual(rows[0], {'label': 'New Model X', 'value': 66.0, 'creator': 'Lab X'})
        self.assertEqual(rows[1]['label'], 'New Model Y')
        self.assertNotIn('Old Model 1', [r['label'] for r in rows])
        values = [r['value'] for r in rows]
        self.assertEqual(values, sorted(values, reverse=True))


class MainTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.out = Path(self.tmp.name) / 'leaderboard.json'
        self.out.write_text('{"models": ["last good snapshot"]}')
        self.patches = [
            mock.patch.object(lc, 'OUTPUT_PATH', self.out),
            mock.patch.dict('os.environ', {'ARTIFICIAL_ANALYSIS_API_KEY': 'k'}),
        ]
        for p in self.patches:
            p.start()

    def tearDown(self):
        for p in self.patches:
            p.stop()
        self.tmp.cleanup()

    def test_fetch_failure_exits_nonzero_and_keeps_snapshot(self):
        with mock.patch.object(lc, 'fetch_models', return_value=None):
            self.assertEqual(lc.main(), 1)
        self.assertIn('last good snapshot', self.out.read_text())

    def test_success_writes_rows_and_source(self):
        with mock.patch.object(lc, 'fetch_models', return_value=[_model('New Model', 70)]):
            self.assertEqual(lc.main(), 0)
        data = json.loads(self.out.read_text())
        self.assertEqual(data['models'][0]['label'], 'New Model')
        self.assertEqual(data['source']['url'], 'https://artificialanalysis.ai/')

    def test_missing_key_is_a_noop(self):
        with mock.patch.dict('os.environ', {}, clear=True):
            self.assertEqual(lc.main(), 0)
        self.assertIn('last good snapshot', self.out.read_text())


if __name__ == '__main__':
    unittest.main()
