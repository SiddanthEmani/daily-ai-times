#!/usr/bin/env python3
"""
Leaderboard Collector - Fetches the AI-model benchmark leaderboard from the
Artificial Analysis official API and writes src/frontend/api/leaderboard.json,
which powers the "Benchmark Leaderboard" chart in the frontend sidebar.

Standalone (stdlib-only) so it can run in a lightweight, isolated workflow
without installing the full news-pipeline dependency set - mirrors the design
of ticker_collector.py. Runs on a daily schedule (the leaderboard changes
slowly) and stays well within the Artificial Analysis free-tier limits.

Requires the ARTIFICIAL_ANALYSIS_API_KEY environment variable (a free key from
https://artificialanalysis.ai/api). When unset the collector no-ops and the
frontend chart falls back to its static built-in figures.

Failure policy: if the key is set but the fetch or parse fails, the existing
leaderboard.json (the last good snapshot) is left untouched AND the process
exits non-zero, so the scheduled workflow run goes red instead of silently
serving stale data. (The old /api/v2/data/llms/models path started answering
410 Gone and the job kept "succeeding" for weeks.)
"""

import json
import logging
import os
import re
import sys
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
logger = logging.getLogger(__name__)

# Official Artificial Analysis Data API - free-tier list of language models
# with their evaluations. Authenticated via the x-api-key header and paginated
# (?page=N, 1-indexed). Override with ARTIFICIAL_ANALYSIS_MODELS_URL if the
# path moves again (e.g. to the Pro /api/v2/language/models list).
DEFAULT_MODELS_URL = 'https://artificialanalysis.ai/api/v2/language/models/free'
SOURCE_LABEL = 'Artificial Analysis'
SOURCE_URL = 'https://artificialanalysis.ai/'
MAX_PAGES = 25  # Safety cap on pagination; the free list is a handful of pages.

# Candidate keys for the score that powers the chart, tried in order. The
# Artificial Analysis Intelligence Index is the headline composite score; the
# extra spellings guard against minor schema drift so a rename doesn't silently
# blank the chart. Swap this list (and CHART_CHIP / CHART_METRIC below) to power
# the chart off a different metric.
METRIC_KEYS = (
    'artificial_analysis_intelligence_index',
    'artificialAnalysisIntelligenceIndex',
    'intelligence_index',
)
CHART_METRIC = 'Artificial Analysis Intelligence Index'
CHART_CHIP = 'INTELLIGENCE INDEX'

# Keys the score may live under directly on the model or nested in a block.
EVALUATION_CONTAINER_KEYS = ('evaluations', 'evaluation', 'benchmarks')
NAME_KEYS = ('name', 'model_name', 'label')
CREATOR_KEYS = ('model_creator', 'creator', 'organization', 'provider')

MAX_MODELS = 5  # Compact sidebar chart - top N models by score.
REQUEST_TIMEOUT_SECONDS = 15
USER_AGENT = (
    'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 '
    '(KHTML, like Gecko) Chrome/120.0 Safari/537.36'
)

OUTPUT_PATH = (
    Path(__file__).resolve().parents[3]
    / 'src' / 'frontend' / 'api' / 'leaderboard.json'
)


def _first(mapping: dict, keys) -> object:
    """Return the first present, non-None value among candidate keys."""
    for key in keys:
        if isinstance(mapping, dict) and mapping.get(key) is not None:
            return mapping[key]
    return None


def _extract_score(model: dict) -> float | None:
    """Pull the intelligence-index score from a model record, tolerating
    whether it sits directly on the model or nested in an evaluations block."""
    raw = _first(model, METRIC_KEYS)
    if raw is None:
        for container_key in EVALUATION_CONTAINER_KEYS:
            container = model.get(container_key)
            if isinstance(container, dict):
                raw = _first(container, METRIC_KEYS)
                if raw is not None:
                    break
    if raw is None:
        return None
    try:
        return round(float(raw), 1)
    except (TypeError, ValueError):
        return None


def _base_label(name: str) -> str:
    """Strip trailing parenthetical qualifiers so model variants collapse to a
    single readable name, e.g. 'GPT-5.6 Sol (max)' -> 'GPT-5.6 Sol' and
    'Claude Fable 5 (Adaptive Reasoning, Max Effort)' -> 'Claude Fable 5'.
    Falls back to the original name if stripping would empty it."""
    trimmed = name.strip()
    while trimmed.endswith(')'):
        stripped = re.sub(r'\s*\([^()]*\)\s*$', '', trimmed).strip()
        if not stripped or stripped == trimmed:
            break
        trimmed = stripped
    return trimmed or name.strip()


def _extract_creator(model: dict) -> str | None:
    creator = _first(model, CREATOR_KEYS)
    if isinstance(creator, dict):
        creator = _first(creator, NAME_KEYS)
    return creator if isinstance(creator, str) and creator.strip() else None


def _page_url(base_url: str, page: int) -> str:
    separator = '&' if '?' in base_url else '?'
    return f'{base_url}{separator}page={page}'


def _get_json(url: str, api_key: str) -> object:
    request = urllib.request.Request(
        url,
        headers={'x-api-key': api_key, 'User-Agent': USER_AGENT, 'Accept': 'application/json'},
    )
    with urllib.request.urlopen(request, timeout=REQUEST_TIMEOUT_SECONDS) as resp:
        return json.loads(resp.read().decode('utf-8'))


def _models_from_payload(payload: object) -> list | None:
    # The API wraps the list under "data"; accept a bare list defensively.
    if isinstance(payload, dict):
        models = payload.get('data') or payload.get('models') or payload.get('results')
    else:
        models = payload
    return models if isinstance(models, list) else None


def _has_more(payload: object, page: int) -> bool:
    if not isinstance(payload, dict):
        return False
    pagination = payload.get('pagination')
    if not isinstance(pagination, dict):
        return False
    if pagination.get('has_more') is True:
        return True
    total_pages = pagination.get('total_pages')
    return isinstance(total_pages, int) and page < total_pages


def fetch_models(api_key: str, base_url: str = DEFAULT_MODELS_URL, fetch=_get_json) -> list | None:
    """GET every page of the models list from the Artificial Analysis API.
    Returns the combined list of model records, or None if the first page
    fails. A failure on a later page keeps the pages already fetched."""
    models: list = []
    for page in range(1, MAX_PAGES + 1):
        url = base_url if page == 1 else _page_url(base_url, page)
        try:
            payload = fetch(url, api_key)
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as err:
            logger.warning('Failed to fetch leaderboard page %d (%s): %s', page, url, err)
            return models or None

        page_models = _models_from_payload(payload)
        if page_models is None:
            logger.warning('Unexpected leaderboard payload shape on page %d: %s', page, type(payload).__name__)
            return models or None
        models.extend(page_models)

        if not _has_more(payload, page):
            break
    else:
        logger.warning('Stopped after %d pages (MAX_PAGES)', MAX_PAGES)
    return models


def build_rows(models: list) -> list:
    """Transform raw model records into the chart's {label, value, creator}
    rows: labels are shortened to their base model name, near-duplicate
    variants of the same model are collapsed to the highest-scoring one, and
    the result is sorted by score descending and capped at MAX_MODELS."""
    rows = []
    for model in models:
        if not isinstance(model, dict):
            continue
        name = _first(model, NAME_KEYS)
        score = _extract_score(model)
        if not isinstance(name, str) or not name.strip() or score is None:
            continue
        row = {'label': _base_label(name), 'value': score}
        creator = _extract_creator(model)
        if creator:
            row['creator'] = creator
        rows.append(row)

    # Highest score first, then keep only the first (best) row per base label so
    # e.g. GPT-5.6 Sol (max/xhigh/high) collapses to a single distinct entry.
    rows.sort(key=lambda r: r['value'], reverse=True)
    deduped = []
    seen = set()
    for row in rows:
        key = row['label'].lower()
        if key in seen:
            continue
        seen.add(key)
        deduped.append(row)
    return deduped[:MAX_MODELS]


def main() -> int:
    api_key = os.getenv('ARTIFICIAL_ANALYSIS_API_KEY')
    if not api_key:
        logger.warning('ARTIFICIAL_ANALYSIS_API_KEY not set - skipping leaderboard update')
        return 0

    base_url = os.getenv('ARTIFICIAL_ANALYSIS_MODELS_URL') or DEFAULT_MODELS_URL
    models = fetch_models(api_key, base_url)
    if not models:
        logger.error('No leaderboard data fetched - keeping the last good leaderboard.json')
        return 1

    rows = build_rows(models)
    if not rows:
        logger.error('No scored models in leaderboard payload - keeping the last good leaderboard.json')
        return 1

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(json.dumps({
        'generated_at': datetime.now(timezone.utc).isoformat(),
        'metric': CHART_METRIC,
        'chip': CHART_CHIP,
        'source': {'label': SOURCE_LABEL, 'url': SOURCE_URL},
        'models': rows,
    }, indent=2) + '\n')

    logger.info('Wrote %d models (from %d records) to %s', len(rows), len(models), OUTPUT_PATH)
    return 0


if __name__ == '__main__':
    sys.exit(main())
