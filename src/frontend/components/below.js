// Below-the-fold: story cards and sidebar chart boxes.
import { escapeHTML } from '../utils/utils.js';
import { paperImageSVG } from './chrome.js';

// Fallback figures used only when the live leaderboard feed (api/leaderboard.json,
// produced by leaderboard_collector.py) is unavailable.
const BENCHMARKS = [
    { label: 'Claude Opus 5.5', value: 57.6 },
    { label: 'Claude Sonnet 5.5', value: 56 },
    { label: 'Claude Fable 5.1', value: 53.4 },
    { label: 'GPT-6 Astra', value: 52.7 },
    { label: 'Gemini 4 Argon', value: 52.6 },
];

// Fallback figures used only when the live capex feed (api/capex.json, produced
// by capex_collector.py) is unavailable: trailing-12-month capex in $ billions,
// snapshot of SEC filings through mid-2026.
const CAPEX = [
    { label: 'Amazon', value: 173.0 },
    { label: 'Alphabet', value: 132.4 },
    { label: 'Microsoft', value: 115.9 },
    { label: 'Meta', value: 89.3 },
    { label: 'Oracle', value: 75.7 },
];

export function storyCardHTML(story, idx, { focused = false } = {}) {
    const hasMedia = story.type === 'video' || story.type === 'photo';
    const media = hasMedia ? `
        <div class="media-thumb" data-action="open" data-story-id="${escapeHTML(story.id)}">
            ${paperImageSVG(idx + 10, story.type === 'video' ? 'VIDEO STILL' : 'PHOTOGRAPH')}
        </div>
    ` : '';
    const focusStyle = focused ? ' style="outline:2px solid var(--accent);outline-offset:4px"' : '';
    return `
        <article class="story" data-story-id="${escapeHTML(story.id)}"${focusStyle}>
            <div class="story-section">
                <span>${escapeHTML(story.section)}</span>
                <span class="sep"></span>
                <span style="color:var(--ink-soft)">${escapeHTML(story.source || '')}</span>
            </div>
            ${media}
            <h3 class="story-headline">${escapeHTML(story.headline)}</h3>
            <p class="story-summary">${escapeHTML(story.deck)}</p>
            <div class="story-meta">
                <span class="byline">${escapeHTML(story.byline)}</span>
                <span>${escapeHTML(story.time)}</span>
            </div>
        </article>
    `;
}

// Vertical column chart. Labels sit under each column, rotated 45° when the
// box is narrow (sidebar, phones) and wrapped flat when there's room. The
// rotated labels hang down-left from their column's centre, so the chart
// reserves height for the longest label and left padding for the first one
// (both in `ch` of the monospace label font).
function barChartHTML(title, chip, rows, source = null) {
    const max = Math.max(...rows.map(r => r.value), 1);
    const maxLen = Math.max(...rows.map(r => String(r.label).length), 1);
    const firstLen = rows.length ? String(rows[0].label).length : 0;
    const cols = rows.map((r, i) => `
        <div class="col">
            <span class="col-value">${r.value}</span>
            <div class="col-track">
                <div class="col-fill${i === 0 ? ' lead' : ''}" style="height:${(r.value / max * 100)}%"></div>
            </div>
            <span class="col-label" title="${escapeHTML(r.label)}"><span>${escapeHTML(r.label)}</span></span>
        </div>
    `).join('');
    return `
        <aside class="box chart-box">
            <div class="box-title"><span>${escapeHTML(title)}</span><span class="chip">${escapeHTML(chip)}</span></div>
            <div class="col-chart-wrap">
                <div class="col-chart" style="--n:${rows.length};--max-len:${maxLen};--first-len:${firstLen}">${cols}</div>
            </div>${sourceHTML(source)}
        </aside>
    `;
}

// Attribution line under a chart; only http(s) links are rendered.
function sourceHTML(source) {
    if (!source || !source.label || !/^https?:\/\//i.test(source.url || '')) return '';
    return `
            <div class="chart-source">Source: <a href="${escapeHTML(source.url)}" target="_blank" rel="noopener">${escapeHTML(source.label)}</a></div>`;
}

export function benchmarksChartHTML(rows, chip, source = null) {
    const live = Array.isArray(rows) && rows.length;
    const data = live ? rows : BENCHMARKS;
    return barChartHTML('Benchmark Leaderboard', chip || 'INTELLIGENCE INDEX', data, live ? source : null);
}

// rows come from the live capex feed (app.js loadCapex → api/capex.json); any
// failure falls back to the static CAPEX figures above. Estimated entries
// (curated, non-SEC rows) get a trailing "*" and the chip
// notes what it means.
export function capexChartHTML(rows, chip) {
    const data = Array.isArray(rows) && rows.length ? rows : CAPEX;
    const marked = data.map(r => (r.estimated ? { ...r, label: `${r.label} *` } : r));
    const hasEstimate = data.some(r => r.estimated);
    let chipText = chip || '$B / YR';
    if (hasEstimate && !/EST/i.test(chipText)) chipText += ' · * EST.';
    return barChartHTML('AI Data Center Buildout', chipText, marked);
}
