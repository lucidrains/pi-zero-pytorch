import { state } from './state.js';
import { jumpToFrame } from './player.js';

const valueChartContainer = document.getElementById('value-chart-container');
const advantageChartContainer = document.getElementById('advantage-chart-container');
const chartTooltip = document.getElementById('chart-tooltip');

const SVG_NS = 'http://www.w3.org/2000/svg';
const MAX_CHART_POINTS = 220;

// Shared plot geometry aligned with `.timeline-track-wrapper` (left 44px, right 12px)
const PLOT_LEFT = 44;
const PLOT_RIGHT = 12;
const PLOT_TOP = 20;
const PLOT_BOTTOM = 10;

// Registry of rendered charts so guides, playheads, and resize stay in lockstep
const chartRegistry = new Map();

export function positionTooltip(clientX, clientY, html) {
    chartTooltip.innerHTML = html;
    chartTooltip.style.display = 'block';

    const pad = 12;
    const rect = chartTooltip.getBoundingClientRect();
    let left = clientX + 14;
    let top = clientY - rect.height - 10;

    if (left + rect.width > window.innerWidth - pad) {
        left = Math.max(pad, clientX - rect.width - 14);
    }
    if (top < pad) {
        top = Math.min(window.innerHeight - rect.height - pad, clientY + 16);
    }

    chartTooltip.style.left = `${Math.round(left)}px`;
    chartTooltip.style.top = `${Math.round(top)}px`;
}

export function hideGlobalTooltip() {
    chartTooltip.style.display = 'none';
}

function hideTooltipAndGuides() {
    hideGlobalTooltip();
    chartRegistry.forEach(entry => {
        if (entry.guide) entry.guide.style.display = 'none';
        if (entry.hoverDot) entry.hoverDot.style.display = 'none';
    });
}

function syncGuides(frameIdx) {
    chartRegistry.forEach(entry => {
        if (!entry.guide || !entry.container.classList.contains('active')) return;
        const clamped = Math.max(0, Math.min(frameIdx, entry.numFrames - 1));
        const x = PLOT_LEFT + ((clamped + 0.5) / entry.numFrames) * entry.plotWidth;
        entry.guide.setAttribute('x1', x);
        entry.guide.setAttribute('x2', x);
        entry.guide.style.display = 'block';

        const pt = entry.points[clamped];
        if (entry.hoverDot && pt) {
            entry.hoverDot.setAttribute('cx', pt.x);
            entry.hoverDot.setAttribute('cy', pt.y);
            entry.hoverDot.style.display = 'block';
        } else if (entry.hoverDot) {
            entry.hoverDot.style.display = 'none';
        }
    });
}

function themeVar(name, fallback) {
    const val = getComputedStyle(document.documentElement).getPropertyValue(name).trim();
    return val || fallback;
}

function updateLiveReadout(entry, frameIdx) {
    if (!entry.liveValueEl) return;
    const clamped = Math.max(0, Math.min(frameIdx, entry.numFrames - 1));
    const pt = entry.points[clamped];
    if (pt) {
        const sign = (entry.type === 'advantage' && pt.value > 0) ? '+' : '';
        entry.liveValueEl.textContent = `${sign}${pt.value.toFixed(3)}`;
    } else {
        entry.liveValueEl.textContent = '—';
    }
}

export function updateChartPlayheads(frameIdx) {
    chartRegistry.forEach(entry => {
        if (!entry.playhead || !entry.container.classList.contains('active')) return;
        const clamped = Math.max(0, Math.min(frameIdx, entry.numFrames - 1));
        const x = PLOT_LEFT + ((clamped + 0.5) / entry.numFrames) * entry.plotWidth;
        entry.playhead.setAttribute('x1', x);
        entry.playhead.setAttribute('x2', x);
        updateLiveReadout(entry, clamped);
    });
}

function svgEl(tag, attrs = {}) {
    const el = document.createElementNS(SVG_NS, tag);
    for (const [k, v] of Object.entries(attrs)) {
        el.setAttribute(k, String(v));
    }
    return el;
}

function formatTick(v, range) {
    if (range < 0.01) return v.toFixed(4);
    if (range < 0.1) return v.toFixed(3);
    if (Math.abs(v) >= 100) return v.toFixed(0);
    if (Math.abs(v) >= 10) return v.toFixed(1);
    return v.toFixed(2);
}

function envelopeIndices(points) {
    if (points.length <= MAX_CHART_POINTS) return null;
    const renderSet = new Set();
    const bucket = points.length / MAX_CHART_POINTS;
    for (let b = 0; b < MAX_CHART_POINTS; b++) {
        const from = Math.floor(b * bucket);
        const to = Math.min(points.length, Math.floor((b + 1) * bucket));
        let minI = -1;
        let maxI = -1;
        for (let i = from; i < to; i++) {
            const p = points[i];
            if (!p) continue;
            if (minI === -1 || p.value < points[minI].value) minI = i;
            if (maxI === -1 || p.value > points[maxI].value) maxI = i;
        }
        if (minI !== -1) renderSet.add(minI);
        if (maxI !== -1 && maxI !== minI) renderSet.add(maxI);
    }
    for (let i = points.length - 1; i >= 0; i--) {
        if (points[i]) {
            renderSet.add(i);
            break;
        }
    }
    return renderSet;
}

export function renderChart(container, data, title, type, totalLength) {
    const validData = (data || []).filter(v => v !== null && !Number.isNaN(v));
    if (validData.length === 0) {
        container.innerHTML = '';
        container.classList.remove('active');
        container.style.display = 'none';
        chartRegistry.delete(type);
        return;
    }

    container.classList.add('active');
    container.style.display = 'block';
    container.innerHTML = `<div class="chart-title">${title}</div><div class="chart-live-value"></div>`;
    const liveValueEl = container.querySelector('.chart-live-value');

    let min = Math.min(...validData);
    let max = Math.max(...validData);
    if (Math.abs(max - min) < 1e-6) {
        min -= 0.05;
        max += 0.05;
    }
    const range = max - min;

    const width = Math.max(200, container.clientWidth || 720);
    const height = container.clientHeight || 82;
    const plotWidth = Math.max(60, width - PLOT_LEFT - PLOT_RIGHT);
    const plotHeight = Math.max(24, height - PLOT_TOP - PLOT_BOTTOM);
    const numFrames = Math.max(1, (totalLength && totalLength > 0) ? totalLength : data.length);

    const yFor = (v) => PLOT_TOP + (1 - (v - min) / range) * plotHeight;
    const xFor = (i) => PLOT_LEFT + ((i + 0.5) / numFrames) * plotWidth;

    const points = data.map((v, i) => {
        if (v === null || Number.isNaN(v)) return null;
        return { x: xFor(i), y: yFor(v), value: v, index: i };
    });

    const svg = svgEl('svg', {
        class: 'chart-svg',
        viewBox: `0 0 ${width} ${height}`,
        preserveAspectRatio: 'none',
    });

    // Subtle Y-axis border and bottom baseline
    svg.appendChild(svgEl('line', {
        class: 'chart-axis',
        x1: PLOT_LEFT,
        y1: height - PLOT_BOTTOM,
        x2: width - PLOT_RIGHT,
        y2: height - PLOT_BOTTOM,
    }));
    svg.appendChild(svgEl('line', {
        class: 'chart-axis',
        x1: PLOT_LEFT,
        y1: PLOT_TOP - 4,
        x2: PLOT_LEFT,
        y2: height - PLOT_BOTTOM,
    }));

    // Y-axis ticks (max, min)
    const maxTick = svgEl('text', {
        class: 'chart-tick-label',
        x: PLOT_LEFT - 5,
        y: PLOT_TOP + 3,
        'text-anchor': 'end',
    });
    maxTick.textContent = formatTick(max, range);
    svg.appendChild(maxTick);

    const minTick = svgEl('text', {
        class: 'chart-tick-label',
        x: PLOT_LEFT - 5,
        y: height - PLOT_BOTTOM,
        'text-anchor': 'end',
    });
    minTick.textContent = formatTick(min, range);
    svg.appendChild(minTick);

    // Subtle midpoint horizontal gridline for scannability
    const midY = PLOT_TOP + plotHeight * 0.5;
    svg.appendChild(svgEl('line', {
        class: 'chart-mid-grid',
        x1: PLOT_LEFT,
        y1: midY,
        x2: width - PLOT_RIGHT,
        y2: midY,
    }));

    // Zero reference line when 0 is within range
    if (min < 0 && max > 0) {
        const zeroY = yFor(0);
        svg.appendChild(svgEl('line', {
            class: 'chart-zero-line',
            x1: PLOT_LEFT,
            y1: zeroY,
            x2: width - PLOT_RIGHT,
            y2: zeroY,
        }));
    }

    const renderSet = envelopeIndices(points);
    const segments = [];
    let currentSegment = [];
    points.forEach((p, i) => {
        if (p && (!renderSet || renderSet.has(i))) {
            currentSegment.push(p);
        } else if (currentSegment.length > 0) {
            segments.push(currentSegment);
            currentSegment = [];
        }
    });
    if (currentSegment.length > 0) segments.push(currentSegment);

    const color = type === 'value'
        ? themeVar('--blue', '#2563eb')
        : type === 'advantage'
            ? themeVar('--red', '#dc2626')
            : themeVar('--teal', '#0d9488');
    const pointStroke = themeVar('--surface', '#ffffff');
    const baselineY = height - PLOT_BOTTOM;

    segments.forEach(seg => {
        if (seg.length === 0) return;
        const pointsStr = seg.map(p => `${p.x.toFixed(2)},${p.y.toFixed(2)}`).join(' ');

        if (seg.length > 1) {
            const first = seg[0];
            const last = seg[seg.length - 1];
            svg.appendChild(svgEl('polyline', {
                class: `chart-area-${type}`,
                points: `${first.x.toFixed(2)},${baselineY} ${pointsStr} ${last.x.toFixed(2)},${baselineY}`,
            }));
            svg.appendChild(svgEl('polyline', {
                class: `chart-line-${type}`,
                points: pointsStr,
            }));
            // Crisp data markers when point density allows
            const stride = seg.length <= 45 ? 1 : Math.ceil(seg.length / 32);
            for (let k = 0; k < seg.length; k += stride) {
                const p = seg[k];
                svg.appendChild(svgEl('circle', {
                    class: `chart-point-${type}`,
                    cx: p.x.toFixed(2),
                    cy: p.y.toFixed(2),
                    r: seg.length <= 45 ? 2.1 : 1.7,
                    fill: color,
                    stroke: pointStroke,
                    'stroke-width': 0.75,
                }));
            }
        } else {
            svg.appendChild(svgEl('circle', {
                class: `chart-point-${type}`,
                cx: seg[0].x.toFixed(2),
                cy: seg[0].y.toFixed(2),
                r: 3,
                fill: color,
                stroke: pointStroke,
                'stroke-width': 1,
            }));
        }
    });

    // Current playhead indicator
    const playheadX = xFor(Math.max(0, Math.min(state.currentTimestep, numFrames - 1)));
    const playhead = svgEl('line', {
        class: 'chart-playhead',
        x1: playheadX,
        y1: PLOT_TOP - 4,
        x2: playheadX,
        y2: baselineY,
    });
    svg.appendChild(playhead);

    // Interactive hover guide and active dot
    const guide = svgEl('line', {
        id: `${type}-guide`,
        class: 'chart-guide',
        x1: PLOT_LEFT,
        y1: PLOT_TOP - 4,
        x2: PLOT_LEFT,
        y2: baselineY,
    });
    svg.appendChild(guide);

    const hoverDot = svgEl('circle', {
        class: 'chart-hover-dot',
        cx: PLOT_LEFT,
        cy: PLOT_TOP,
        r: 3.5,
        fill: color,
        stroke: pointStroke,
        'stroke-width': 1.5,
    });
    svg.appendChild(hoverDot);

    container.appendChild(svg);

    const entry = {
        container,
        data,
        title,
        type,
        totalLength,
        points,
        plotWidth,
        numFrames,
        guide,
        playhead,
        hoverDot,
        liveValueEl,
    };
    chartRegistry.set(type, entry);
    updateLiveReadout(entry, state.currentTimestep);

    const frameAtEvent = (e) => {
        const rect = svg.getBoundingClientRect();
        if (rect.width <= 0) return 0;
        const scaleX = width / rect.width;
        const svgX = (e.clientX - rect.left) * scaleX;
        const frac = (svgX - PLOT_LEFT) / plotWidth;
        const clampedFrac = Math.max(0, Math.min(0.999999, frac));
        return Math.min(numFrames - 1, Math.floor(clampedFrac * numFrames));
    };

    let dragging = false;

    const handleHover = (e) => {
        const frameIdx = frameAtEvent(e);
        if (frameIdx >= 0 && frameIdx < points.length) {
            const p = points[frameIdx];
            syncGuides(frameIdx);
            if (p) {
                positionTooltip(
                    e.clientX,
                    e.clientY,
                    `<strong>T=${frameIdx}</strong><br>${title}: ${p.value.toFixed(4)}`,
                );
            } else {
                hideGlobalTooltip();
            }
        }
    };

    svg.addEventListener('pointerdown', (e) => {
        dragging = true;
        svg.setPointerCapture?.(e.pointerId);
        const frameIdx = frameAtEvent(e);
        jumpToFrame(frameIdx);
        handleHover(e);
    });

    svg.addEventListener('pointermove', (e) => {
        handleHover(e);
        if (dragging) {
            jumpToFrame(frameAtEvent(e));
        }
    });

    svg.addEventListener('pointerup', (e) => {
        dragging = false;
        svg.releasePointerCapture?.(e.pointerId);
    });

    svg.addEventListener('pointerleave', () => {
        if (!dragging) hideTooltipAndGuides();
    });
}

export function renderCharts(filename) {
    if (!state.activeVideo || state.activeVideo.filename !== filename) return;
    const info = state.labels[filename];
    if (!info) return;

    renderChart(valueChartContainer, info.value, 'Value', 'value', state.activeVideo.frames);
    renderChart(advantageChartContainer, info.advantages, 'Advantage', 'advantage', state.activeVideo.frames);
}

export function rerenderVisibleCharts() {
    const entries = Array.from(chartRegistry.values());
    entries.forEach(entry => {
        if (entry.container && entry.container.clientWidth > 0) {
            renderChart(entry.container, entry.data, entry.title, entry.type, entry.totalLength);
        }
    });
}

// Automatically re-render all visible charts when panel width changes
let resizeTimer = null;
export function initChartResizeObserver() {
    const panel = document.querySelector('.telemetry-panel');
    if (!panel || typeof ResizeObserver === 'undefined') return;
    const observer = new ResizeObserver(() => {
        clearTimeout(resizeTimer);
        resizeTimer = setTimeout(() => {
            rerenderVisibleCharts();
        }, 60);
    });
    observer.observe(panel);
}
