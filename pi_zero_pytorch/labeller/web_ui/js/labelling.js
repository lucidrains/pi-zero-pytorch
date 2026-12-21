import { state, activeLabel } from './state.js';
import { apiFetch, postJson, showSuccess, showInfo } from './api.js';
import { renderAll, renderTimeline, updateHeaderStatus, renderAdvantageHistogram } from './render.js';
import { renderCharts } from './charts.js';
import { playVideo } from './player.js';
import { writePref } from './prefs.js';

const penaltyInput = document.getElementById('fail-penalty-input');
const penaltySlider = document.getElementById('fail-penalty-slider');
const calcReturnsBtn = document.getElementById('calc-returns-btn');
const calcValueBtn = document.getElementById('calc-value-btn');
const calcAdvBtn = document.getElementById('calc-advantage-btn');
const calcQuantilesBtn = document.getElementById('calc-quantiles-btn');
const runAllBtn = document.getElementById('run-all-pipeline-btn');
const statsResult = document.getElementById('stats-result');
const advModeSelect = document.getElementById('adv-mode-select');
const advLookaheadInput = document.getElementById('adv-lookahead-input');
const lookaheadRow = document.getElementById('lookahead-param-row');
const gaeGammaInput = document.getElementById('gae-gamma-input');
const gaeLamInput = document.getElementById('gae-lam-input');
const invalidateBtn = document.getElementById('invalidate-btn');
const invalidateCutoffInput = document.getElementById('invalidate-cutoff-input');
const instructionInput = document.getElementById('episode-instruction-input');
const autoAdvanceToggle = document.getElementById('auto-advance-toggle');
const segStartBtn = document.getElementById('seg-start-btn');
const segEndBtn = document.getElementById('seg-end-btn');
const segStartLabel = document.getElementById('seg-start-label');
const clearInterveneBtn = document.getElementById('clear-intervene-btn');
const undoBtn = document.getElementById('undo-btn');
const redoBtn = document.getElementById('redo-btn');

export async function refreshLabels() {
    const [labels, videos] = await Promise.all([
        apiFetch('/api/labels'),
        apiFetch('/api/videos').catch(() => state.videos),
    ]);
    state.labels = labels;
    if (Array.isArray(videos) && videos.length === state.videos.length) {
        state.videos = videos;
    }
}

export function applyDefaultPenalty(penalty) {
    if (typeof penalty !== 'number' || Number.isNaN(penalty)) return;
    penaltyInput.value = String(penalty);
    if (penaltySlider) penaltySlider.value = String(penalty);
}

export function selectNextUnlabelled() {
    if (!state.videos.length) return false;
    const curIdx = state.activeVideo
        ? state.videos.findIndex(v => v.filename === state.activeVideo.filename)
        : -1;
    for (let offset = 1; offset <= state.videos.length; offset++) {
        const candidate = state.videos[(curIdx + offset) % state.videos.length];
        const lbl = state.labels[candidate.filename];
        if (!lbl || lbl.task_completed === -1) {
            playVideo(candidate);
            return true;
        }
    }
    showInfo('All episodes are labelled!');
    return false;
}

export async function labelFrame(filename, timestep, success, btn = null) {
    const penalty = parseFloat(penaltyInput.value);
    const data = await postJson('/api/label', {
        filename,
        timestep,
        success,
        penalty: Number.isFinite(penalty) ? penalty : -10.0,
    }, btn);
    if (data.status === 'ok') {
        state.canUndo = true;
        await refreshLabels();
        renderAll();
        if (state.autoAdvance) {
            selectNextUnlabelled();
        }
    }
}

export async function labelIntervention(filename, timestep, btn = null, startTimestep = null) {
    const payload = { filename, timestep };
    if (startTimestep !== null && startTimestep !== undefined) {
        payload.start_timestep = startTimestep;
    }
    const data = await postJson('/api/label/intervention', payload, btn);
    if (data.status === 'ok') {
        state.canUndo = true;
        state.segmentStart = null;
        if (segStartLabel) segStartLabel.textContent = '';
        await refreshLabels();
        renderAll();
    }
}

export function markSegmentStart() {
    if (!state.activeVideo) return;
    state.segmentStart = state.currentTimestep;
    if (segStartLabel) segStartLabel.textContent = `T=${state.segmentStart}`;
    showInfo(`Expert segment start set to T=${state.segmentStart}. Scrub to end and press ]`);
}

export async function markSegmentEnd(btn = null) {
    if (!state.activeVideo) return;
    const start = state.segmentStart !== null ? state.segmentStart : 0;
    const end = state.currentTimestep;
    const lo = Math.min(start, end);
    const hi = Math.max(start, end);
    const data = await postJson('/api/label/intervention/segment', {
        filename: state.activeVideo.filename,
        start_timestep: lo,
        end_timestep: hi,
        value: true,
    }, btn || segEndBtn);
    if (data.status === 'ok') {
        state.canUndo = true;
        state.segmentStart = null;
        if (segStartLabel) segStartLabel.textContent = '';
        await refreshLabels();
        renderAll();
        showSuccess(`Marked expert segment T=${lo}..${hi}`);
    }
}

export async function clearActiveIntervention(btn = null) {
    if (!state.activeVideo) return;
    const data = await postJson('/api/label/intervention/clear', {
        filename: state.activeVideo.filename,
    }, btn || clearInterveneBtn);
    if (data.status === 'ok') {
        state.canUndo = true;
        await refreshLabels();
        renderAll();
        showSuccess('Cleared expert intervention segments');
    }
}

export async function undoLastAction(btn = null) {
    if (!state.canUndo) return;
    try {
        const data = await postJson('/api/label/undo', {}, btn || undoBtn);
        if (data.status === 'ok') {
            state.canUndo = Boolean(data.can_undo);
            state.canRedo = Boolean(data.can_redo);
            await refreshLabels();
            renderAll();
            showInfo(`Undid last change on ${data.filename || 'episode'}`);
        }
    } catch {
        // Toast handled by apiFetch
    }
}

export async function redoLastAction(btn = null) {
    if (!state.canRedo) return;
    try {
        const data = await postJson('/api/label/redo', {}, btn || redoBtn);
        if (data.status === 'ok') {
            state.canUndo = Boolean(data.can_undo);
            state.canRedo = Boolean(data.can_redo);
            await refreshLabels();
            renderAll();
            showInfo(`Redid change on ${data.filename || 'episode'}`);
        }
    } catch {
        // Toast handled by apiFetch
    }
}

export async function resetActiveEpisode(btn = null) {
    if (!state.activeVideo) return;
    const data = await postJson('/api/label/reset', { filename: state.activeVideo.filename }, btn || document.getElementById('reset-btn'));
    if (data.status === 'ok') {
        state.canUndo = true;
        state.segmentStart = null;
        if (segStartLabel) segStartLabel.textContent = '';
        await refreshLabels();
        renderAll();
        showSuccess(`Reset labels for ${state.activeVideo.filename}`);
    }
}

export async function assignTask(taskId, btn = null) {
    if (!state.activeVideo) return;
    const data = await postJson('/api/episode/task', {
        filename: state.activeVideo.filename,
        task_id: taskId,
    }, btn);
    if (data.status === 'ok') {
        state.canUndo = true;
        await refreshLabels();
        const label = activeLabel();
        if (label && label.marked_timestep !== -1) {
            await calculateReturns(state.activeVideo.filename);
        } else {
            renderAll();
        }
    }
}

export async function calculateReturns(filename, btn = null) {
    const data = await postJson('/api/returns/calculate', { filename }, btn || calcReturnsBtn);
    if (data.status === 'ok') {
        await refreshLabels();
        renderAll();
    }
}

function getAdvantageParams() {
    const mode = advModeSelect ? advModeSelect.value : 'gae';
    const lookahead = advLookaheadInput ? parseInt(advLookaheadInput.value, 10) : 50;
    const gamma = parseFloat(gaeGammaInput.value);
    const lam = parseFloat(gaeLamInput.value);
    return {
        mode,
        lookahead: Number.isFinite(lookahead) ? lookahead : 50,
        gamma: Number.isFinite(gamma) ? gamma : 0.99,
        lam: Number.isFinite(lam) ? lam : 0.95,
    };
}

async function calculateValue(filename) {
    const data = await postJson('/api/episode/value/calculate', { filename }, calcValueBtn);
    if (data.status === 'ok') {
        await refreshLabels();
        renderAll();
        if (state.activeVideo && state.activeVideo.filename === filename) {
            calcAdvBtn.disabled = false;
        }
    }
}

async function calculateAdvantage(filename) {
    const params = getAdvantageParams();
    const data = await postJson('/api/episode/advantage/calculate', {
        filename,
        ...params,
    }, calcAdvBtn);
    if (data.status === 'ok') {
        await refreshLabels();
        renderAll();
    }
}

async function runFullPipelineAll() {
    const params = getAdvantageParams();
    try {
        const data = await postJson('/api/pipeline/run_all', params, runAllBtn);
        if (data.status === 'ok') {
            state.advantageStats = data.stats || null;
            await refreshLabels();
            renderAll();
            if (data.stats) renderAdvantageHistogram(data.stats);
            statsResult.textContent = `${data.episodes_processed} eps · ${data.quantile_count} pts`;
            statsResult.classList.remove('hidden-element');
            showSuccess(`Pipeline complete across ${data.episodes_processed} episode(s)`);
        }
    } catch {
        // Error toast handled by apiFetch
    }
}

function setupSync(input, slider) {
    if (!input || !slider) return;
    input.oninput = () => { slider.value = input.value; };
    slider.oninput = () => { input.value = slider.value; };
}

function updateAdvModeVisibility() {
    if (!advModeSelect || !lookaheadRow) return;
    lookaheadRow.classList.toggle('hidden-element', advModeSelect.value !== 'nstep');
}

export function initLabelling() {
    calcValueBtn.disabled = false;

    setupSync(penaltyInput, penaltySlider);
    setupSync(gaeGammaInput, document.getElementById('gae-gamma-slider'));
    setupSync(gaeLamInput, document.getElementById('gae-lam-slider'));
    setupSync(invalidateCutoffInput, document.getElementById('invalidate-cutoff-slider'));

    if (advModeSelect) {
        advModeSelect.onchange = updateAdvModeVisibility;
        updateAdvModeVisibility();
    }

    if (autoAdvanceToggle) {
        autoAdvanceToggle.onchange = () => {
            state.autoAdvance = Boolean(autoAdvanceToggle.checked);
            writePref('autoAdvance', state.autoAdvance);
        };
    }

    if (instructionInput) {
        const saveInstruction = async () => {
            if (!state.activeVideo) return;
            const text = instructionInput.value.trim();
            const current = (activeLabel()?.instruction || '').trim();
            if (text === current) return;
            try {
                const res = await postJson('/api/episode/instruction', {
                    filename: state.activeVideo.filename,
                    instruction: text,
                });
                if (res.status === 'ok') {
                    await refreshLabels();
                    showSuccess('Saved episode instruction');
                }
            } catch {
                // Toast shown
            }
        };
        instructionInput.addEventListener('keydown', (e) => {
            if (e.key === 'Enter') {
                e.preventDefault();
                instructionInput.blur();
            }
        });
        instructionInput.addEventListener('blur', saveInstruction);
    }

    document.getElementById('reset-btn').onclick = () => resetActiveEpisode();
    if (undoBtn) undoBtn.onclick = () => undoLastAction(undoBtn);
    if (redoBtn) redoBtn.onclick = () => redoLastAction(redoBtn);
    if (segStartBtn) segStartBtn.onclick = () => markSegmentStart();
    if (segEndBtn) segEndBtn.onclick = () => markSegmentEnd(segEndBtn);
    if (clearInterveneBtn) clearInterveneBtn.onclick = () => clearActiveIntervention(clearInterveneBtn);

    const nextUnlabelledBtn = document.getElementById('next-unlabelled-btn');
    if (nextUnlabelledBtn) nextUnlabelledBtn.onclick = () => selectNextUnlabelled();

    const quickSuccessBtn = document.getElementById('quick-success-btn');
    const quickFailBtn = document.getElementById('quick-fail-btn');
    const quickInterveneBtn = document.getElementById('quick-intervene-btn');

    if (quickSuccessBtn) {
        quickSuccessBtn.onclick = () => {
            if (state.activeVideo) labelFrame(state.activeVideo.filename, state.currentTimestep, true, quickSuccessBtn);
        };
    }
    if (quickFailBtn) {
        quickFailBtn.onclick = () => {
            if (state.activeVideo) labelFrame(state.activeVideo.filename, state.currentTimestep, false, quickFailBtn);
        };
    }
    if (quickInterveneBtn) {
        quickInterveneBtn.onclick = () => {
            if (state.activeVideo) labelIntervention(state.activeVideo.filename, state.currentTimestep, quickInterveneBtn);
        };
    }

    calcReturnsBtn.onclick = () => {
        if (state.activeVideo) calculateReturns(state.activeVideo.filename);
    };
    calcValueBtn.onclick = () => {
        if (state.activeVideo) calculateValue(state.activeVideo.filename);
    };
    calcAdvBtn.onclick = () => {
        if (state.activeVideo) calculateAdvantage(state.activeVideo.filename);
    };
    if (runAllBtn) {
        runAllBtn.onclick = () => runFullPipelineAll();
    }

    calcQuantilesBtn.onclick = async () => {
        try {
            const data = await postJson('/api/advantage/quantiles', {}, calcQuantilesBtn);
            if (data.status === 'ok') {
                state.advantageStats = data.stats || null;
                await refreshLabels();
                renderAll();
                if (data.stats) renderAdvantageHistogram(data.stats);
                statsResult.textContent = `Quantiles (${data.count} pts)`;
                statsResult.classList.remove('hidden-element');
                showSuccess(`Computed per-task advantage quantiles (${data.count} timesteps)`);
            }
        } catch {
            // Error toast handled by apiFetch
        }
    };

    invalidateBtn.onclick = async () => {
        if (!state.activeVideo) return;
        const cutoff = parseFloat(invalidateCutoffInput.value);
        try {
            const data = await postJson('/api/episode/invalidate', {
                filename: state.activeVideo.filename,
                cutoff: Number.isFinite(cutoff) ? cutoff : 0.0,
            }, invalidateBtn);
            if (data.status === 'ok') {
                state.canUndo = true;
                await refreshLabels();
                updateHeaderStatus(state.activeVideo.filename);
                renderTimeline(state.activeVideo.frames, state.activeVideo.filename);
                renderCharts(state.activeVideo.filename);
                showSuccess(data.invalidated ? 'Episode marked as invalidated' : 'No timesteps fell below cutoff');
            }
        } catch {
            // Error toast handled by apiFetch
        }
    };

    document.getElementById('export-btn').onclick = () => {
        const a = document.createElement('a');
        a.href = '/api/export';
        a.download = 'labels_export.zip';
        document.body.appendChild(a);
        a.click();
        a.remove();
    };
}
