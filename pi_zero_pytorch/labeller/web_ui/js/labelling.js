import { state, activeLabel } from './state.js';
import { apiFetch, postJson, showSuccess } from './api.js';
import { renderAll, renderTimeline, updateHeaderStatus } from './render.js';
import { renderCharts } from './charts.js';

const penaltyInput = document.getElementById('fail-penalty-input');
const penaltySlider = document.getElementById('fail-penalty-slider');
const calcReturnsBtn = document.getElementById('calc-returns-btn');
const calcValueBtn = document.getElementById('calc-value-btn');
const calcAdvBtn = document.getElementById('calc-advantage-btn');
const calcQuantilesBtn = document.getElementById('calc-quantiles-btn');
const statsResult = document.getElementById('stats-result');
const gaeGammaInput = document.getElementById('gae-gamma-input');
const gaeLamInput = document.getElementById('gae-lam-input');
const invalidateBtn = document.getElementById('invalidate-btn');
const invalidateCutoffInput = document.getElementById('invalidate-cutoff-input');

export async function refreshLabels() {
    state.labels = await apiFetch('/api/labels');
}

export function applyDefaultPenalty(penalty) {
    if (typeof penalty !== 'number' || Number.isNaN(penalty)) return;
    penaltyInput.value = String(penalty);
    if (penaltySlider) penaltySlider.value = String(penalty);
}

export async function labelFrame(filename, timestep, success, btn = null) {
    const penalty = parseFloat(penaltyInput.value);
    const data = await postJson('/api/label', {
        filename,
        timestep,
        success,
        penalty: Number.isFinite(penalty) ? penalty : -50.0,
    }, btn);
    if (data.status === 'ok') {
        await refreshLabels();
        renderAll();
    }
}

export async function labelIntervention(filename, timestep, btn = null) {
    const data = await postJson('/api/label/intervention', { filename, timestep }, btn);
    if (data.status === 'ok') {
        await refreshLabels();
        renderAll();
    }
}

export async function resetActiveEpisode(btn = null) {
    if (!state.activeVideo) return;
    const data = await postJson('/api/label/reset', { filename: state.activeVideo.filename }, btn || document.getElementById('reset-btn'));
    if (data.status === 'ok') {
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
    const gamma = parseFloat(gaeGammaInput.value);
    const lam = parseFloat(gaeLamInput.value);
    const data = await postJson('/api/episode/advantage/calculate', {
        filename,
        gamma: Number.isFinite(gamma) ? gamma : 0.99,
        lam: Number.isFinite(lam) ? lam : 0.95,
    }, calcAdvBtn);
    if (data.status === 'ok') {
        await refreshLabels();
        renderAll();
    }
}

function setupSync(input, slider) {
    if (!input || !slider) return;
    input.oninput = () => { slider.value = input.value; };
    slider.oninput = () => { input.value = slider.value; };
}

export function initLabelling() {
    calcValueBtn.disabled = false;

    setupSync(penaltyInput, penaltySlider);
    setupSync(gaeGammaInput, document.getElementById('gae-gamma-slider'));
    setupSync(gaeLamInput, document.getElementById('gae-lam-slider'));
    setupSync(invalidateCutoffInput, document.getElementById('invalidate-cutoff-slider'));

    document.getElementById('reset-btn').onclick = () => resetActiveEpisode();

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

    calcQuantilesBtn.onclick = async () => {
        try {
            const data = await postJson('/api/advantage/quantiles', {}, calcQuantilesBtn);
            if (data.status === 'ok') {
                await refreshLabels();
                renderAll();
                statsResult.textContent = `Quantiles (${data.count} pts)`;
                statsResult.classList.remove('hidden-element');
                showSuccess(`Computed advantage quantiles (${data.count} timesteps)`);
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
