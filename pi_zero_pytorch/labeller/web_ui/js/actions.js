import { state } from './state.js';
import { apiFetch, postJson, showSuccess } from './api.js';
import { refreshLabels } from './labelling.js';
import { renderAll } from './render.js';
import { escapeHtml } from './utils.js';

const actionSection = document.getElementById('action-section');
const actionEmptyMsg = document.getElementById('action-empty-msg');
const actionsTabBadge = document.getElementById('actions-tab-badge');
const actionControlsGrid = document.getElementById('action-controls-grid');
const actionTimestepLabel = document.getElementById('action-timestep-label');
const actionChunkOffset = document.getElementById('action-chunk-offset');
const resetActionBtn = document.getElementById('reset-action-btn');
const saveActionBtn = document.getElementById('save-action-btn');

let currentAction = null;
let savedAction = null;
let currentChunk = null;
let currentDimNames = [];
let currentOffset = 0;
let actionFetchTimer = null;
let fetchSeq = 0;
let actionAbort = null;

function updateDirtyState() {
    const dirty = Boolean(
        currentAction && savedAction &&
        currentAction.some((v, i) => Math.abs(v - savedAction[i]) > 1e-6),
    );
    if (resetActionBtn) resetActionBtn.classList.toggle('hidden-element', !dirty);
    if (saveActionBtn) saveActionBtn.classList.toggle('dirty', dirty);
}

export function hideActionEditor() {
    clearTimeout(actionFetchTimer);
    if (actionAbort) actionAbort.abort();
    currentAction = null;
    savedAction = null;
    currentChunk = null;
    updateDirtyState();
    actionSection.classList.add('hidden-element');
    if (actionEmptyMsg) actionEmptyMsg.classList.remove('hidden-element');
    if (actionsTabBadge) actionsTabBadge.classList.add('hidden-element');
}

export function scheduleActionFetch(filename, timestep) {
    clearTimeout(actionFetchTimer);
    actionFetchTimer = setTimeout(() => fetchAction(filename, timestep), 100);
}

function populateOffsetSelect(horizon) {
    if (!actionChunkOffset) return;
    const prev = Math.min(currentOffset, Math.max(0, horizon - 1));
    actionChunkOffset.innerHTML = '';
    for (let h = 0; h < horizon; h++) {
        const opt = document.createElement('option');
        opt.value = String(h);
        opt.textContent = `h=${h}`;
        actionChunkOffset.appendChild(opt);
    }
    currentOffset = prev;
    actionChunkOffset.value = String(currentOffset);
}

async function fetchAction(filename, timestep) {
    clearTimeout(actionFetchTimer);
    if (actionAbort) actionAbort.abort();
    actionAbort = new AbortController();
    const seq = ++fetchSeq;
    try {
        const data = await apiFetch(
            `/api/video/${encodeURIComponent(filename)}/action/${timestep}?chunk_offset=${currentOffset}`,
            { signal: actionAbort.signal },
        );
        if (seq !== fetchSeq) return;
        if (Array.isArray(data.action) && data.action.length > 0) {
            currentChunk = Array.isArray(data.chunk) ? data.chunk : [data.action];
            currentDimNames = Array.isArray(data.dim_names) ? data.dim_names : [];
            const horizon = Number(data.horizon) || currentChunk.length || 1;
            populateOffsetSelect(horizon);
            currentAction = (currentChunk[currentOffset] || data.action).map(Number);
            savedAction = [...currentAction];
            updateDirtyState();
            actionSection.classList.remove('hidden-element');
            if (actionEmptyMsg) actionEmptyMsg.classList.add('hidden-element');
            if (actionsTabBadge) {
                actionsTabBadge.textContent = `${currentAction.length}D`;
                actionsTabBadge.classList.remove('hidden-element');
            }
            actionTimestepLabel.textContent = `T=${timestep}`;
            renderActionControls();
        } else {
            actionSection.classList.add('hidden-element');
            if (actionEmptyMsg) actionEmptyMsg.classList.remove('hidden-element');
            if (actionsTabBadge) actionsTabBadge.classList.add('hidden-element');
        }
    } catch (err) {
        if (err && err.name === 'AbortError') return;
        if (seq === fetchSeq) {
            actionSection.classList.add('hidden-element');
            if (actionEmptyMsg) actionEmptyMsg.classList.remove('hidden-element');
            if (actionsTabBadge) actionsTabBadge.classList.add('hidden-element');
        }
    }
}

function renderActionControls() {
    actionControlsGrid.innerHTML = '';
    if (!currentAction) return;

    currentAction.forEach((val, i) => {
        const dimLabel = escapeHtml(currentDimNames[i] || `Dim ${i}`);
        const controlItem = document.createElement('div');
        controlItem.className = 'action-control-item';

        const labelRow = document.createElement('div');
        labelRow.className = 'action-control-label';
        labelRow.innerHTML = `<span>${dimLabel}</span><span id="action-val-${i}">${val.toFixed(4)}</span>`;

        const sliderRow = document.createElement('div');
        sliderRow.className = 'action-slider-row';

        const slider = document.createElement('input');
        slider.type = 'range';
        const bound = Math.max(2, Math.ceil(Math.abs(val) + 0.5));
        slider.min = String(-bound);
        slider.max = String(bound);
        slider.step = '0.001';
        slider.value = String(val);

        const numInput = document.createElement('input');
        numInput.type = 'number';
        numInput.className = 'action-value-input';
        numInput.step = '0.001';
        numInput.value = val.toFixed(4);

        const setValue = (v) => {
            if (!Number.isFinite(v)) return;
            currentAction[i] = v;
            const readout = document.getElementById(`action-val-${i}`);
            if (readout) readout.textContent = v.toFixed(4);
            updateDirtyState();
        };

        slider.oninput = () => {
            const parsed = parseFloat(slider.value);
            if (!Number.isFinite(parsed)) return;
            numInput.value = parsed.toFixed(4);
            setValue(parsed);
        };

        numInput.oninput = () => {
            const parsed = parseFloat(numInput.value);
            if (!Number.isFinite(parsed)) return;
            slider.value = String(parsed);
            setValue(parsed);
        };

        sliderRow.append(slider, numInput);
        controlItem.append(labelRow, sliderRow);
        actionControlsGrid.appendChild(controlItem);
    });
}

export function initActions() {
    if (actionChunkOffset) {
        actionChunkOffset.onchange = () => {
            const parsed = parseInt(actionChunkOffset.value, 10);
            if (!Number.isNaN(parsed) && currentChunk && currentChunk[parsed]) {
                currentOffset = parsed;
                currentAction = currentChunk[parsed].map(Number);
                savedAction = [...currentAction];
                updateDirtyState();
                renderActionControls();
            }
        };
    }

    if (resetActionBtn) {
        resetActionBtn.onclick = () => {
            if (!savedAction) return;
            currentAction = [...savedAction];
            updateDirtyState();
            renderActionControls();
        };
    }

    saveActionBtn.onclick = async () => {
        const video = state.activeVideo;
        if (!video || !currentAction) return;

        const data = await postJson(
            `/api/video/${encodeURIComponent(video.filename)}/action/${state.currentTimestep}`,
            {
                filename: video.filename,
                timestep: state.currentTimestep,
                action: currentAction,
                chunk_offset: currentOffset,
            },
            saveActionBtn,
        );

        if (data.status === 'ok') {
            if (currentChunk && currentChunk[currentOffset]) {
                currentChunk[currentOffset] = [...currentAction];
            }
            savedAction = [...currentAction];
            updateDirtyState();
            await refreshLabels();
            state.canUndo = true;
            state.canRedo = false;
            renderAll();
            saveActionBtn.textContent = 'Saved ✓';
            showSuccess(`Saved expert action at T=${state.currentTimestep} (h=${currentOffset})`);
            setTimeout(() => { saveActionBtn.textContent = 'Save'; }, 1800);
        }
    };
}
