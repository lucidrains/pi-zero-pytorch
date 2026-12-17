import { state } from './state.js';
import { apiFetch, postJson, showSuccess } from './api.js';
import { refreshLabels } from './labelling.js';
import { renderAll } from './render.js';

const actionSection = document.getElementById('action-section');
const actionControlsGrid = document.getElementById('action-controls-grid');
const actionTimestepLabel = document.getElementById('action-timestep-label');
const saveActionBtn = document.getElementById('save-action-btn');

let currentAction = null;
let actionFetchTimer = null;
let fetchSeq = 0;

export function hideActionEditor() {
    clearTimeout(actionFetchTimer);
    currentAction = null;
    actionSection.classList.add('hidden-element');
}

export function scheduleActionFetch(filename, timestep) {
    clearTimeout(actionFetchTimer);
    actionFetchTimer = setTimeout(() => fetchAction(filename, timestep), 100);
}

async function fetchAction(filename, timestep) {
    clearTimeout(actionFetchTimer);
    const seq = ++fetchSeq;
    try {
        const data = await apiFetch(`/api/video/${encodeURIComponent(filename)}/action/${timestep}`);
        if (seq !== fetchSeq) return;
        if (Array.isArray(data.action) && data.action.length > 0) {
            currentAction = data.action.map(Number);
            actionSection.classList.remove('hidden-element');
            actionTimestepLabel.textContent = `T=${timestep}`;
            renderActionControls();
        } else {
            actionSection.classList.add('hidden-element');
        }
    } catch {
        if (seq === fetchSeq) actionSection.classList.add('hidden-element');
    }
}

function renderActionControls() {
    actionControlsGrid.innerHTML = '';
    if (!currentAction) return;

    currentAction.forEach((val, i) => {
        const controlItem = document.createElement('div');
        controlItem.className = 'action-control-item';

        const labelRow = document.createElement('div');
        labelRow.className = 'action-control-label';
        labelRow.innerHTML = `<span>Dim ${i}</span><span id="action-val-${i}">${val.toFixed(4)}</span>`;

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
    saveActionBtn.onclick = async () => {
        const video = state.activeVideo;
        if (!video || !currentAction) return;

        const data = await postJson(
            `/api/video/${encodeURIComponent(video.filename)}/action/${state.currentTimestep}`,
            {
                filename: video.filename,
                timestep: state.currentTimestep,
                action: currentAction,
            },
            saveActionBtn,
        );

        if (data.status === 'ok') {
            await refreshLabels();
            renderAll();
            saveActionBtn.textContent = 'Saved! ✓';
            showSuccess(`Saved expert action at T=${state.currentTimestep}`);
            setTimeout(() => { saveActionBtn.textContent = 'Save Action'; }, 2000);
        }
    };
}
