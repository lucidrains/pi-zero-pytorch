import { state } from './state.js';
import { apiFetch } from './api.js';
import { renderChart } from './charts.js';
import { setTelemetryTab } from './render.js';

const proprioSection = document.getElementById('proprio-section');
const proprioChartContainer = document.getElementById('proprio-chart-container');
const proprioDimLabel = document.getElementById('proprio-dim-label');
const proprioDimSelect = document.getElementById('proprio-dim-select');
const proprioTabBtn = document.getElementById('telemetry-tab-proprio');
const proprioTabBadge = document.getElementById('proprio-tab-badge');

let proprioData = null;   // 2D array [T, D]
let proprioNumDims = 0;
let proprioDimNames = [];
let currentProprioIdx = 0;
let proprioAbort = null;

function populateSelect() {
    if (!proprioDimSelect) return;
    proprioDimSelect.innerHTML = '';
    for (let i = 0; i < proprioNumDims; i++) {
        const opt = document.createElement('option');
        opt.value = String(i);
        opt.textContent = proprioDimNames[i] || `Joint ${i}`;
        proprioDimSelect.appendChild(opt);
    }
    proprioDimSelect.value = String(currentProprioIdx);
}

function updateProprioLabel() {
    const dimName = proprioDimNames[currentProprioIdx] || `Dim ${currentProprioIdx}`;
    proprioDimLabel.textContent = `${dimName} (${currentProprioIdx + 1}/${proprioNumDims})`;
    if (proprioDimSelect) {
        proprioDimSelect.value = String(currentProprioIdx);
    }
}

export function renderProprioChart() {
    if (!proprioData || proprioNumDims === 0) return;

    const dimData = proprioData.map(t => t[currentProprioIdx]);
    const totalLength = state.activeVideo ? state.activeVideo.frames : dimData.length;

    renderChart(
        proprioChartContainer,
        dimData,
        proprioDimNames[currentProprioIdx] || 'Joint',
        'proprio',
        totalLength,
    );
    proprioChartContainer.classList.add('active');
}

export async function fetchProprio(filename) {
    if (proprioAbort) proprioAbort.abort();
    proprioAbort = new AbortController();
    try {
        const data = await apiFetch(
            `/api/video/${encodeURIComponent(filename)}/proprio`,
            { signal: proprioAbort.signal },
        );
        if (data.proprio && data.num_dims > 0) {
            proprioData = data.proprio;
            proprioNumDims = data.num_dims;
            proprioDimNames = data.dim_names || [];
            currentProprioIdx = 0;

            proprioSection.classList.remove('hidden-element');
            if (proprioTabBtn) proprioTabBtn.classList.remove('hidden-element');
            if (proprioTabBadge) proprioTabBadge.textContent = `${proprioNumDims}D`;
            populateSelect();
            updateProprioLabel();
            renderProprioChart();
        } else {
            proprioData = null;
            proprioNumDims = 0;
            proprioSection.classList.add('hidden-element');
            if (proprioTabBtn) proprioTabBtn.classList.add('hidden-element');
            if (state.telemetryTab === 'proprio') setTelemetryTab('signals');
        }
    } catch (err) {
        if (err && err.name === 'AbortError') return;
        proprioData = null;
        proprioNumDims = 0;
        proprioSection.classList.add('hidden-element');
        if (proprioTabBtn) proprioTabBtn.classList.add('hidden-element');
        if (state.telemetryTab === 'proprio') setTelemetryTab('signals');
    }
}

function stepDim(delta) {
    if (proprioNumDims === 0) return;
    currentProprioIdx = (currentProprioIdx + delta + proprioNumDims) % proprioNumDims;
    updateProprioLabel();
    renderProprioChart();
}

export function initProprio() {
    document.getElementById('proprio-prev').onclick = () => stepDim(-1);
    document.getElementById('proprio-next').onclick = () => stepDim(1);
    if (proprioDimSelect) {
        proprioDimSelect.onchange = () => {
            const idx = parseInt(proprioDimSelect.value, 10);
            if (!Number.isNaN(idx) && idx >= 0 && idx < proprioNumDims) {
                currentProprioIdx = idx;
                updateProprioLabel();
                renderProprioChart();
            }
        };
    }
}
