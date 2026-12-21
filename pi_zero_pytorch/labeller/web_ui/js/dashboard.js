import { state } from './state.js';
import { apiFetch, postJson, showSuccess } from './api.js';
import { checkConversionStatus, showLoadingOverlay, hideLoadingOverlay, markRecapLoading } from './data.js';
import { updateUIVisibility, setLeftRailTab } from './render.js';
import { clearCarousel } from './carousel.js';
import { fetchRecapState } from './recap.js';
import { escapeHtml, formatNum, formatPct } from './utils.js';

function renderIterLineChart(container, points, { color = '#2563eb', yMin = null, yMax = null, formatY = (v) => v.toFixed(2) } = {}) {
    if (!container) return;
    const valid = points.filter(p => typeof p.y === 'number' && Number.isFinite(p.y));
    if (valid.length === 0) {
        container.textContent = 'No iteration telemetry collected yet';
        return;
    }

    const w = 310;
    const h = 110;
    const padL = 36;
    const padR = 14;
    const padT = 12;
    const padB = 22;
    const plotW = w - padL - padR;
    const plotH = h - padT - padB;

    const ys = valid.map(p => p.y);
    let lo = yMin !== null ? yMin : Math.min(...ys);
    let hi = yMax !== null ? yMax : Math.max(...ys);
    const span = Math.abs(hi - lo);
    if (span < 1e-6) {
        lo -= 0.05;
        hi += 0.05;
    } else if (yMin === null && yMax === null) {
        const pad = span * 0.12;
        lo -= pad;
        hi += pad;
    }
    const fmtTick = (v) => {
        if (yMin === 0 && yMax === 1) return formatY(v);
        return Math.abs(hi - lo) < 0.05 ? v.toFixed(3) : formatY(v);
    };

    const coords = valid.map((p, idx) => {
        const x = valid.length === 1 ? padL + plotW * 0.5 : padL + (idx / (valid.length - 1)) * plotW;
        const y = padT + (1 - (p.y - lo) / (hi - lo)) * plotH;
        return { x, y, label: p.label, val: p.y };
    });

    const polyline = coords.length > 1
        ? `<polyline fill="none" stroke="${color}" stroke-width="2" stroke-linejoin="round" points="${coords.map(c => `${c.x.toFixed(1)},${c.y.toFixed(1)}`).join(' ')}" />`
        : '';

    const dots = coords.map(c => `
        <circle cx="${c.x.toFixed(1)}" cy="${c.y.toFixed(1)}" r="3.5" fill="${color}" stroke="var(--surface)" stroke-width="1.5">
            <title>${escapeHtml(c.label)}: ${formatY(c.val)}</title>
        </circle>
        <text x="${c.x.toFixed(1)}" y="${h - 6}" text-anchor="middle" font-size="9" fill="var(--text-faint)" font-family="JetBrains Mono, monospace">${escapeHtml(c.label)}</text>
    `).join('');

    container.innerHTML = `
        <svg viewBox="0 0 ${w} ${h}" width="100%" height="100%">
            <line x1="${padL}" y1="${padT}" x2="${padL}" y2="${h - padB}" stroke="var(--line-strong)" stroke-width="1"/>
            <line x1="${padL}" y1="${h - padB}" x2="${w - padR}" y2="${h - padB}" stroke="var(--line-strong)" stroke-width="1"/>
            <text x="${padL - 4}" y="${padT + 4}" text-anchor="end" font-size="9" fill="var(--text-faint)" font-family="JetBrains Mono, monospace">${fmtTick(hi)}</text>
            <text x="${padL - 4}" y="${h - padB}" text-anchor="end" font-size="9" fill="var(--text-faint)" font-family="JetBrains Mono, monospace">${fmtTick(lo)}</text>
            ${polyline}
            ${dots}
        </svg>
    `;
}

async function loadTaskDashboard(taskName) {
    const srChart = document.getElementById('dashboard-sr-chart');
    const retChart = document.getElementById('dashboard-return-chart');
    const tbody = document.querySelector('#dashboard-iter-table tbody');
    if (!taskName || !state.recapState?.enabled) {
        if (srChart) srChart.textContent = 'Enable RECAP workspace mode to track iterations';
        if (retChart) retChart.textContent = 'Enable RECAP workspace mode to track iterations';
        if (tbody) tbody.innerHTML = '<tr><td colspan="6" style="text-align:center;color:var(--text-muted)">Standalone mode — export your labelled ReplayBuffer below</td></tr>';
        return;
    }

    try {
        const data = await apiFetch(`/api/recap/metrics/${encodeURIComponent(taskName)}`);
        const iters = data.iterations || [];

        renderIterLineChart(
            srChart,
            iters.map(it => ({ label: `I${it.iter_id}`, y: it.success_rate })),
            { color: '#16a34a', yMin: 0, yMax: 1, formatY: (v) => `${Math.round(v * 100)}%` },
        );
        renderIterLineChart(
            retChart,
            iters.map(it => ({ label: `I${it.iter_id}`, y: it.mean_return })),
            { color: '#2563eb', formatY: (v) => v.toFixed(2) },
        );

        if (tbody) {
            tbody.innerHTML = '';
            if (iters.length === 0) {
                tbody.innerHTML = '<tr><td colspan="6" style="text-align:center;color:var(--text-muted)">No iterations yet for this task</td></tr>';
            } else {
                iters.forEach(it => {
                    const tr = document.createElement('tr');
                    tr.innerHTML = `
                        <td>${escapeHtml(it.label)}</td>
                        <td>${it.episodes}</td>
                        <td>${it.labelled}</td>
                        <td>${formatPct(it.success_rate)}</td>
                        <td>${formatNum(it.critic_loss, 4)}</td>
                        <td>${formatNum(it.policy_loss, 4)}</td>
                    `;
                    tbody.appendChild(tr);
                });
            }
        }
    } catch {
        // Toast handled by apiFetch
    }
}

export async function openDashboard(preferredTask = null) {
    const modal = document.getElementById('dashboard-modal');
    const taskSelect = document.getElementById('dashboard-task-select');
    if (!modal || !taskSelect) return;

    taskSelect.innerHTML = '';
    const tasks = state.recapState?.tasks || state.tasks || [];
    tasks.forEach(t => {
        const id = t.name || t.id;
        const opt = document.createElement('option');
        opt.value = id;
        opt.textContent = id;
        if (preferredTask && id === preferredTask) opt.selected = true;
        taskSelect.appendChild(opt);
    });

    modal.classList.remove('hidden-element');
    const selected = taskSelect.value || preferredTask;
    await loadTaskDashboard(selected);
}

export function openDatasetModal() {
    const modal = document.getElementById('dataset-modal');
    if (!modal) return;
    const isRecap = Boolean(state.recapState && state.recapState.enabled);
    document.getElementById('dataset-import-options')?.classList.toggle('hidden-element', !isRecap);
    document.getElementById('btn-import-to-ws')?.classList.toggle('hidden-element', !isRecap);

    const taskSelect = document.getElementById('dataset-import-task');
    if (taskSelect) {
        taskSelect.innerHTML = '';
        (state.recapState?.tasks || []).forEach(t => {
            const opt = document.createElement('option');
            opt.value = t.name;
            opt.textContent = t.name;
            taskSelect.appendChild(opt);
        });
    }
    modal.classList.remove('hidden-element');
}

export function initDashboardAndDatasets() {
    const dashBtn = document.getElementById('recap-dashboard-btn');
    if (dashBtn) dashBtn.onclick = () => openDashboard();

    const taskSelect = document.getElementById('dashboard-task-select');
    if (taskSelect) {
        taskSelect.onchange = () => loadTaskDashboard(taskSelect.value);
    }
    const dashRefresh = document.getElementById('dashboard-refresh-btn');
    if (dashRefresh) {
        dashRefresh.onclick = () => loadTaskDashboard(taskSelect?.value);
    }

    const exportRbBtn = document.getElementById('btn-export-rb');
    if (exportRbBtn) {
        exportRbBtn.onclick = async () => {
            const destPath = document.getElementById('export-rb-path')?.value.trim() || 'exported_pizero_buffer';
            try {
                const res = await postJson('/api/export/replay_buffer', { dest_path: destPath, exclude_invalidated: true }, exportRbBtn);
                if (res.status === 'ok') {
                    const snippet = document.getElementById('export-python-snippet');
                    if (snippet) {
                        snippet.textContent =
`from memmap_replay_buffer import ReplayBuffer
from pi_zero_pytorch import PiZero, PiZeroSix

buf = ReplayBuffer.from_folder("${res.path}")
# ${res.num_episodes} episodes, ${res.total_timesteps} steps, actions=${JSON.stringify(res.action_shape)}, views=${res.num_views}`;
                    }
                    showSuccess(`Exported ${res.num_episodes} episode(s) to ${res.path}`);
                }
            } catch {
                // Toast shown
            }
        };
    }

    // Dataset Mount / Import modal wiring
    const mountBtn = document.getElementById('mount-dataset-btn');
    const emptyMountBtn = document.getElementById('empty-mount-btn');
    if (mountBtn) mountBtn.onclick = () => openDatasetModal();
    if (emptyMountBtn) emptyMountBtn.onclick = () => openDatasetModal();

    const doMountBtn = document.getElementById('btn-mount-path');
    if (doMountBtn) {
        doMountBtn.onclick = async () => {
            const pathVal = document.getElementById('dataset-path-input')?.value.trim();
            if (!pathVal) return;
            try {
                showLoadingOverlay('Mounting dataset…', pathVal);
                const res = await postJson('/api/datasets/mount', { path: pathVal }, doMountBtn);
                if (res.status === 'ok') {
                    document.getElementById('dataset-modal').classList.add('hidden-element');
                    state.videos = [];
                    state.labels = {};
                    state.activeVideo = null;
                    setLeftRailTab('episodes');
                    updateUIVisibility();
                    clearCarousel();
                    markRecapLoading();
                    checkConversionStatus();
                    showSuccess(`Mounted ${pathVal}`);
                } else {
                    hideLoadingOverlay();
                }
            } catch {
                hideLoadingOverlay();
            }
        };
    }

    const doImportBtn = document.getElementById('btn-import-to-ws');
    if (doImportBtn) {
        doImportBtn.onclick = async () => {
            const pathVal = document.getElementById('dataset-path-input')?.value.trim();
            if (!pathVal) return;
            const target = document.getElementById('dataset-import-target')?.value || 'pretrained_data';
            const taskName = document.getElementById('dataset-import-task')?.value || null;
            try {
                const res = await postJson('/api/datasets/import', {
                    source_path: pathVal,
                    target,
                    task_name: target === 'iteration' ? taskName : null,
                    iter_id: 0,
                    copy_files: true,
                }, doImportBtn);
                if (res.status === 'ok') {
                    document.getElementById('dataset-modal').classList.add('hidden-element');
                    await fetchRecapState();
                    showSuccess(`Imported dataset into ${res.imported_to}`);
                }
            } catch {
                // Toast shown
            }
        };
    }
}
