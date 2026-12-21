import { state, activeLabel } from './state.js';
import { apiFetch, postJson, showSuccess } from './api.js';
import { fetchData, checkConversionStatus, showLoadingOverlay, hideLoadingOverlay, markRecapLoading } from './data.js';
import { updateUIVisibility, setLeftRailTab } from './render.js';
import { clearCarousel } from './carousel.js';
import { escapeHtml, formatNum, formatPct } from './utils.js';
import { openDashboard } from './dashboard.js';

const recapTaskList = document.getElementById('recap-task-list');
const recapGeneralistStatus = document.getElementById('recap-generalist-status');
const recapGeneralistMeta = document.getElementById('recap-generalist-meta');
const recapPolicyStatus = document.getElementById('recap-policy-status');
const btnPretrain = document.getElementById('btn-pretrain');
const btnFinetunePolicy = document.getElementById('btn-finetune-policy');
const activeFoldersContainer = document.getElementById('active-folders');

const FOLDER_SVG = `<svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" style="flex:none"><path d="M22 19a2 2 0 0 1-2 2H4a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h5l2 3h9a2 2 0 0 1 2 2z"></path></svg>`;
const CHART_SVG = `<svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><line x1="18" y1="20" x2="18" y2="10"></line><line x1="12" y1="20" x2="12" y2="4"></line><line x1="6" y1="20" x2="6" y2="14"></line></svg>`;

let pendingCollectTarget = null;

export async function fetchRecapState() {
    try {
        state.recapState = await apiFetch('/api/recap/state');
        if (state.recapState.enabled) {
            renderRecapSidebar();
        }
        updateUIVisibility();
    } catch {
        // Error surfaced by apiFetch
    }
}

function updateActiveFoldersDisplay() {
    activeFoldersContainer.innerHTML = '';
    for (const folder of state.activeFolders) {
        const item = document.createElement('div');
        item.className = 'active-folder-item' + (folder.active ? ' active' : '');
        item.title = folder.path;
        item.innerHTML = `${FOLDER_SVG}<span class="folder-path">${escapeHtml(folder.path)}</span>`;
        item.onclick = () => {
            if (folder.reload) folder.reload();
        };
        activeFoldersContainer.appendChild(item);
    }
}

function updateFolderHighlighting() {
    const activeFolder = state.activeFolders.find(f => f.active);
    document.querySelectorAll('.recap-data-item').forEach(item => {
        const isMatch = Boolean(activeFolder && item.dataset.folderKey === activeFolder.path);
        item.classList.toggle('active', isMatch);
    });
}

function miniButton(text, onClick, extraClass = '', title = '') {
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = `btn-recap-mini ${extraClass}`.trim();
    btn.textContent = text;
    if (title) btn.title = title;
    btn.onclick = () => onClick(btn);
    return btn;
}

async function recapOp(url, body, btn, successMsg = null) {
    const data = await postJson(url, body, btn);
    if (data.status === 'ok') {
        await fetchRecapState();
        if (successMsg) showSuccess(successMsg);
    }
    return data;
}

const recapPretrain = (btn) => recapOp('/api/recap/pretrain', {}, btn, 'Generalist pretraining complete');
const recapSpecialize = (taskName, btn) => recapOp('/api/recap/specialize', { task_name: taskName }, btn, `Initialized SFT (Iter 0) for ${taskName}`);
const recapCollect = (taskName, iterId, btn) => recapOp('/api/recap/collect', { task_name: taskName, iter_id: iterId }, btn, 'Collected closed-loop rollout batch');
const recapIterate = (taskName, iterId, btn) => recapOp(
    '/api/recap/iterate',
    { task_name: taskName, iter_id: iterId, mode: 'full_recap' },
    btn,
    `Trained RECAP Iter ${iterId + 1} for ${taskName}`,
);

export async function loadFolder(requestBody, { status, detail, folderPath, dataId = null }) {
    showLoadingOverlay(status, detail);
    try {
        const data = await postJson('/api/recap/load_data', requestBody);
        if (data.status !== 'ok') {
            hideLoadingOverlay();
            return;
        }

        if (folderPath) {
            state.activeFolders.forEach(f => { f.active = false; });
            const existing = state.activeFolders.find(f => f.path === folderPath);
            const reload = () => loadFolder(requestBody, { status, detail, folderPath, dataId });
            if (existing) {
                existing.active = true;
                existing.reload = reload;
            } else {
                state.activeFolders.push({ path: folderPath, id: dataId || folderPath, active: true, reload });
            }
            updateActiveFoldersDisplay();
            updateFolderHighlighting();
        }

        state.videos = [];
        state.labels = {};
        state.activeVideo = null;
        setLeftRailTab('episodes');
        updateUIVisibility();
        document.getElementById('video-list').innerHTML = '';
        document.getElementById('frame-timeline').innerHTML = '';
        clearCarousel();
        markRecapLoading();
        checkConversionStatus();
    } catch {
        hideLoadingOverlay();
    }
}

function loadPretrained() {
    loadFolder({ is_pretrained: true }, {
        status: 'Loading pretrained dataset…',
        detail: 'pretrained_data',
        folderPath: 'pretrained_data',
        dataId: 'pretrained_data',
    });
}

function loadRecapData(taskName, iterId, dataId) {
    loadFolder({ task_name: taskName, iter_id: iterId, data_id: dataId }, {
        status: 'Loading RECAP rollouts…',
        detail: `${taskName} / iter ${iterId} / ${dataId}`,
        folderPath: `${taskName}/iter_${iterId}/${dataId}`,
        dataId,
    });
}

function buildDataList(items) {
    const dataList = document.createElement('div');
    dataList.className = 'recap-data-list';
    for (const { label, videoCount, successRate, folderKey, onClick } of items) {
        const dataItem = document.createElement('div');
        dataItem.className = 'recap-data-item';
        dataItem.dataset.folderKey = folderKey;
        const srBadge = (typeof successRate === 'number')
            ? ` · ${Math.round(successRate * 100)}%`
            : '';
        dataItem.innerHTML = `
            <span class="recap-data-item-name">${FOLDER_SVG}<span>${escapeHtml(label)}</span></span>
            <span class="recap-data-count">${videoCount} eps${srBadge}</span>
        `;
        dataItem.onclick = onClick;
        dataList.appendChild(dataItem);
    }
    return dataList;
}

function populateEnvSelect(selectEl, selectedEnv = null) {
    if (!selectEl) return;
    selectEl.innerHTML = '';
    const envs = state.envs.length > 0
        ? state.envs
        : [{ id: 'reacher2d', description: '2D Multi-View Reacher' }];
    envs.forEach(env => {
        const opt = document.createElement('option');
        opt.value = env.id;
        opt.textContent = `${env.id} (${env.action_type})`;
        if (selectedEnv && env.id === selectedEnv) opt.selected = true;
        selectEl.appendChild(opt);
    });
}

export function openTaskModal() {
    const modal = document.getElementById('task-modal');
    if (!modal) return;
    populateEnvSelect(document.getElementById('new-task-env'));
    document.getElementById('new-task-name').value = '';
    document.getElementById('new-task-instruction').value = '';
    modal.classList.remove('hidden-element');
}

function openCollectModal(task, iterId) {
    const modal = document.getElementById('collect-modal');
    if (!modal) return;
    pendingCollectTarget = { taskName: task.name, iterId };
    populateEnvSelect(document.getElementById('collect-env-select'), task.env_id);
    const sub = document.getElementById('collect-modal-subtitle');
    if (sub) sub.textContent = `Task: ${task.name} · Iteration ${iterId}`;
    const stepsInput = document.getElementById('collect-max-steps');
    if (stepsInput && task.max_episode_length) {
        stepsInput.value = String(Math.min(task.max_episode_length, 64));
    }
    modal.classList.remove('hidden-element');
}

export function renderRecapSidebar() {
    const recap = state.recapState;
    if (!recap || !recap.enabled) return;

    const isReady = Boolean(recap.pretrained.actor && recap.pretrained.critic);
    recapGeneralistStatus.textContent = isReady ? 'Ready' : 'Not Ready';
    recapGeneralistStatus.className = `recap-status-value ${isReady ? 'success' : 'fail'}`;
    btnPretrain.style.display = isReady ? 'none' : 'block';

    if (recapGeneralistMeta) {
        const pm = recap.pretrained.metrics;
        if (isReady && pm && typeof pm.policy_loss === 'number') {
            recapGeneralistMeta.textContent = `Preset: ${pm.config || 'nano'} · Policy ${formatNum(pm.policy_loss)} · Critic ${formatNum(pm.critic_loss)}`;
            recapGeneralistMeta.classList.remove('hidden-element');
        } else if (isReady && recap.pretrained.checkpoint) {
            const name = String(recap.pretrained.checkpoint).split('/').filter(Boolean).pop() || recap.pretrained.checkpoint;
            recapGeneralistMeta.textContent = `Pretrained: ${name}`;
            recapGeneralistMeta.classList.remove('hidden-element');
        } else {
            recapGeneralistMeta.classList.add('hidden-element');
        }
    }

    const label = activeLabel();
    const activeHasQuantiles = Boolean(
        label && label.advantage_quantiles && label.advantage_quantiles.some(q => q !== null),
    );
    const anyHasQuantiles = activeHasQuantiles || Object.values(state.labels).some(
        lbl => lbl && lbl.advantage_quantiles && lbl.advantage_quantiles.some(q => q !== null),
    );
    btnFinetunePolicy.disabled = !anyHasQuantiles;

    const isFinetuned = Boolean(
        recap.has_finetuned_policy ||
        recap.tasks.some(t => t.iterations.some(i => i.id > 0 && i.actor)),
    );
    recapPolicyStatus.textContent = isFinetuned ? 'Ready' : 'Not Ready';
    recapPolicyStatus.className = `recap-status-value ${isFinetuned ? 'success' : 'fail'}`;

    recapTaskList.innerHTML = '';

    if (recap.pretrained_data) {
        const ptGroup = document.createElement('div');
        ptGroup.className = 'recap-task-group';
        ptGroup.innerHTML = `
            <div class="recap-task-header">
                <span class="recap-task-name">PRETRAINED DATASET</span>
            </div>
        `;
        ptGroup.appendChild(buildDataList([{
            label: 'Seed Demos',
            videoCount: recap.pretrained_data.video_count,
            successRate: recap.pretrained_data.metrics?.success_rate,
            folderKey: 'pretrained_data',
            onClick: loadPretrained,
        }]));
        recapTaskList.appendChild(ptGroup);
    }

    for (const task of recap.tasks) {
        const taskGroup = document.createElement('div');
        taskGroup.className = 'recap-task-group';

        const taskHeader = document.createElement('div');
        taskHeader.className = 'recap-task-header';

        const taskName = document.createElement('span');
        taskName.className = 'recap-task-name';
        taskName.textContent = task.name.replace(/_/g, ' ').toUpperCase();
        taskName.title = task.instruction || task.name;
        taskHeader.appendChild(taskName);

        const rightBtns = document.createElement('div');
        rightBtns.className = 'panel-header-actions';
        if (typeof task.latest_success_rate === 'number') {
            const srPill = document.createElement('span');
            srPill.className = 'meta-chip meta-chip-green';
            srPill.textContent = `SR ${formatPct(task.latest_success_rate)}`;
            rightBtns.appendChild(srPill);
        }
        if (task.iterations.length > 0) {
            const statsBtn = document.createElement('button');
            statsBtn.type = 'button';
            statsBtn.className = 'icon-btn-xs';
            statsBtn.title = 'Open RECAP Progress Dashboard';
            statsBtn.innerHTML = CHART_SVG;
            statsBtn.onclick = () => openDashboard(task.name);
            rightBtns.appendChild(statsBtn);
        }
        if (isReady && task.iterations.length === 0) {
            rightBtns.appendChild(miniButton('Run SFT', (btn) => recapSpecialize(task.name, btn), 'btn-recap-primary', 'Run SFT Specialization (Iter 0)'));
        }
        taskHeader.appendChild(rightBtns);
        taskGroup.appendChild(taskHeader);

        if (task.iterations.length > 0) {
            const itersWrap = document.createElement('div');
            itersWrap.className = 'recap-iterations-wrap';

            task.iterations.forEach((iter, iterIdx) => {
                const isLatest = iterIdx === task.iterations.length - 1;
                const isTrained = Boolean(iter.actor && iter.critic);
                const hasData = iter.data.length > 0;
                const indicatorClass = isTrained ? 'indicator-trained' : (hasData ? 'indicator-data' : 'indicator-none');
                const statusText = isTrained ? 'Trained' : (hasData ? 'Collecting' : 'Init');
                const srText = typeof iter.success_rate === 'number' ? ` · ${formatPct(iter.success_rate)}` : '';

                const iterCard = document.createElement('div');
                iterCard.className = `recap-iteration${isLatest ? ' latest' : ''}`;
                iterCard.innerHTML = `
                    <div class="iteration-top">
                        <div class="iteration-status">
                            <div class="iteration-num">${iter.id}</div>
                            <div class="iteration-info">
                                <div class="iteration-indicator ${indicatorClass}"></div>
                                <span>${statusText}${srText}</span>
                            </div>
                        </div>
                        <span class="meta-chip">${iter.data.length} batch${iter.data.length === 1 ? '' : 'es'}</span>
                    </div>
                    <div class="iteration-actions"></div>
                `;
                const actions = iterCard.querySelector('.iteration-actions');
                const collectGroup = document.createElement('div');
                collectGroup.className = 'iteration-btn-group';
                collectGroup.appendChild(miniButton('Collect', (btn) => recapCollect(task.name, iter.id, btn), '', 'Quick 1-click closed-loop rollout collection'));
                collectGroup.appendChild(miniButton('⚙', () => openCollectModal(task, iter.id), 'btn-recap-icon', 'Configure rollout env, quantile q, CFG, QGF'));
                actions.appendChild(collectGroup);

                if (hasData) {
                    actions.appendChild(miniButton(
                        `RECAP → Iter ${iter.id + 1}`,
                        (btn) => recapIterate(task.name, iter.id, btn),
                        isLatest ? 'btn-recap-primary' : '',
                        'Train V_{k+1} & π_{k+1} on all task rollouts 0..k',
                    ));
                }
                itersWrap.appendChild(iterCard);

                if (hasData) {
                    itersWrap.appendChild(buildDataList(iter.data.map(dataObj => ({
                        label: dataObj.id,
                        videoCount: dataObj.video_count,
                        successRate: dataObj.metrics?.success_rate,
                        folderKey: `${task.name}/iter_${iter.id}/${dataObj.id}`,
                        onClick: () => loadRecapData(task.name, iter.id, dataObj.id),
                    }))));
                }
            });
            taskGroup.appendChild(itersWrap);
        }

        recapTaskList.appendChild(taskGroup);
    }

    updateFolderHighlighting();
}

export function initRecap() {
    btnPretrain.onclick = () => recapPretrain(btnPretrain);
    const refreshBtn = document.getElementById('recap-refresh-btn');
    if (refreshBtn) {
        refreshBtn.onclick = () => fetchRecapState();
    }

    const newTaskBtn = document.getElementById('btn-new-task');
    const inspectorNewTaskBtn = document.getElementById('inspector-new-task-btn');
    if (newTaskBtn) newTaskBtn.onclick = () => openTaskModal();
    if (inspectorNewTaskBtn) inspectorNewTaskBtn.onclick = () => openTaskModal();

    const saveTaskBtn = document.getElementById('btn-save-task');
    if (saveTaskBtn) {
        saveTaskBtn.onclick = async () => {
            const name = document.getElementById('new-task-name').value.trim();
            if (!name) return;
            const payload = {
                name,
                instruction: document.getElementById('new-task-instruction').value.trim(),
                env_id: document.getElementById('new-task-env').value || null,
                reward_mode: document.getElementById('new-task-reward-mode').value,
                max_episode_length: parseInt(document.getElementById('new-task-max-len').value, 10) || 64,
                fail_penalty: parseFloat(document.getElementById('new-task-penalty').value),
                advantage_mode: document.getElementById('new-task-adv-mode').value,
                advantage_lookahead: parseInt(document.getElementById('new-task-lookahead').value, 10) || 50,
            };
            try {
                const res = await postJson('/api/tasks', payload, saveTaskBtn);
                if (res.status === 'ok') {
                    document.getElementById('task-modal').classList.add('hidden-element');
                    await Promise.all([fetchRecapState(), fetchData()]);
                    showSuccess(`Created RECAP task "${res.task_id}"`);
                }
            } catch {
                // Toast shown
            }
        };
    }

    const runCollectBtn = document.getElementById('btn-run-collect');
    if (runCollectBtn) {
        runCollectBtn.onclick = async () => {
            if (!pendingCollectTarget) return;
            const payload = {
                task_name: pendingCollectTarget.taskName,
                iter_id: pendingCollectTarget.iterId,
                env_id: document.getElementById('collect-env-select').value || null,
                policy_mode: document.getElementById('collect-policy-mode').value,
                num_episodes: parseInt(document.getElementById('collect-num-episodes').value, 10) || 4,
                max_steps: parseInt(document.getElementById('collect-max-steps').value, 10) || 48,
                advantage_quantile: parseFloat(document.getElementById('collect-quantile').value),
                cond_scale: parseFloat(document.getElementById('collect-cond-scale').value),
                qgf_scale: parseFloat(document.getElementById('collect-qgf-scale').value),
                auto_label: Boolean(document.getElementById('collect-auto-label').checked),
            };
            try {
                const res = await postJson('/api/recap/collect', payload, runCollectBtn);
                if (res.status === 'ok') {
                    document.getElementById('collect-modal').classList.add('hidden-element');
                    await fetchRecapState();
                    const sr = res.metrics?.success_rate;
                    showSuccess(
                        `Collected ${payload.num_episodes} episodes into ${res.data_id || res.data_folder || 'batch'}` +
                        (typeof sr === 'number' ? ` (SR ${Math.round(sr * 100)}%)` : ''),
                    );
                }
            } catch {
                // Toast shown
            }
        };
    }
}
