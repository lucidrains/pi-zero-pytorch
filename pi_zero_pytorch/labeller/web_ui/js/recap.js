import { state, activeLabel } from './state.js';
import { apiFetch, postJson, showSuccess } from './api.js';
import { fetchData, checkConversionStatus, showLoadingOverlay, hideLoadingOverlay, markRecapLoading } from './data.js';
import { updateUIVisibility } from './render.js';
import { clearCarousel } from './carousel.js';

const recapSidebar = document.getElementById('recap-sidebar');
const recapTaskList = document.getElementById('recap-task-list');
const recapGeneralistStatus = document.getElementById('recap-generalist-status');
const recapPolicyStatus = document.getElementById('recap-policy-status');
const btnPretrain = document.getElementById('btn-pretrain');
const btnFinetunePolicy = document.getElementById('btn-finetune-policy');
const activeFoldersContainer = document.getElementById('active-folders');

const FOLDER_SVG = `<svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" style="flex:none"><path d="M22 19a2 2 0 0 1-2 2H4a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h5l2 3h9a2 2 0 0 1 2 2z"></path></svg>`;

export async function fetchRecapState() {
    try {
        state.recapState = await apiFetch('/api/recap/state');
        if (state.recapState.enabled) {
            recapSidebar.style.display = 'flex';
            renderRecapSidebar();
        } else {
            recapSidebar.style.display = 'none';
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
        item.innerHTML = `${FOLDER_SVG}<span class="folder-path">${folder.path}</span>`;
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

function miniButton(text, onClick, extraClass = '') {
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = `btn-recap-mini ${extraClass}`.trim();
    btn.textContent = text;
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

const recapPretrain = (btn) => recapOp('/api/recap/pretrain', {}, btn, 'Generalist pretrained');
const recapSpecialize = (taskName, btn) => recapOp('/api/recap/specialize', { task_name: taskName }, btn, `Initialized SFT for ${taskName}`);
const recapCollect = (taskName, iterId, btn) => recapOp('/api/recap/collect', { task_name: taskName, iter_id: iterId }, btn, 'Collected rollout batch');
const recapIterate = (taskName, iterId, btn) => recapOp('/api/recap/iterate', { task_name: taskName, iter_id: iterId }, btn, `Advanced ${taskName} to iteration ${iterId + 1}`);

async function recapSimulate(taskName, iterId, btn) {
    const data = await recapOp('/api/recap/simulate_collection', { task_name: taskName, iter_id: iterId }, btn, 'Simulated rollout batch');
    if (data.status === 'ok' && state.activeVideo && state.activeVideo.filename.includes(taskName)) {
        await fetchData();
    }
}

async function loadFolder(requestBody, { status, detail, folderPath, dataId = null }) {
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

        // Clear current workspace; conversion poller re-fetches when ready
        state.videos = [];
        state.labels = {};
        state.activeVideo = null;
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
    for (const { label, videoCount, folderKey, onClick } of items) {
        const dataItem = document.createElement('div');
        dataItem.className = 'recap-data-item';
        dataItem.dataset.folderKey = folderKey;
        dataItem.innerHTML = `
            <span class="recap-data-item-name">${FOLDER_SVG}<span>${label}</span></span>
            <span class="recap-data-count">${videoCount} videos</span>
        `;
        dataItem.onclick = onClick;
        dataList.appendChild(dataItem);
    }
    return dataList;
}

export function renderRecapSidebar() {
    const recap = state.recapState;
    if (!recap || !recap.enabled) return;

    const isReady = Boolean(recap.pretrained.actor && recap.pretrained.critic);
    recapGeneralistStatus.textContent = isReady ? 'Ready' : 'Not Ready';
    recapGeneralistStatus.className = `recap-status-value ${isReady ? 'success' : 'fail'}`;
    btnPretrain.style.display = isReady ? 'none' : 'block';

    // Policy finetuning unlocks once advantage quantiles exist on any episode (or active episode)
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
            label: 'Original Dataset',
            videoCount: recap.pretrained_data.video_count,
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
        taskHeader.appendChild(taskName);

        if (isReady && task.iterations.length === 0) {
            taskHeader.appendChild(miniButton('SFT', (btn) => recapSpecialize(task.name, btn)));
        }
        taskGroup.appendChild(taskHeader);

        if (task.iterations.length > 0) {
            const itersWrap = document.createElement('div');
            itersWrap.className = 'recap-iterations-wrap';

            for (const iter of task.iterations) {
                const isTrained = Boolean(iter.actor && iter.critic);
                const hasData = iter.data.length > 0;
                const indicatorClass = isTrained ? 'indicator-trained' : (hasData ? 'indicator-data' : 'indicator-none');
                const statusText = isTrained ? 'Trained' : (hasData ? 'Collecting' : 'Init');

                const iterCard = document.createElement('div');
                iterCard.className = 'recap-iteration';
                iterCard.innerHTML = `
                    <div class="iteration-top">
                        <div class="iteration-status">
                            <div class="iteration-num">${iter.id}</div>
                            <div class="iteration-info">
                                <div class="iteration-indicator ${indicatorClass}"></div>
                                <span>${statusText}</span>
                            </div>
                        </div>
                        <span class="meta-chip">${iter.data.length} batch${iter.data.length === 1 ? '' : 'es'}</span>
                    </div>
                    <div class="iteration-actions"></div>
                `;
                const actions = iterCard.querySelector('.iteration-actions');
                actions.appendChild(miniButton('Collect', (btn) => recapCollect(task.name, iter.id, btn)));
                actions.appendChild(miniButton('Sim', (btn) => recapSimulate(task.name, iter.id, btn), 'btn-recap-sim'));
                if (hasData) {
                    actions.appendChild(miniButton('Iterate', (btn) => recapIterate(task.name, iter.id, btn)));
                }
                itersWrap.appendChild(iterCard);

                if (hasData) {
                    itersWrap.appendChild(buildDataList(iter.data.map(dataObj => ({
                        label: dataObj.id,
                        videoCount: dataObj.video_count,
                        folderKey: `${task.name}/iter_${iter.id}/${dataObj.id}`,
                        onClick: () => loadRecapData(task.name, iter.id, dataObj.id),
                    }))));
                }
            }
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
}
