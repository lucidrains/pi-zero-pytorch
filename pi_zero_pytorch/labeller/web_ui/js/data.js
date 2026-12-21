import { state } from './state.js';
import { apiFetch, showError } from './api.js';
import { renderList, renderTasks, updateUIVisibility } from './render.js';
import { playVideo } from './player.js';
import { applyDefaultPenalty } from './labelling.js';

const loadingOverlay = document.getElementById('loading-overlay');
const loadingStatus = document.getElementById('loading-status');
const loadingProgress = document.getElementById('loading-progress');
const loadingDetail = document.getElementById('loading-detail');

// Legacy automation hooks poll this flag; keep exported on window.
window.__RECAP_LOADING_FINISHED__ = false;

export function hideLoadingOverlay() {
    loadingOverlay.classList.add('hidden-element');
}

export function showLoadingOverlay(status, detail) {
    loadingOverlay.classList.remove('hidden-element');
    loadingStatus.textContent = status;
    loadingDetail.textContent = detail || '';
    loadingProgress.style.width = '0%';
}

export function markRecapLoading() {
    loadingOverlay.dataset.recapLoading = 'true';
}

export async function fetchSystemInfo() {
    try {
        const [info, envRes] = await Promise.all([
            apiFetch('/api/system/info'),
            apiFetch('/api/envs').catch(() => ({ envs: [] })),
        ]);
        state.systemInfo = info;
        state.envs = envRes.envs || [];
        state.canUndo = Boolean(info.can_undo);
        state.canRedo = Boolean(info.can_redo);
        if (info.active_value_network && !state.activeValueNetwork) {
            state.activeValueNetwork = info.active_value_network;
        }
        if (typeof info.default_penalty === 'number') {
            applyDefaultPenalty(info.default_penalty);
        }
        updateUIVisibility();
    } catch {
        // Non-fatal
    }
}

export async function fetchData() {
    try {
        const [videos, labels, tasksData, vpData, info] = await Promise.all([
            apiFetch('/api/videos'),
            apiFetch('/api/labels'),
            apiFetch('/api/tasks'),
            apiFetch('/api/viewpoints'),
            apiFetch('/api/system/info').catch(() => null),
        ]);
        state.videos = videos;
        state.labels = labels;
        state.tasks = tasksData.tasks || tasksData;
        state.viewpointNames = vpData.viewpoints || {};
        if (info) {
            state.systemInfo = info;
            state.canUndo = Boolean(info.can_undo);
            state.canRedo = Boolean(info.can_redo);
        }

        renderList();
        renderTasks();
        updateUIVisibility();

        if (state.videos.length > 0 && !state.activeVideo) {
            const hashMatch = window.location.hash.match(/ep=([^&]+)/);
            const hashName = hashMatch ? decodeURIComponent(hashMatch[1]) : null;
            const preferred = hashName
                ? state.videos.find(v => v.filename === hashName)
                : null;
            playVideo(preferred || state.videos[0]);
        }
    } catch (error) {
        console.error('Failed to fetch data:', error);
    }

    const isRecap = Boolean(state.recapState && state.recapState.enabled);
    if (!isRecap && state.videos.length === 0) {
        setTimeout(fetchData, 1500);
    }
}

let conversionPoller = null;

export function checkConversionStatus() {
    window.__RECAP_LOADING_FINISHED__ = false;
    if (conversionPoller) clearInterval(conversionPoller);

    const pollOnce = async () => {
        const isRecap = Boolean(state.recapState && state.recapState.enabled);
        if (isRecap && loadingOverlay.dataset.recapLoading !== 'true') {
            hideLoadingOverlay();
            clearInterval(conversionPoller);
            conversionPoller = null;
            return;
        }

        try {
            const status = await apiFetch('/api/status');
            if (status.is_converting) {
                loadingOverlay.classList.remove('hidden-element');
                const percent = status.total > 0 ? (status.progress / status.total) * 100 : 12;
                loadingProgress.style.width = `${percent}%`;
                loadingStatus.textContent = status.total > 0
                    ? `Loading trajectories… (${status.progress}/${status.total})`
                    : 'Scanning trajectories…';
                loadingDetail.textContent = status.current_video || 'Preparing ReplayBuffer…';
            } else {
                hideLoadingOverlay();
                loadingOverlay.dataset.recapLoading = 'false';
                window.__RECAP_LOADING_FINISHED__ = true;
                clearInterval(conversionPoller);
                conversionPoller = null;
                if (status.error) {
                    showError(`Failed to load trajectories: ${status.error}`);
                }
                await fetchData();
            }
        } catch (error) {
            console.error('Failed to check conversion status:', error);
        }
    };

    pollOnce();
    conversionPoller = setInterval(pollOnce, 600);
}
