import { state } from './state.js';
import { apiFetch, postJson, showSuccess } from './api.js';
import { updateSystemBadges } from './render.js';
import { fetchRecapState } from './recap.js';

function renderLossSparkline(container, losses) {
    if (!container) return;
    if (!Array.isArray(losses) || losses.length < 2) {
        container.innerHTML = '';
        return;
    }
    const width = 380;
    const height = 42;
    const min = Math.min(...losses);
    const max = Math.max(...losses);
    const range = max - min || 1e-4;
    const pts = losses.map((v, i) => {
        const x = (i / (losses.length - 1)) * width;
        const y = height - 4 - ((v - min) / range) * (height - 8);
        return `${x.toFixed(1)},${y.toFixed(1)}`;
    }).join(' ');
    container.innerHTML = `
        <svg viewBox="0 0 ${width} ${height}" width="100%" height="100%" preserveAspectRatio="none">
            <polyline fill="none" stroke="#2563eb" stroke-width="1.75" stroke-linejoin="round" points="${pts}" />
        </svg>
    `;
}

function createTrainingModal(opts) {
    const modal = document.getElementById(opts.modalId);
    const startBtn = document.getElementById(opts.startBtnId);
    const cancelBtn = document.getElementById(opts.cancelBtnId);
    const progressView = document.getElementById(opts.progressViewId);
    const successView = document.getElementById(opts.successViewId);
    const errorView = document.getElementById(opts.errorViewId);
    const errorMsg = document.getElementById(opts.errorMsgId);
    const configSelection = document.getElementById(opts.configSelectionId);

    const epochEl = document.getElementById(opts.epochId);
    const lossEl = document.getElementById(opts.lossId);
    const progressBar = document.getElementById(opts.progressBarId);
    const stepDetail = document.getElementById(opts.stepDetailId);
    const sparklineEl = document.getElementById(opts.sparklineId);
    const summaryConfig = document.getElementById(opts.summaryConfigId);
    const summaryEpochs = document.getElementById(opts.summaryEpochsId);
    const summaryLoss = document.getElementById(opts.summaryLossId);

    let selectedConfig = opts.defaultConfig;
    let pollTimer = null;
    let handledCompletion = false;

    function wireConfigOptions() {
        const options = configSelection.querySelectorAll('.config-option');
        options.forEach(opt => {
            opt.onclick = () => {
                options.forEach(o => o.classList.remove('selected'));
                opt.classList.add('selected');
                selectedConfig = opt.dataset.config;
            };
        });
    }

    function stopPolling() {
        if (pollTimer) {
            clearInterval(pollTimer);
            pollTimer = null;
        }
    }

    function startPolling() {
        stopPolling();
        pollTimer = setInterval(async () => {
            try {
                const status = await fetch('/api/training/status').then(r => r.json());
                if (status.mode === opts.mode || !status.is_training) {
                    api.update(status);
                }
            } catch {
                // Ignore transient poll errors
            }
        }, 350);
    }

    wireConfigOptions();

    cancelBtn.onclick = () => {
        stopPolling();
        modal.classList.add('hidden-element');
    };

    startBtn.onclick = async () => {
        handledCompletion = false;
        errorView.classList.add('hidden-element');
        successView.classList.add('hidden-element');
        try {
            const result = await postJson(opts.endpoint, { config: selectedConfig }, startBtn);
            if (result.status === 'ok') {
                progressView.classList.remove('hidden-element');
                if (opts.hideConfigOnStart) configSelection.classList.add('hidden-element');
                startBtn.disabled = true;
                startBtn.textContent = opts.busyText;
                startPolling();
            }
        } catch {
            // Toast already shown
        }
    };

    const api = {
        mode: opts.mode,

        isOpen: () => !modal.classList.contains('hidden-element'),

        populateConfigs(configs) {
            if (!Array.isArray(configs) || configs.length === 0) return;
            configSelection.innerHTML = '';
            configs.forEach(cfg => {
                const div = document.createElement('div');
                div.className = `config-option${cfg.id === selectedConfig ? ' selected' : ''}`;
                div.dataset.config = cfg.id;
                div.innerHTML = `
                    <span class="config-name">${cfg.label}</span>
                    <span class="config-detail">${cfg.detail}</span>
                `;
                configSelection.appendChild(div);
            });
            wireConfigOptions();
        },

        open() {
            handledCompletion = false;
            modal.classList.remove('hidden-element');
            progressView.classList.add('hidden-element');
            successView.classList.add('hidden-element');
            errorView.classList.add('hidden-element');
            configSelection.classList.remove('hidden-element');
            if (sparklineEl) sparklineEl.innerHTML = '';
            progressBar.style.width = '0%';
            startBtn.disabled = false;
            startBtn.textContent = opts.startText;
        },

        update(trainState) {
            if (trainState.mode && trainState.mode !== opts.mode) return;

            if (!trainState.is_training) {
                stopPolling();
                if (trainState.error) {
                    progressView.classList.add('hidden-element');
                    successView.classList.add('hidden-element');
                    configSelection.classList.remove('hidden-element');
                    errorMsg.textContent = trainState.error;
                    errorView.classList.remove('hidden-element');
                    startBtn.disabled = false;
                    startBtn.textContent = opts.startText;
                    return;
                }
                if (trainState.completed || (trainState.current_step > 0 && trainState.current_step >= trainState.total_steps)) {
                    progressView.classList.add('hidden-element');
                    errorView.classList.add('hidden-element');
                    successView.classList.remove('hidden-element');

                    const cfgName = trainState.config_name || selectedConfig;
                    summaryConfig.textContent = String(cfgName).toUpperCase();
                    summaryEpochs.textContent = String(trainState.current_epoch);
                    summaryLoss.textContent = Number(trainState.last_loss || 0).toFixed(6);

                    startBtn.disabled = false;
                    startBtn.textContent = opts.againText;

                    if (!handledCompletion) {
                        handledCompletion = true;
                        if (opts.onComplete) opts.onComplete();
                    }
                }
                return;
            }

            progressView.classList.remove('hidden-element');
            successView.classList.add('hidden-element');
            errorView.classList.add('hidden-element');
            if (opts.hideConfigOnStart) configSelection.classList.add('hidden-element');
            startBtn.disabled = true;
            startBtn.textContent = opts.busyText;

            epochEl.textContent = `${trainState.current_epoch}/${trainState.total_epochs || '?'}`;
            lossEl.textContent = Number(trainState.last_loss || 0).toFixed(6);
            const pct = trainState.total_steps > 0 ? (trainState.current_step / trainState.total_steps) * 100 : 0;
            progressBar.style.width = `${Math.min(100, pct)}%`;
            stepDetail.textContent = `Step ${trainState.current_step} / ${trainState.total_steps}`;
            renderLossSparkline(sparklineEl, trainState.loss_history);
        },
    };

    return api;
}

let valueModal = null;
let policyModal = null;

export async function fetchTrainingConfigs() {
    try {
        const configs = await apiFetch('/api/training/configs');
        if (valueModal && configs.value) valueModal.populateConfigs(configs.value);
        if (policyModal && configs.policy) policyModal.populateConfigs(configs.policy);
    } catch {
        // Fallback to static HTML options
    }
}

export async function fetchValueNetworks() {
    try {
        const networks = await apiFetch('/api/value/networks/list');
        const active = networks.find(n => n.active);
        if (active) {
            state.activeValueNetwork = active.filename;
            updateSystemBadges();
        }
        renderValueNetworks(networks);
    } catch {
        // Handled by apiFetch
    }
}

function renderValueNetworks(networks) {
    const container = document.getElementById('recap-value-networks');
    if (!container) return;
    container.innerHTML = '';
    if (!networks || networks.length === 0) {
        container.innerHTML = '<div class="recap-value-empty">No trained value networks yet</div>';
        return;
    }
    networks.forEach(net => {
        const item = document.createElement('div');
        item.className = 'recap-value-item';
        if (net.active || state.activeValueNetwork === net.filename) {
            item.classList.add('active');
        }

        item.innerHTML = `
            <div class="value-item-header">
                <span class="model-name">${net.config_name.toUpperCase()}</span>
                <span class="model-loss">Loss ${Number(net.final_loss).toFixed(4)}</span>
            </div>
            <div class="value-item-meta">
                <span>${(net.timestamp || '').replace('_', ' ')}</span>
                <span>${net.epochs} ep</span>
            </div>
        `;
        item.onclick = () => loadValueNetwork(net.filename);
        container.appendChild(item);
    });
}

async function loadValueNetwork(filename) {
    const data = await postJson('/api/value/networks/load', { filename });
    if (data.status === 'ok') {
        state.activeValueNetwork = filename;
        document.getElementById('calc-value-btn').disabled = false;
        updateSystemBadges();
        showSuccess(`Loaded value network ${filename}`);
        await fetchValueNetworks();
    }
}

function setupTrainingSocket() {
    const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
    const socket = new WebSocket(`${protocol}//${window.location.host}/ws/training`);

    socket.onmessage = (event) => {
        try {
            const data = JSON.parse(event.data);
            if (data.type !== 'training_update') return;
            const tState = data.state;
            if (valueModal && valueModal.isOpen() && (!tState.mode || tState.mode === 'value')) {
                valueModal.update(tState);
            } else if (policyModal && policyModal.isOpen() && (!tState.mode || tState.mode === 'policy')) {
                policyModal.update(tState);
            }
        } catch {
            // Ignore malformed socket frames
        }
    };
    socket.onerror = () => {};
    socket.onclose = () => setTimeout(setupTrainingSocket, 3000);
}

export function initTraining() {
    valueModal = createTrainingModal({
        mode: 'value',
        modalId: 'training-modal',
        configSelectionId: 'value-config-selection',
        startBtnId: 'btn-start-train',
        cancelBtnId: 'btn-cancel-train',
        progressViewId: 'training-progress-view',
        successViewId: 'training-success-view',
        errorViewId: 'training-error-view',
        errorMsgId: 'training-error-msg',
        epochId: 'train-epoch',
        lossId: 'train-loss',
        progressBarId: 'train-progress-bar',
        stepDetailId: 'train-step-detail',
        sparklineId: 'train-sparkline',
        summaryConfigId: 'summary-config',
        summaryEpochsId: 'summary-epochs',
        summaryLossId: 'summary-loss',
        defaultConfig: 'mock',
        startText: 'Start Training',
        busyText: 'Training…',
        againText: 'Train Again',
        endpoint: '/api/value/train',
        hideConfigOnStart: true,
        onComplete: () => {
            fetchValueNetworks();
            showSuccess('Value network training complete');
        },
    });

    policyModal = createTrainingModal({
        mode: 'policy',
        modalId: 'policy-training-modal',
        configSelectionId: 'policy-config-selection',
        startBtnId: 'btn-policy-start-train',
        cancelBtnId: 'btn-policy-cancel-train',
        progressViewId: 'policy-training-progress-view',
        successViewId: 'policy-training-success-view',
        errorViewId: 'policy-training-error-view',
        errorMsgId: 'policy-training-error-msg',
        epochId: 'policy-train-epoch',
        lossId: 'policy-train-loss',
        progressBarId: 'policy-train-progress-bar',
        stepDetailId: 'policy-train-step-detail',
        sparklineId: 'policy-train-sparkline',
        summaryConfigId: 'policy-summary-config',
        summaryEpochsId: 'policy-summary-epochs',
        summaryLossId: 'policy-summary-loss',
        defaultConfig: 'small',
        startText: 'Start Finetuning',
        busyText: 'Finetuning…',
        againText: 'Finetune Again',
        endpoint: '/api/recap/finetune',
        hideConfigOnStart: false,
        onComplete: () => {
            fetchRecapState();
            showSuccess('Policy fine-tuning complete');
        },
    });

    document.getElementById('train-value-btn').onclick = () => valueModal.open();
    document.getElementById('sidebar-train-btn').onclick = () => valueModal.open();

    const btnFinetunePolicy = document.getElementById('btn-finetune-policy');
    btnFinetunePolicy.onclick = () => {
        if (btnFinetunePolicy.disabled) return;
        policyModal.open();
    };

    setupTrainingSocket();
    fetchTrainingConfigs();
}
