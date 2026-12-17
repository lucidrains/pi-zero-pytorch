import { state, activeLabel } from './state.js';
import { renderCharts, positionTooltip, hideGlobalTooltip } from './charts.js';
import { repaintCarousel } from './carousel.js';
import { playVideo, jumpToFrame } from './player.js';
import { assignTask } from './labelling.js';
import { renderRecapSidebar } from './recap.js';

const videoList = document.getElementById('video-list');
const taskList = document.getElementById('task-list');
const timelineContainer = document.getElementById('frame-timeline');
const timelinePlayhead = document.getElementById('timeline-playhead');
const telemetryReadout = document.getElementById('telemetry-readout');
const statusIcon = document.getElementById('label-status-icon');
const timeLabel = document.getElementById('label-time-container');
const invalidatedBadge = document.getElementById('invalidated-badge');
const currentFrames = document.getElementById('current-frames');
const episodeWorkspace = document.getElementById('episode-workspace');
const noTrajMsg = document.getElementById('no-trajectories-msg');
const emptyStateDesc = document.getElementById('empty-state-desc');
const emptyRecapSteps = document.getElementById('empty-recap-steps');
const rolloutsSidebar = document.getElementById('rollouts-sidebar');
const inspectorSidebar = document.getElementById('inspector-sidebar');
const toggleInspectorBtn = document.getElementById('toggle-inspector-btn');
const modeBadge = document.getElementById('mode-badge');
const deviceBadge = document.getElementById('device-badge');
const activeNetPill = document.getElementById('active-net-pill');
const rolloutProgressLabel = document.getElementById('rollout-progress-label');
const rolloutProgressFill = document.getElementById('rollout-progress-fill');

const quickSuccessBtn = document.getElementById('quick-success-btn');
const quickFailBtn = document.getElementById('quick-fail-btn');
const quickInterveneBtn = document.getElementById('quick-intervene-btn');

let timelineDragging = false;

export function updateSystemBadges() {
    const isRecap = Boolean(state.recapState && state.recapState.enabled);
    if (modeBadge) {
        modeBadge.textContent = isRecap ? 'RECAP' : 'Standalone';
        modeBadge.className = isRecap ? 'pill pill-recap' : 'pill pill-neutral';
    }
    if (deviceBadge && state.systemInfo && state.systemInfo.device) {
        deviceBadge.textContent = state.systemInfo.device.toUpperCase();
        deviceBadge.classList.remove('hidden-element');
    }
    if (activeNetPill) {
        const netName = state.activeValueNetwork || (state.systemInfo && state.systemInfo.active_value_network) || 'default';
        activeNetPill.textContent = netName.length > 18 ? `${netName.slice(0, 16)}…` : netName;
        activeNetPill.title = `Active Value Network: ${netName}`;
    }
}

export function updateRolloutProgress() {
    const total = state.videos.length;
    const labelled = state.videos.filter(v => {
        const lbl = state.labels[v.filename];
        return lbl && lbl.task_completed !== -1;
    }).length;

    if (rolloutProgressLabel) {
        rolloutProgressLabel.textContent = `${labelled} / ${total}`;
    }
    if (rolloutProgressFill) {
        rolloutProgressFill.style.width = total > 0 ? `${(labelled / total) * 100}%` : '0%';
    }
}

export function updatePipelineButtons() {
    const label = activeLabel();
    const hasActive = state.activeVideo !== null;
    const isLabelled = Boolean(label && label.marked_timestep !== -1);
    const hasValues = Boolean(label && Array.isArray(label.value) && label.value.some(v => v !== null));
    const hasAdvs = Boolean(label && Array.isArray(label.advantages) && label.advantages.some(v => v !== null));
    const anyAdvsOrExpert = Object.values(state.labels).some(lbl =>
        lbl && (
            (Array.isArray(lbl.advantages) && lbl.advantages.some(v => v !== null)) ||
            (Array.isArray(lbl.expert_segment) && lbl.expert_segment.some(Boolean))
        )
    );
    const hasValueNet = Boolean(state.activeValueNetwork || (state.systemInfo && state.systemInfo.has_value_network));

    const returnsBtn = document.getElementById('calc-returns-btn');
    const valueBtn = document.getElementById('calc-value-btn');
    const advBtn = document.getElementById('calc-advantage-btn');
    const quantilesBtn = document.getElementById('calc-quantiles-btn');
    const invalidateBtn = document.getElementById('invalidate-btn');

    if (returnsBtn) {
        returnsBtn.disabled = !(hasActive && isLabelled);
        returnsBtn.title = isLabelled ? 'Recalculate RECAP Returns' : 'Label Success or Failure first';
    }
    if (valueBtn) {
        valueBtn.disabled = !(hasActive && hasValueNet);
        valueBtn.title = hasValueNet ? 'Estimate Frame Values with Value Network' : 'Train or load a Value Network first';
    }
    if (advBtn) {
        advBtn.disabled = !(hasActive && hasValues);
        advBtn.title = hasValues ? 'Calculate GAE Advantages' : 'Calculate Value first';
    }
    if (quantilesBtn) {
        quantilesBtn.disabled = !(hasActive && anyAdvsOrExpert);
        quantilesBtn.title = anyAdvsOrExpert
            ? 'Compute Continuous Advantage Quantiles across Buffer'
            : 'Calculate Advantage or mark Expert Intervention first';
    }
    if (invalidateBtn) {
        invalidateBtn.disabled = !(hasActive && hasAdvs);
        invalidateBtn.title = hasAdvs
            ? 'Invalidate episode if any advantage is at or below cutoff'
            : 'Calculate Advantage first';
    }
}

export function updateUIVisibility() {
    const hasActive = state.activeVideo !== null;
    const isRecap = Boolean(state.recapState && state.recapState.enabled);
    const hasVideos = state.videos.length > 0;

    updateSystemBadges();
    updateRolloutProgress();
    updatePipelineButtons();

    if (episodeWorkspace) {
        episodeWorkspace.classList.toggle('hidden-element', !hasActive);
    }
    if (currentFrames) {
        currentFrames.classList.toggle('hidden-element', !hasActive);
    }
    if (toggleInspectorBtn) {
        toggleInspectorBtn.classList.toggle('hidden-element', !hasVideos);
        toggleInspectorBtn.classList.toggle('active', state.inspectorOpen);
    }

    const actionGroup = document.querySelector('.action-group');
    if (actionGroup) {
        actionGroup.classList.toggle('hidden-element', !hasActive);
    }

    document.querySelectorAll('.action-group-persistent').forEach(el => {
        el.classList.toggle('hidden-element', !(hasVideos || isRecap));
    });

    // Disable dataset-dependent actions when no trajectories are mounted
    ['train-value-btn', 'export-btn', 'sidebar-train-btn'].forEach(id => {
        const btn = document.getElementById(id);
        if (btn) btn.disabled = !hasVideos;
    });

    // Show Rollouts sidebar whenever data is loaded (or in standalone mode)
    if (rolloutsSidebar) {
        rolloutsSidebar.style.display = (hasVideos || !isRecap) ? 'flex' : 'none';
    }

    // Show unified Inspector panel whenever videos are loaded and user has not collapsed it
    if (inspectorSidebar) {
        const showInspector = hasVideos && state.inspectorOpen;
        inspectorSidebar.style.display = showInspector ? 'flex' : 'none';
    }

    // Keep empty state copy always synchronized with current mode
    if (noTrajMsg) {
        noTrajMsg.style.display = hasVideos ? 'none' : 'flex';
        if (emptyStateDesc) {
            emptyStateDesc.innerHTML = isRecap
                ? 'Select a dataset folder from the RECAP Workspace sidebar to start labelling trajectories.'
                : 'Launch with <code>--folder &lt;path&gt;</code> or wait for rollout conversion to complete.';
        }
        if (emptyRecapSteps) {
            emptyRecapSteps.classList.toggle('hidden-element', !isRecap);
        }
    }
}

export function updateHeaderStatus(filename) {
    const label = state.labels[filename];

    if (label && label.task_completed !== -1) {
        statusIcon.textContent = label.task_completed === 1 ? '✓' : '✗';
        statusIcon.className = `status-pill-icon ${label.task_completed === 1 ? 'status-success' : 'status-fail'}`;
        timeLabel.textContent = `T=${label.marked_timestep}`;
        timeLabel.classList.remove('hidden-element');
    } else {
        statusIcon.textContent = '';
        statusIcon.className = 'status-pill-icon';
        timeLabel.textContent = '';
        timeLabel.classList.add('hidden-element');
    }

    const interventionBadge = document.getElementById('intervention-badge');
    if (interventionBadge) {
        interventionBadge.style.display = (label && label.is_expert_intervention) ? 'inline-flex' : 'none';
    }

    if (invalidatedBadge) {
        invalidatedBadge.classList.toggle('hidden-element', !(label && label.invalidated));
    }

    const taskBadge = document.getElementById('current-task');
    if (taskBadge) {
        if (label && label.task_id) {
            taskBadge.textContent = label.task_id;
            taskBadge.style.display = 'inline-flex';
        } else {
            taskBadge.style.display = 'none';
        }
    }
}

export function updateQuickLabelButtons() {
    const label = activeLabel();
    const t = state.currentTimestep;
    const isSuccessHere = Boolean(label && label.task_completed === 1 && label.marked_timestep === t);
    const isFailHere = Boolean(label && label.task_completed === 0 && label.marked_timestep === t);
    const isExpertHere = Boolean(label && label.expert_segment && label.expert_segment[t]);

    if (quickSuccessBtn) quickSuccessBtn.classList.toggle('active', isSuccessHere);
    if (quickFailBtn) quickFailBtn.classList.toggle('active', isFailHere);
    if (quickInterveneBtn) quickInterveneBtn.classList.toggle('active', isExpertHere);
}

export function updateTelemetryReadout(index) {
    if (!telemetryReadout || !state.activeVideo) return;
    const label = activeLabel();
    if (!label) {
        telemetryReadout.textContent = `T=${index}`;
        return;
    }

    const parts = [`T=${index}`];
    const ret = label.returns ? label.returns[index] : null;
    const val = label.value ? label.value[index] : null;
    const adv = label.advantages ? label.advantages[index] : null;
    const q = label.advantage_quantiles ? label.advantage_quantiles[index] : null;

    if (ret !== null && ret !== undefined) parts.push(`Ret ${ret.toFixed(3)}`);
    if (val !== null && val !== undefined) parts.push(`Val ${val.toFixed(3)}`);
    if (adv !== null && adv !== undefined) parts.push(`Adv ${adv >= 0 ? '+' : ''}${adv.toFixed(3)}`);
    if (q !== null && q !== undefined) parts.push(`Q ${q.toFixed(2)}`);
    if (label.expert_segment && label.expert_segment[index]) parts.push('Expert');

    telemetryReadout.textContent = parts.join('  ·  ');
}

export function updateTimelinePlayhead(index, totalFrames) {
    timelineContainer.querySelectorAll('.frame-box').forEach((box, i) => {
        box.classList.toggle('current', i === index);
    });

    if (!timelinePlayhead || totalFrames <= 0) return;
    const rect = timelineContainer.getBoundingClientRect();
    const wrapperRect = timelineContainer.parentElement.getBoundingClientRect();
    if (rect.width <= 0) return;

    const offsetLeft = rect.left - wrapperRect.left;
    const frac = (index + 0.5) / totalFrames;
    const x = offsetLeft + frac * rect.width;
    timelinePlayhead.style.left = `${x}px`;
    timelinePlayhead.style.display = 'block';
}

export function renderList() {
    videoList.innerHTML = '';
    const query = (state.searchQuery || '').trim().toLowerCase();

    const filtered = state.videos.filter(v => !query || v.filename.toLowerCase().includes(query));

    filtered.forEach(video => {
        const label = state.labels[video.filename];

        let statusHtml = '<span class="video-status-icon" style="color:var(--text-muted)">○</span>';
        if (label && label.task_completed !== -1) {
            statusHtml = label.task_completed === 1
                ? '<span class="video-status-icon status-success">✓</span>'
                : '<span class="video-status-icon status-fail">✗</span>';
        }

        const chips = [`<span class="meta-chip">${video.frames}f</span>`];
        if (video.num_views > 1) {
            chips.push(`<span class="meta-chip">${video.num_views}v</span>`);
        }
        if (label && label.is_expert_intervention) {
            chips.push('<span class="meta-chip meta-chip-violet">★ Expert</span>');
        }
        if (label && label.invalidated) {
            chips.push('<span class="meta-chip meta-chip-danger">Invalid</span>');
        }
        if (label && label.task_id) {
            chips.push(`<span class="task-tag" title="${label.task_id}">${label.task_id}</span>`);
        }

        const li = document.createElement('li');
        li.className = 'video-item';
        li.dataset.filename = video.filename;
        li.innerHTML = `
            <div class="video-item-top">
                <div class="video-info-container">
                    <span class="item-name" title="${video.filename}">${video.filename}</span>
                </div>
                ${statusHtml}
            </div>
            <div class="video-item-meta">${chips.join('')}</div>
        `;
        li.onclick = () => {
            if (state.activeVideo && state.activeVideo.filename === video.filename) return;
            playVideo(video, li);
        };
        if (state.activeVideo && state.activeVideo.filename === video.filename) {
            li.classList.add('active');
        }
        videoList.appendChild(li);
    });

    updateRolloutProgress();
}

export function renderTasks() {
    taskList.innerHTML = '';
    const label = activeLabel();
    const isAssignable = Boolean(state.activeVideo);

    if (!state.tasks || state.tasks.length === 0) {
        taskList.innerHTML = '<div class="recap-value-empty">No tasks configured.</div>';
        return;
    }

    state.tasks.forEach(task => {
        const isActive = Boolean(label && label.task_id === task.id);

        const div = document.createElement('div');
        div.className = `task-item ${isActive ? 'active' : ''} ${isAssignable ? 'assignable' : ''}`;
        div.innerHTML = `
            <div class="task-header">
                <div class="task-name">${task.name}</div>
                <div class="task-value">${task.max_duration}f</div>
            </div>
            <div class="task-slug" title="${task.id}">${task.id}</div>
            <button type="button" class="btn-assign">${isActive ? 'Assigned ✓' : 'Assign to Episode'}</button>
        `;
        const btn = div.querySelector('.btn-assign');
        btn.onclick = (e) => {
            e.stopPropagation();
            assignTask(task.id, btn);
        };
        taskList.appendChild(div);
    });
}

function tooltipForTimelineFrame(index, label) {
    const lines = [`<strong>Frame T=${index}</strong>`];
    if (label) {
        const ret = label.returns ? label.returns[index] : null;
        const val = label.value ? label.value[index] : null;
        const adv = label.advantages ? label.advantages[index] : null;
        const q = label.advantage_quantiles ? label.advantage_quantiles[index] : null;
        if (ret !== null && ret !== undefined) lines.push(`Return: ${ret.toFixed(4)}`);
        if (val !== null && val !== undefined) lines.push(`Value: ${val.toFixed(4)}`);
        if (adv !== null && adv !== undefined) lines.push(`Advantage: ${adv.toFixed(4)}`);
        if (q !== null && q !== undefined) lines.push(`Quantile: ${q.toFixed(3)}`);
        if (label.marked_timestep === index) {
            lines.push(label.task_completed === 1 ? 'Outcome: Success' : 'Outcome: Failure');
        }
        if (label.expert_segment && label.expert_segment[index]) {
            lines.push('Expert Segment');
        }
    }
    return lines.join('<br>');
}

export function renderTimeline(numFrames, filename) {
    timelineContainer.innerHTML = '';
    const label = state.labels[filename];

    const fragment = document.createDocumentFragment();
    for (let i = 0; i < numFrames; i++) {
        const container = document.createElement('div');
        container.className = 'frame-container';
        container.dataset.index = i;

        const indicator = document.createElement('div');
        indicator.className = 'advantage-indicator';
        if (label && label.advantage_quantiles && label.advantage_quantiles[i] !== null && label.advantage_quantiles[i] !== undefined) {
            const q = label.advantage_quantiles[i];
            indicator.style.backgroundColor = `hsl(${Math.round(q * 120)}, 75%, 45%)`;
        }

        const isExpertFrame = Boolean(label && label.expert_segment && label.expert_segment[i]);
        const expertIndicator = document.createElement('div');
        expertIndicator.className = 'expert-indicator';
        expertIndicator.style.visibility = isExpertFrame ? 'visible' : 'hidden';

        const box = document.createElement('div');
        box.className = 'frame-box';
        box.dataset.index = i;

        if (label && label.returns) {
            const ret = label.returns[i];
            if (ret !== null && ret !== undefined && !Number.isNaN(ret)) {
                const isSuccess = label.task_completed === 1;
                const intensity = Math.max(0.18, Math.min(0.88, 0.25 + Math.max(0, 1 + ret) * 0.65));
                box.style.backgroundColor = isSuccess
                    ? `rgba(22, 163, 74, ${intensity.toFixed(2)})`
                    : `rgba(220, 38, 38, ${intensity.toFixed(2)})`;
            }
        }

        if (label && label.marked_timestep === i && label.task_completed !== -1) {
            box.classList.add(label.task_completed === 1 ? 'success' : 'fail');
        }
        if (isExpertFrame) box.classList.add('edited');
        if (label && label.invalidated) box.classList.add('invalidated');
        if (i === state.currentTimestep) box.classList.add('current');

        container.append(indicator, box, expertIndicator);
        fragment.appendChild(container);
    }
    timelineContainer.appendChild(fragment);

    const indexFromPointer = (e) => {
        const rect = timelineContainer.getBoundingClientRect();
        if (rect.width <= 0 || numFrames <= 0) return 0;
        const frac = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
        return Math.min(numFrames - 1, Math.floor(frac * numFrames));
    };

    timelineContainer.onpointerdown = (e) => {
        timelineDragging = true;
        timelineContainer.setPointerCapture?.(e.pointerId);
        const idx = indexFromPointer(e);
        jumpToFrame(idx, { scrollCarousel: true });
        positionTooltip(e.clientX, e.clientY, tooltipForTimelineFrame(idx, state.labels[filename]));
    };

    timelineContainer.onpointermove = (e) => {
        const idx = indexFromPointer(e);
        positionTooltip(e.clientX, e.clientY, tooltipForTimelineFrame(idx, state.labels[filename]));
        if (timelineDragging) {
            jumpToFrame(idx, { scrollCarousel: false });
        }
    };

    timelineContainer.onpointerup = (e) => {
        if (timelineDragging) {
            timelineDragging = false;
            timelineContainer.releasePointerCapture?.(e.pointerId);
            jumpToFrame(state.currentTimestep, { scrollCarousel: true });
        }
    };

    timelineContainer.onpointerleave = () => {
        if (!timelineDragging) hideGlobalTooltip();
    };

    requestAnimationFrame(() => {
        updateTimelinePlayhead(state.currentTimestep, numFrames);
        updateTelemetryReadout(state.currentTimestep);
    });
}

export function renderAll() {
    renderList();
    renderTasks();
    if (state.activeVideo) {
        updateHeaderStatus(state.activeVideo.filename);
        renderTimeline(state.activeVideo.frames, state.activeVideo.filename);
        renderCharts(state.activeVideo.filename);
        repaintCarousel();
        updateQuickLabelButtons();
    }
    renderRecapSidebar();
    updateSystemBadges();
    updatePipelineButtons();
}

export function initLayoutControls() {
    const searchInput = document.getElementById('video-search-input');
    if (searchInput) {
        searchInput.oninput = () => {
            state.searchQuery = searchInput.value;
            renderList();
        };
    }

    if (toggleInspectorBtn) {
        toggleInspectorBtn.onclick = () => {
            state.inspectorOpen = !state.inspectorOpen;
            updateUIVisibility();
        };
    }

    const shortcutsBtn = document.getElementById('shortcuts-btn');
    const shortcutsModal = document.getElementById('shortcuts-modal');
    if (shortcutsBtn && shortcutsModal) {
        shortcutsBtn.onclick = () => shortcutsModal.classList.toggle('hidden-element');
    }

    // Wire modal close buttons and backdrop clicks across all modals
    document.querySelectorAll('[data-close-modal]').forEach(btn => {
        btn.addEventListener('click', () => {
            const modalId = btn.dataset.closeModal;
            document.getElementById(modalId)?.classList.add('hidden-element');
        });
    });

    document.querySelectorAll('.modal').forEach(modal => {
        modal.addEventListener('click', (e) => {
            if (e.target === modal) modal.classList.add('hidden-element');
        });
    });
}
