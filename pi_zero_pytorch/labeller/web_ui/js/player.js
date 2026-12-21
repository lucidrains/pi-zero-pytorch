import { state, currentVideoIndex } from './state.js';
import {
    updateHeaderStatus,
    updateUIVisibility,
    renderTimeline,
    renderTasks,
    updateTimelinePlayhead,
    updateTelemetryReadout,
    updateQuickLabelButtons,
} from './render.js';
import { renderCharts, updateChartPlayheads } from './charts.js';
import { fetchFrames, scrollToFrame, highlightCarouselFrame } from './carousel.js';
import { scheduleActionFetch, hideActionEditor } from './actions.js';
import { fetchProprio } from './proprio.js';
import {
    labelFrame,
    labelIntervention,
    resetActiveEpisode,
    markSegmentStart,
    markSegmentEnd,
    undoLastAction,
    redoLastAction,
    selectNextUnlabelled,
} from './labelling.js';
import { writePref } from './prefs.js';

const currentFilename = document.getElementById('current-filename');
const currentFrames = document.getElementById('current-frames');
const frameReadout = document.getElementById('frame-readout');
const playPauseBtn = document.getElementById('play-pause-btn');
const iconPlay = document.getElementById('icon-play');
const iconPause = document.getElementById('icon-pause');
const playbackRateSelect = document.getElementById('playback-rate');
const instructionInput = document.getElementById('episode-instruction-input');

let pendingSeekIndex = null;

function mainPlayer() {
    return state.activePlayers[0] || document.getElementById('main-player');
}

function updatePlayPauseIcon(paused) {
    if (!iconPlay || !iconPause) return;
    iconPlay.classList.toggle('hidden-element', !paused);
    iconPause.classList.toggle('hidden-element', paused);
}

function updateFrameReadout(index) {
    const video = state.activeVideo;
    if (!video || !frameReadout) return;
    const player = mainPlayer();
    const curSec = player && Number.isFinite(player.currentTime) ? player.currentTime : 0;
    const durSec = player && Number.isFinite(player.duration) ? player.duration : 0;
    const timePart = durSec > 0
        ? `<span class="frame-readout-time"> · ${curSec.toFixed(2)}s / ${durSec.toFixed(2)}s</span>`
        : '';
    frameReadout.innerHTML = `T=${index} / ${Math.max(0, video.frames - 1)}${timePart}`;
}

function syncUIForTimestep(index, { scrollCarousel = false, fetchAction = true } = {}) {
    const video = state.activeVideo;
    if (!video) return;

    state.currentTimestep = index;
    updateFrameReadout(index);
    updateTimelinePlayhead(index, video.frames);
    updateTelemetryReadout(index);
    updateQuickLabelButtons();
    updateChartPlayheads(index);

    if (scrollCarousel) {
        scrollToFrame(index);
    } else {
        highlightCarouselFrame(index);
    }

    if (fetchAction) {
        scheduleActionFetch(video.filename, index);
    }
}

export function jumpToFrame(index, { scrollCarousel = true } = {}) {
    const video = state.activeVideo;
    if (!video || video.frames <= 0) return;
    const clamped = Math.max(0, Math.min(video.frames - 1, index));

    const player = mainPlayer();
    if (player && Number.isFinite(player.duration) && player.duration > 0) {
        const denom = Math.max(1, video.frames - 1);
        const seekTime = Math.min(player.duration - 0.001, Math.max(0, (clamped / denom) * player.duration));
        state.activePlayers.forEach(p => {
            p.seeking_sync = true;
            p.currentTime = seekTime;
            setTimeout(() => { p.seeking_sync = false; }, 60);
        });
        pendingSeekIndex = null;
    } else {
        pendingSeekIndex = clamped;
    }

    syncUIForTimestep(clamped, { scrollCarousel, fetchAction: true });
}

export function stepFrame(delta) {
    if (!state.activeVideo) return;
    const next = Math.min(state.activeVideo.frames - 1, Math.max(0, state.currentTimestep + delta));
    jumpToFrame(next, { scrollCarousel: true });
}

export function togglePlayback() {
    const player = mainPlayer();
    if (!player) return;
    if (player.paused) {
        state.activePlayers.forEach(p => p.play().catch(() => {}));
        updatePlayPauseIcon(false);
    } else {
        state.activePlayers.forEach(p => p.pause());
        updatePlayPauseIcon(true);
    }
}

function attachPrimaryPlayerListeners(player, video) {
    const syncTimestepFromVideo = () => {
        if (!state.activeVideo || state.activeVideo.filename !== video.filename) return;
        if (!Number.isFinite(player.duration) || player.duration <= 0) return;
        const frac = Math.max(0, Math.min(1, player.currentTime / player.duration));
        const frameIdx = Math.min(video.frames - 1, Math.round(frac * Math.max(0, video.frames - 1)));
        if (frameIdx !== state.currentTimestep) {
            syncUIForTimestep(frameIdx, { scrollCarousel: false, fetchAction: player.paused });
        } else {
            updateFrameReadout(frameIdx);
        }
    };

    player.addEventListener('loadedmetadata', () => {
        if (playbackRateSelect) {
            const rate = parseFloat(playbackRateSelect.value) || 1;
            state.activePlayers.forEach(p => { p.playbackRate = rate; });
        }
        if (pendingSeekIndex !== null) {
            const target = pendingSeekIndex;
            pendingSeekIndex = null;
            jumpToFrame(target, { scrollCarousel: false });
        } else {
            updateFrameReadout(state.currentTimestep);
        }
    });

    player.addEventListener('timeupdate', syncTimestepFromVideo);
    player.addEventListener('play', () => updatePlayPauseIcon(false));
    player.addEventListener('pause', () => {
        updatePlayPauseIcon(true);
        syncTimestepFromVideo();
        scheduleActionFetch(video.filename, state.currentTimestep);
    });
    player.addEventListener('ended', () => updatePlayPauseIcon(true));
}

function buildMultiViewPlayers(video, wrapper) {
    const grid = document.createElement('div');
    const gridClass = video.num_views <= 4 ? `views-${video.num_views}` : 'views-many';
    grid.className = `video-grid ${gridClass}`;

    const viewUrls = Array.isArray(video.view_urls) && video.view_urls.length === video.num_views
        ? video.view_urls
        : Array.from({ length: video.num_views }, (_, v) => `${video.url}.${v}.mp4`);

    for (let v = 0; v < video.num_views; v++) {
        const item = document.createElement('div');
        item.className = 'player-item';

        const vPlayer = document.createElement('video');
        if (v === 0) vPlayer.id = 'main-player';
        vPlayer.src = viewUrls[v];
        vPlayer.controls = false;
        vPlayer.muted = true;
        vPlayer.playsInline = true;
        vPlayer.style.cursor = 'pointer';
        vPlayer.title = 'Click to play / pause (Space)';
        vPlayer.onclick = () => togglePlayback();

        const label = document.createElement('div');
        label.className = 'player-label';
        label.textContent = state.viewpointNames[v] || `View ${v}`;

        item.append(label, vPlayer);
        grid.appendChild(item);
        state.activePlayers.push(vPlayer);
    }
    wrapper.appendChild(grid);

    const sync = (event) => {
        const target = event.target;
        if (target.seeking_sync) return;

        state.activePlayers.forEach(p => {
            if (p === target) return;
            if (event.type === 'play') p.play().catch(() => {});
            if (event.type === 'pause') p.pause();
            if (event.type === 'ratechange') p.playbackRate = target.playbackRate;
            if (event.type === 'timeupdate' || event.type === 'seeking') {
                if (Math.abs(p.currentTime - target.currentTime) > 0.12) {
                    p.seeking_sync = true;
                    p.currentTime = target.currentTime;
                    setTimeout(() => { p.seeking_sync = false; }, 50);
                }
            }
        });
    };

    state.activePlayers.forEach(p => {
        ['play', 'pause', 'seeking', 'timeupdate', 'ratechange'].forEach(ev => p.addEventListener(ev, sync));
        p.load();
    });

    attachPrimaryPlayerListeners(state.activePlayers[0], video);
    updatePlayPauseIcon(true);
}

export function playVideo(video, element = null) {
    state.activeVideo = video;
    state.currentTimestep = 0;
    state.segmentStart = null;
    pendingSeekIndex = null;

    const segStartLabel = document.getElementById('seg-start-label');
    if (segStartLabel) segStartLabel.textContent = '';

    document.querySelectorAll('.video-item').forEach(el => {
        el.classList.toggle('active', element ? el === element : el.dataset.filename === video.filename);
    });

    const wrapper = document.querySelector('.video-wrapper');
    wrapper.innerHTML = '';
    state.activePlayers = [];

    if (video.num_views > 1) {
        buildMultiViewPlayers(video, wrapper);
    } else {
        const vPlayer = document.createElement('video');
        vPlayer.id = 'main-player';
        vPlayer.src = (video.view_urls && video.view_urls[0]) || video.url;
        vPlayer.controls = false;
        vPlayer.muted = true;
        vPlayer.playsInline = true;
        vPlayer.style.cursor = 'pointer';
        vPlayer.title = 'Click to play / pause (Space)';
        vPlayer.onclick = () => togglePlayback();
        wrapper.appendChild(vPlayer);
        state.activePlayers = [vPlayer];
        vPlayer.load();
        attachPrimaryPlayerListeners(vPlayer, video);
        updatePlayPauseIcon(true);
    }

    currentFilename.textContent = video.filename;
    currentFilename.title = video.filename;
    currentFrames.textContent = `${video.frames} frames`;

    try {
        window.history.replaceState(null, '', `#ep=${encodeURIComponent(video.filename)}`);
    } catch {
        // Ignore history restrictions
    }

    if (instructionInput) {
        const lbl = state.labels[video.filename];
        instructionInput.value = (lbl && lbl.instruction) || video.instruction || '';
    }

    updateHeaderStatus(video.filename);
    updateUIVisibility();
    renderTimeline(video.frames, video.filename);
    renderCharts(video.filename);
    renderTasks();
    updateFrameReadout(0);
    updateQuickLabelButtons();

    hideActionEditor();
    if (video.frames > 0) {
        scheduleActionFetch(video.filename, 0);
    }
    fetchFrames(video.filename);
    fetchProprio(video.filename);
}

function selectAdjacentVideo(delta) {
    if (state.videos.length <= 1) return;
    const idx = currentVideoIndex();
    if (idx === -1) return;
    const nextIdx = (idx + delta + state.videos.length) % state.videos.length;
    playVideo(state.videos[nextIdx]);
}

export function initPlayerControls() {
    if (playPauseBtn) playPauseBtn.onclick = () => togglePlayback();
    document.getElementById('step-prev-btn').onclick = () => stepFrame(-1);
    document.getElementById('step-next-btn').onclick = () => stepFrame(1);

    if (playbackRateSelect) {
        playbackRateSelect.onchange = () => {
            const rate = parseFloat(playbackRateSelect.value) || 1;
            writePref('playbackRate', String(rate));
            state.activePlayers.forEach(p => { p.playbackRate = rate; });
        };
    }

    document.addEventListener('keydown', (e) => {
        const target = e.target;
        const inField = target && (
            target.tagName === 'INPUT' ||
            target.tagName === 'TEXTAREA' ||
            target.tagName === 'SELECT' ||
            target.isContentEditable
        );

        if (e.key === 'Escape') {
            document.querySelectorAll('.modal:not(.hidden-element)').forEach(m => m.classList.add('hidden-element'));
            return;
        }

        if (inField) return;

        // Cmd/Ctrl+Z and Cmd/Ctrl+Shift+Z work globally when no modal is open
        if ((e.metaKey || e.ctrlKey) && !e.altKey && e.key.toLowerCase() === 'z') {
            if (document.querySelector('.modal:not(.hidden-element)')) return;
            e.preventDefault();
            if (e.shiftKey) {
                redoLastAction();
            } else {
                undoLastAction();
            }
            return;
        }

        if (e.metaKey || e.ctrlKey || e.altKey) return;

        if (e.key === '?') {
            e.preventDefault();
            document.getElementById('shortcuts-modal')?.classList.toggle('hidden-element');
            return;
        }

        if (document.querySelector('.modal:not(.hidden-element)')) return;
        if (!state.activeVideo) return;

        switch (e.key) {
            case ' ':
                e.preventDefault();
                if (target && target.tagName === 'BUTTON') target.blur();
                togglePlayback();
                break;
            case 'ArrowLeft':
                e.preventDefault();
                stepFrame(e.shiftKey ? -10 : -1);
                break;
            case 'ArrowRight':
                e.preventDefault();
                stepFrame(e.shiftKey ? 10 : 1);
                break;
            case 'Home':
                e.preventDefault();
                jumpToFrame(0);
                break;
            case 'End':
                e.preventDefault();
                jumpToFrame(state.activeVideo.frames - 1);
                break;
            case 's':
            case 'S':
                labelFrame(state.activeVideo.filename, state.currentTimestep, true);
                break;
            case 'f':
            case 'F':
                labelFrame(state.activeVideo.filename, state.currentTimestep, false);
                break;
            case '[':
                markSegmentStart();
                break;
            case ']':
                markSegmentEnd();
                break;
            case 'i':
            case 'I':
                labelIntervention(state.activeVideo.filename, state.currentTimestep);
                break;
            case 'z':
                undoLastAction();
                break;
            case 'Z':
                redoLastAction();
                break;
            case 'r':
            case 'R':
                resetActiveEpisode();
                break;
            case 'j':
            case 'J':
                selectAdjacentVideo(1);
                break;
            case 'k':
            case 'K':
                selectAdjacentVideo(-1);
                break;
            case 'n':
            case 'N':
                selectNextUnlabelled();
                break;
        }
    });
}
