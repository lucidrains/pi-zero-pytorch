import { state } from './state.js';
import { apiFetch } from './api.js';
import { jumpToFrame } from './player.js';
import { labelFrame, labelIntervention } from './labelling.js';
import { escapeHtml } from './utils.js';

// Virtualized filmstrip carousel: only renders a sliding window of frame cards
// around the visible center, keeping 1000+ frame trajectories snappy.
const CAROUSEL_RADIUS = 36;
const CAROUSEL_CARD_STEP = 140; // 132px card + 8px track gap

const carouselContainer = document.getElementById('carousel-container');
const carouselTrack = document.getElementById('carousel-track');

let carouselFrames = [];
let carouselWindowStart = 0;
let scrollRaf = null;
let fetchSequence = 0;
let framesAbort = null;

function windowStartFor(index, total) {
    return Math.min(
        Math.max(0, index - CAROUSEL_RADIUS),
        Math.max(0, total - 2 * CAROUSEL_RADIUS - 1),
    );
}

function makeSpacer(count) {
    const spacer = document.createElement('div');
    spacer.className = 'carousel-spacer';
    spacer.style.flexBasis = `${Math.max(0, count * CAROUSEL_CARD_STEP - 10)}px`;
    return spacer;
}

function buildFrameCard(frameUrl, index) {
    const filename = state.activeVideo ? state.activeVideo.filename : null;
    const label = filename ? state.labels[filename] : null;

    const card = document.createElement('div');
    card.className = 'frame-card';
    card.dataset.index = index;
    if (index === state.currentTimestep) {
        card.classList.add('current');
    }

    const isActiveSuccess = Boolean(label && label.task_completed === 1 && label.marked_timestep === index);
    const isActiveFail = Boolean(label && label.task_completed === 0 && label.marked_timestep === index);
    const isActiveIntervention = Boolean(label && label.expert_segment && label.expert_segment[index]);

    const dots = [];
    if (isActiveSuccess) dots.push('<span class="card-dot card-dot-success" title="Success"></span>');
    if (isActiveFail) dots.push('<span class="card-dot card-dot-fail" title="Failure"></span>');
    if (isActiveIntervention) dots.push('<span class="card-dot card-dot-expert" title="Expert"></span>');

    let framesHtml = '';
    if (Array.isArray(frameUrl)) {
        framesHtml = '<div class="frame-stack">';
        frameUrl.forEach((vUrl, vIdx) => {
            const vpName = escapeHtml(state.viewpointNames[vIdx] || `View ${vIdx}`);
            framesHtml += `
                <div class="view-container">
                    ${frameUrl.length > 1 ? `<span class="view-caption">${vpName}</span>` : ''}
                    <img src="${escapeHtml(vUrl || '')}" alt="T=${index} ${vpName}" loading="lazy">
                </div>
            `;
        });
        framesHtml += '</div>';
    } else {
        framesHtml = `
            <div class="view-container">
                <img src="${frameUrl || ''}" alt="Frame ${index}" loading="lazy">
            </div>
        `;
    }

    card.innerHTML = `
        <div class="frame-card-top">
            <span class="frame-index-tag">T=${index}</span>
            <span class="frame-card-dots">${dots.join('')}</span>
        </div>
        ${framesHtml}
        <div class="labeller-btns">
            <button type="button" class="btn btn-up${isActiveSuccess ? ' active' : ''}" title="Mark Success at T=${index}">✓</button>
            <button type="button" class="btn btn-down${isActiveFail ? ' active' : ''}" title="Mark Failure at T=${index}">✗</button>
            <button type="button" class="btn btn-star${isActiveIntervention ? ' active' : ''}" title="Mark Expert Intervention up to T=${index}">★</button>
        </div>
    `;

    const upBtn = card.querySelector('.btn-up');
    const downBtn = card.querySelector('.btn-down');
    const starBtn = card.querySelector('.btn-star');

    upBtn.onclick = (e) => {
        e.stopPropagation();
        labelFrame(filename, index, true, upBtn);
    };
    downBtn.onclick = (e) => {
        e.stopPropagation();
        labelFrame(filename, index, false, downBtn);
    };
    starBtn.onclick = (e) => {
        e.stopPropagation();
        labelIntervention(filename, index, starBtn);
    };
    card.onclick = () => jumpToFrame(index);
    return card;
}

export function repaintCarousel() {
    const frames = carouselFrames;
    if (frames.length === 0) return;

    const end = Math.min(frames.length, carouselWindowStart + 2 * CAROUSEL_RADIUS + 1);
    const fragment = document.createDocumentFragment();

    if (carouselWindowStart > 0) {
        fragment.appendChild(makeSpacer(carouselWindowStart));
    }
    for (let i = carouselWindowStart; i < end; i++) {
        fragment.appendChild(buildFrameCard(frames[i], i));
    }
    if (end < frames.length) {
        fragment.appendChild(makeSpacer(frames.length - end));
    }

    carouselTrack.innerHTML = '';
    carouselTrack.appendChild(fragment);
}

export function highlightCarouselFrame(index) {
    carouselTrack.querySelectorAll('.frame-card').forEach(card => {
        card.classList.toggle('current', Number(card.dataset.index) === index);
    });
}

export function centerCarouselOn(index) {
    const total = carouselFrames.length;
    if (total === 0) return;
    const start = windowStartFor(index, total);
    if (start !== carouselWindowStart) {
        carouselWindowStart = start;
        repaintCarousel();
    }
}

export function scrollToFrame(index) {
    centerCarouselOn(index);
    highlightCarouselFrame(index);
    let target = carouselTrack.querySelector(`.frame-card[data-index="${index}"]`);
    if (!target) target = carouselTrack.querySelector('.frame-card:last-child');
    if (target) {
        target.scrollIntoView({ behavior: 'auto', inline: 'center', block: 'nearest' });
    }
}

export function renderCarousel(frames) {
    carouselFrames = frames || [];
    if (carouselFrames.length === 0) {
        carouselTrack.innerHTML = '<div class="carousel-message">No frames available</div>';
        return;
    }
    carouselWindowStart = windowStartFor(state.currentTimestep, carouselFrames.length);
    repaintCarousel();
}

export function clearCarousel() {
    carouselFrames = [];
    carouselWindowStart = 0;
    carouselTrack.innerHTML = '';
}

export async function fetchFrames(filename) {
    if (framesAbort) framesAbort.abort();
    framesAbort = new AbortController();
    const seq = ++fetchSequence;
    carouselFrames = [];
    carouselWindowStart = 0;
    carouselTrack.innerHTML = '<div class="carousel-message"><div class="spinner" style="width:16px;height:16px;border-width:2px;"></div>Extracting preview frames…</div>';

    try {
        const data = await apiFetch(
            `/api/video/${encodeURIComponent(filename)}/frames`,
            { signal: framesAbort.signal },
        );
        if (seq !== fetchSequence) return;
        const maxFrames = state.activeVideo && state.activeVideo.filename === filename && state.activeVideo.frames > 0
            ? state.activeVideo.frames
            : data.frames.length;
        renderCarousel((data.frames || []).slice(0, maxFrames));
    } catch (err) {
        if (err && err.name === 'AbortError') return;
        if (seq !== fetchSequence) return;
        carouselTrack.innerHTML = '<div class="carousel-message">Unable to load preview frames</div>';
    }
}

export function initCarousel() {
    if (!carouselContainer) return;

    // Re-window virtualized cards smoothly when user drags the scrollbar manually
    carouselContainer.addEventListener('scroll', () => {
        if (carouselFrames.length <= 2 * CAROUSEL_RADIUS + 1) return;
        if (scrollRaf) return;
        scrollRaf = requestAnimationFrame(() => {
            scrollRaf = null;
            const centerPx = carouselContainer.scrollLeft + carouselContainer.clientWidth / 2;
            const approxIdx = Math.max(0, Math.min(carouselFrames.length - 1, Math.floor(centerPx / CAROUSEL_CARD_STEP)));
            const end = carouselWindowStart + 2 * CAROUSEL_RADIUS;
            const margin = 10;
            const newStart = windowStartFor(approxIdx, carouselFrames.length);
            if (Math.abs(newStart - carouselWindowStart) >= 12 &&
                ((approxIdx - carouselWindowStart < margin && carouselWindowStart > 0) ||
                (end - approxIdx < margin && end < carouselFrames.length - 1))) {
                const prevScroll = carouselContainer.scrollLeft;
                carouselWindowStart = newStart;
                repaintCarousel();
                carouselContainer.scrollLeft = prevScroll;
            }
        });
    }, { passive: true });

    // Translate vertical mouse-wheel into smooth horizontal scrolling on the filmstrip
    carouselContainer.addEventListener('wheel', (e) => {
        if (Math.abs(e.deltaY) > Math.abs(e.deltaX)) {
            carouselContainer.scrollLeft += e.deltaY;
            e.preventDefault();
        }
    }, { passive: false });
}
