import { state } from './state.js';

const PREFIX = 'recap_studio.';

export function readPref(key, fallback = null) {
    try {
        const raw = window.localStorage.getItem(`${PREFIX}${key}`);
        if (raw === null) return fallback;
        return JSON.parse(raw);
    } catch {
        return fallback;
    }
}

export function writePref(key, value) {
    try {
        window.localStorage.setItem(`${PREFIX}${key}`, JSON.stringify(value));
    } catch {
        // Ignore storage quota or private-mode restrictions
    }
}

export function applyTheme(theme, { persist = true, onThemeChange = null } = {}) {
    const normalized = theme === 'dark' ? 'dark' : 'light';
    state.theme = normalized;
    document.documentElement.dataset.theme = normalized;

    const sunIcon = document.getElementById('icon-theme-sun');
    const moonIcon = document.getElementById('icon-theme-moon');
    const themeBtn = document.getElementById('theme-toggle-btn');

    if (sunIcon && moonIcon) {
        // In dark mode show sun (click to switch to light); in light mode show moon
        sunIcon.classList.toggle('hidden-element', normalized !== 'dark');
        moonIcon.classList.toggle('hidden-element', normalized === 'dark');
    }
    if (themeBtn) {
        themeBtn.title = normalized === 'dark' ? 'Switch to Light Mode' : 'Switch to Dark Mode';
        themeBtn.setAttribute('aria-pressed', String(normalized === 'dark'));
    }

    if (persist) writePref('theme', normalized);
    if (onThemeChange) onThemeChange(normalized);
}

export function hydratePreferences() {
    const savedTheme = readPref('theme', 'light');
    applyTheme(savedTheme, { persist: false });

    const savedInspector = readPref('inspectorOpen', true);
    if (typeof savedInspector === 'boolean') {
        state.inspectorOpen = savedInspector;
    }

    const savedAutoAdvance = readPref('autoAdvance', false);
    if (typeof savedAutoAdvance === 'boolean') {
        state.autoAdvance = savedAutoAdvance;
        const toggle = document.getElementById('auto-advance-toggle');
        if (toggle) toggle.checked = savedAutoAdvance;
    }

    const savedSort = readPref('sortMode', 'name');
    if (typeof savedSort === 'string') {
        state.sortMode = savedSort;
        const sortSelect = document.getElementById('rollout-sort-select');
        if (sortSelect) sortSelect.value = savedSort;
    }

    const savedRate = readPref('playbackRate', '1');
    const rateSelect = document.getElementById('playback-rate');
    if (rateSelect && savedRate) {
        rateSelect.value = String(savedRate);
    }
}
