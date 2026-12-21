import { state } from './state.js';
import { playVideo } from './player.js';
import { openDashboard, openDatasetModal } from './dashboard.js';
import { openTaskModal } from './recap.js';
import {
    labelFrame,
    selectNextUnlabelled,
    undoLastAction,
    redoLastAction,
} from './labelling.js';
import { applyTheme } from './prefs.js';
import { rerenderVisibleCharts } from './charts.js';
import { setLeftRailTab, setInspectorTab, updateUIVisibility } from './render.js';
import { escapeHtml } from './utils.js';

const modal = document.getElementById('cmd-modal');
const input = document.getElementById('cmd-input');
const listEl = document.getElementById('cmd-list');

let filteredItems = [];
let activeIdx = 0;

function buildCommands() {
    const hasVideo = Boolean(state.activeVideo);
    const hasVideos = state.videos.length > 0;
    const isRecap = Boolean(state.recapState && state.recapState.enabled);

    const cmds = [
        {
            group: 'Actions',
            title: state.theme === 'dark' ? 'Switch to Light Mode' : 'Switch to Dark Mode',
            hint: 'Theme',
            run: () => applyTheme(state.theme === 'dark' ? 'light' : 'dark', { onThemeChange: () => rerenderVisibleCharts() }),
        },
        {
            group: 'Actions',
            title: 'Mount / Import Dataset',
            hint: 'Dataset',
            run: () => openDatasetModal(),
        },
        {
            group: 'Actions',
            title: 'Open RECAP Progress Dashboard & Export',
            hint: 'Progress',
            run: () => openDashboard(),
        },
        {
            group: 'Actions',
            title: 'Create New RECAP Task',
            hint: '+ Task',
            run: () => openTaskModal(),
        },
        {
            group: 'Actions',
            title: 'Keyboard Shortcuts',
            hint: '?',
            run: () => document.getElementById('shortcuts-modal')?.classList.remove('hidden-element'),
        },
    ];

    if (hasVideo) {
        cmds.unshift(
            {
                group: 'Labelling',
                title: 'Run Signals Pipeline (Returns · Value · Adv · Quantiles)',
                hint: 'Pipeline',
                run: () => document.getElementById('run-all-pipeline-btn')?.click(),
            },
            {
                group: 'Labelling',
                title: 'Mark Success at Current Frame',
                hint: 'S',
                run: () => labelFrame(state.activeVideo.filename, state.currentTimestep, true),
            },
            {
                group: 'Labelling',
                title: 'Mark Failure at Current Frame',
                hint: 'F',
                run: () => labelFrame(state.activeVideo.filename, state.currentTimestep, false),
            },
            {
                group: 'Labelling',
                title: 'Next Unlabelled Episode',
                hint: 'N',
                run: () => selectNextUnlabelled(),
            },
        );
    }

    if (state.canUndo) {
        cmds.push({
            group: 'Labelling',
            title: 'Undo Last Label Action',
            hint: 'Z',
            run: () => undoLastAction(),
        });
    }
    if (state.canRedo) {
        cmds.push({
            group: 'Labelling',
            title: 'Redo Label Action',
            hint: '⇧Z',
            run: () => redoLastAction(),
        });
    }

    if (hasVideos) {
        cmds.push(
            {
                group: 'Navigation',
                title: state.inspectorOpen ? 'Hide Inspector Panel' : 'Show Inspector Panel',
                hint: 'Inspector',
                run: () => {
                    state.inspectorOpen = !state.inspectorOpen;
                    updateUIVisibility();
                    requestAnimationFrame(() => rerenderVisibleCharts());
                },
            },
            {
                group: 'Navigation',
                title: 'Open Action Editor Tab',
                hint: 'Actions',
                run: () => {
                    state.inspectorOpen = true;
                    updateUIVisibility();
                    setInspectorTab('actions');
                },
            },
            {
                group: 'Actions',
                title: 'Train Distributional Value Critic',
                hint: 'Critic',
                run: () => document.getElementById('train-value-btn')?.click(),
            },
            {
                group: 'Actions',
                title: 'Export Labels & ReplayBuffer ZIP',
                hint: 'ZIP',
                run: () => document.getElementById('export-btn')?.click(),
            },
        );
    }

    if (isRecap) {
        cmds.push(
            {
                group: 'Navigation',
                title: 'Switch Left Rail to Pipeline',
                hint: 'Pipeline',
                run: () => setLeftRailTab('pipeline'),
            },
            {
                group: 'Navigation',
                title: 'Switch Left Rail to Episodes',
                hint: 'Episodes',
                run: () => setLeftRailTab('episodes'),
            },
        );
    }

    // Add loaded episodes for instant fuzzy jumping
    state.videos.forEach(video => {
        const lbl = state.labels[video.filename];
        const status = lbl && lbl.task_completed !== -1
            ? (lbl.task_completed === 1 ? '✓ Success' : '✗ Fail')
            : '○ Todo';
        cmds.push({
            group: 'Episodes',
            title: video.filename,
            hint: `${video.frames}f · ${status}`,
            run: () => {
                setLeftRailTab('episodes');
                playVideo(video);
            },
        });
    });

    return cmds;
}

function renderList() {
    if (!listEl) return;
    listEl.innerHTML = '';

    if (filteredItems.length === 0) {
        listEl.innerHTML = '<div class="cmd-empty">No matching commands or episodes</div>';
        return;
    }

    let lastGroup = null;
    filteredItems.forEach((item, idx) => {
        if (item.group !== lastGroup) {
            lastGroup = item.group;
            const grp = document.createElement('div');
            grp.className = 'cmd-group-label';
            grp.textContent = item.group;
            listEl.appendChild(grp);
        }

        const row = document.createElement('button');
        row.type = 'button';
        row.className = `cmd-item${idx === activeIdx ? ' active' : ''}`;
        row.innerHTML = `
            <span class="cmd-item-title">${escapeHtml(item.title)}</span>
            ${item.hint ? `<span class="cmd-item-hint">${escapeHtml(item.hint)}</span>` : ''}
        `;
        row.onmouseenter = () => {
            activeIdx = idx;
            listEl.querySelectorAll('.cmd-item').forEach((el, i) => el.classList.toggle('active', i === idx));
        };
        row.onclick = () => executeItem(item);
        listEl.appendChild(row);
    });
}

function executeItem(item) {
    closeCommandPalette();
    if (item && item.run) item.run();
}

function filterCommands(query) {
    const q = (query || '').trim().toLowerCase();
    const all = buildCommands();
    filteredItems = q
        ? all.filter(item =>
            item.title.toLowerCase().includes(q) ||
            item.group.toLowerCase().includes(q) ||
            (item.hint && item.hint.toLowerCase().includes(q))
        )
        : all;
    activeIdx = 0;
    renderList();
}

export function openCommandPalette() {
    if (!modal || !input) return;
    modal.classList.remove('hidden-element');
    input.value = '';
    filterCommands('');
    requestAnimationFrame(() => input.focus());
}

export function closeCommandPalette() {
    if (!modal) return;
    modal.classList.add('hidden-element');
}

export function initCommandPalette() {
    const triggerBtn = document.getElementById('cmd-palette-btn');
    if (triggerBtn) {
        triggerBtn.onclick = () => openCommandPalette();
    }

    if (input) {
        input.addEventListener('input', () => filterCommands(input.value));
        input.addEventListener('keydown', (e) => {
            if (e.key === 'ArrowDown') {
                e.preventDefault();
                if (filteredItems.length > 0) {
                    activeIdx = (activeIdx + 1) % filteredItems.length;
                    renderList();
                    listEl.querySelector('.cmd-item.active')?.scrollIntoView({ block: 'nearest' });
                }
            } else if (e.key === 'ArrowUp') {
                e.preventDefault();
                if (filteredItems.length > 0) {
                    activeIdx = (activeIdx - 1 + filteredItems.length) % filteredItems.length;
                    renderList();
                    listEl.querySelector('.cmd-item.active')?.scrollIntoView({ block: 'nearest' });
                }
            } else if (e.key === 'Enter') {
                e.preventDefault();
                if (filteredItems[activeIdx]) executeItem(filteredItems[activeIdx]);
            } else if (e.key === 'Escape') {
                e.preventDefault();
                closeCommandPalette();
            }
        });
    }

    document.addEventListener('keydown', (e) => {
        if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'k') {
            e.preventDefault();
            if (modal && !modal.classList.contains('hidden-element')) {
                closeCommandPalette();
            } else {
                openCommandPalette();
            }
        }
    });
}
