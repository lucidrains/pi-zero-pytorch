import { state } from './state.js';
import { hydratePreferences } from './prefs.js';
import { connectStudioSocket, onStudioEvent } from './ws.js';
import { initCommandPalette } from './command_palette.js';
import { initLabelling } from './labelling.js';
import { initPlayerControls } from './player.js';
import { initActions } from './actions.js';
import { initProprio } from './proprio.js';
import { initCarousel } from './carousel.js';
import { initChartResizeObserver } from './charts.js';
import { initTraining, fetchValueNetworks } from './training.js';
import { initRecap, fetchRecapState } from './recap.js';
import { initDashboardAndDatasets } from './dashboard.js';
import { initLayoutControls, updateUIVisibility, updateLiveStatusPill } from './render.js';
import { fetchData, fetchSystemInfo, checkConversionStatus, hideLoadingOverlay } from './data.js';

hideLoadingOverlay();
hydratePreferences();

initLayoutControls();
initCommandPalette();
initLabelling();
initPlayerControls();
initCarousel();
initChartResizeObserver();
initActions();
initProprio();
initRecap();
initTraining();
initDashboardAndDatasets();

onStudioEvent('connection', () => updateLiveStatusPill());
onStudioEvent('job_update', () => updateLiveStatusPill());
onStudioEvent('snapshot', () => updateLiveStatusPill());
connectStudioSocket();

updateUIVisibility();

async function initialize() {
    await Promise.all([fetchRecapState(), fetchSystemInfo()]);

    if (state.recapState && state.recapState.enabled) {
        hideLoadingOverlay();
        updateUIVisibility();
        await fetchValueNetworks();
        await fetchData();
        return;
    }

    checkConversionStatus();
    fetchValueNetworks();
}

initialize();
