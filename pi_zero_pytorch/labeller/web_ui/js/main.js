import { state } from './state.js';
import { initLabelling } from './labelling.js';
import { initPlayerControls } from './player.js';
import { initActions } from './actions.js';
import { initProprio } from './proprio.js';
import { initCarousel } from './carousel.js';
import { initChartResizeObserver } from './charts.js';
import { initTraining, fetchValueNetworks } from './training.js';
import { initRecap, fetchRecapState } from './recap.js';
import { initLayoutControls, updateUIVisibility } from './render.js';
import { fetchData, fetchSystemInfo, checkConversionStatus, hideLoadingOverlay } from './data.js';

hideLoadingOverlay();

initLayoutControls();
initLabelling();
initPlayerControls();
initCarousel();
initChartResizeObserver();
initActions();
initProprio();
initRecap();
initTraining();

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
