import { state } from './state.js';

const listeners = new Map();
let socket = null;
let reconnectAttempt = 0;
let reconnectTimer = null;
let heartbeatTimer = null;

export function onStudioEvent(type, handler) {
    if (!listeners.has(type)) listeners.set(type, new Set());
    listeners.get(type).add(handler);
    return () => listeners.get(type)?.delete(handler);
}

function emit(type, payload) {
    const set = listeners.get(type);
    if (!set) return;
    set.forEach(fn => {
        try {
            fn(payload);
        } catch (err) {
            console.error(`Studio event listener error (${type}):`, err);
        }
    });
}

function clearTimers() {
    if (reconnectTimer) {
        clearTimeout(reconnectTimer);
        reconnectTimer = null;
    }
    if (heartbeatTimer) {
        clearInterval(heartbeatTimer);
        heartbeatTimer = null;
    }
}

function scheduleReconnect() {
    if (reconnectTimer) return;
    const delayMs = Math.min(15000, 1000 * Math.pow(1.8, reconnectAttempt));
    reconnectAttempt = Math.min(reconnectAttempt + 1, 6);
    reconnectTimer = setTimeout(() => {
        reconnectTimer = null;
        connectStudioSocket();
    }, delayMs);
}

export function connectStudioSocket() {
    clearTimers();

    const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
    const ws = new WebSocket(`${protocol}//${window.location.host}/ws/training`);
    socket = ws;

    ws.onopen = () => {
        reconnectAttempt = 0;
        state.wsConnected = true;
        emit('connection', { connected: true });

        heartbeatTimer = setInterval(() => {
            if (ws.readyState === WebSocket.OPEN) {
                try {
                    ws.send('{"type":"ping"}');
                } catch {
                    // Closed mid-heartbeat
                }
            }
        }, 20000);
    };

    ws.onmessage = (event) => {
        try {
            const msg = JSON.parse(event.data);
            if (!msg || !msg.type || msg.type === 'pong') return;

            if (msg.type === 'snapshot') {
                state.activeJob = msg.active_job || null;
                emit('snapshot', msg);
                if (msg.active_job) emit('job_update', { job: msg.active_job });
                if (msg.training_state && msg.training_state.is_training) {
                    emit('training_update', { state: msg.training_state });
                }
                return;
            }

            if (msg.type === 'job_update') {
                state.activeJob = (msg.job && msg.job.status === 'running') ? msg.job : null;
            }

            emit(msg.type, msg);
        } catch {
            // Ignore malformed socket frames
        }
    };

    ws.onerror = () => {
        // onclose handles reconnect cleanly
    };

    ws.onclose = () => {
        if (socket === ws) socket = null;
        clearTimers();
        state.wsConnected = false;
        emit('connection', { connected: false });
        scheduleReconnect();
    };
}
