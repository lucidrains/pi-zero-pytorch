const toastContainer = document.getElementById('error-notification-container');

const TOAST_ICONS = {
    error: `<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"></circle><line x1="12" y1="8" x2="12" y2="12"></line><line x1="12" y1="16" x2="12.01" y2="16"></line></svg>`,
    success: `<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><path d="M22 11.08V12a10 10 0 1 1-5.93-9.14"></path><polyline points="22 4 12 14.01 9 11.01"></polyline></svg>`,
    info: `<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"></circle><line x1="12" y1="16" x2="12" y2="12"></line><line x1="12" y1="8" x2="12.01" y2="8"></line></svg>`,
};

export function showToast(message, type = 'info', durationMs = 4200) {
    const toast = document.createElement('div');
    toast.className = type === 'error' ? 'toast toast-error error-notification' : `toast toast-${type}`;

    const icon = document.createElement('span');
    icon.innerHTML = TOAST_ICONS[type] || TOAST_ICONS.info;
    icon.style.display = 'inline-flex';
    icon.style.flex = 'none';

    const text = document.createElement('span');
    text.className = 'toast-text';
    text.textContent = message;

    const closeBtn = document.createElement('button');
    closeBtn.className = 'toast-close';
    closeBtn.type = 'button';
    closeBtn.textContent = '×';
    closeBtn.setAttribute('aria-label', 'Dismiss');

    const dismiss = () => {
        if (toast.dataset.dismissing) return;
        toast.dataset.dismissing = 'true';
        toast.classList.add('fade-out');
        setTimeout(() => toast.remove(), 260);
    };
    closeBtn.onclick = dismiss;

    toast.append(icon, text, closeBtn);

    // Cap visible toast stack to 4 notifications
    while (toastContainer.children.length >= 4) {
        toastContainer.firstElementChild?.remove();
    }
    toastContainer.appendChild(toast);

    let timer = setTimeout(dismiss, durationMs);
    toast.addEventListener('mouseenter', () => clearTimeout(timer));
    toast.addEventListener('mouseleave', () => {
        timer = setTimeout(dismiss, 1800);
    });
}

export function showError(message) {
    showToast(message, 'error', 5200);
}

export function showSuccess(message) {
    showToast(message, 'success', 3200);
}

export function showInfo(message) {
    showToast(message, 'info', 3400);
}

export async function apiFetch(url, options = {}, btn = null) {
    const prevDisabled = btn ? btn.disabled : false;
    if (btn) {
        btn.classList.add('loading');
        btn.disabled = true;
    }
    try {
        const response = await fetch(url, options);
        if (!response.ok) {
            const errorData = await response.json().catch(() => ({}));
            const msg = errorData.error || errorData.detail || `HTTP error (${response.status})`;
            throw new Error(typeof msg === 'string' ? msg : JSON.stringify(msg));
        }
        return await response.json();
    } catch (error) {
        if (error && error.name === 'AbortError') {
            throw error;
        }
        console.error(`API Error (${url}):`, error);
        showError(error.message);
        throw error;
    } finally {
        if (btn) {
            btn.classList.remove('loading');
            btn.disabled = prevDisabled;
        }
    }
}

export function postJson(url, body = {}, btn = null) {
    return apiFetch(url, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(body),
    }, btn);
}
