/**
 * main.js — 共享工具函数
 * AIoT 电商智能客服作品集
 */

// === 导航栏移动端切换 ===
function toggleNav() {
    const links = document.querySelector('.nav-links');
    if (links) {
        links.classList.toggle('open');
    }
}

// 点击导航栏外部关闭
document.addEventListener('click', function(e) {
    const nav = document.querySelector('.navbar');
    const links = document.querySelector('.nav-links');
    if (links && links.classList.contains('open') && !nav.contains(e.target)) {
        links.classList.remove('open');
    }
});

// === Toast 通知 ===
function showToast(message, type) {
    type = type || 'info';
    var container = document.querySelector('.toast-container');
    if (!container) {
        container = document.createElement('div');
        container.className = 'toast-container';
        document.body.appendChild(container);
    }

    var toast = document.createElement('div');
    toast.className = 'toast ' + type;
    toast.textContent = message;
    container.appendChild(toast);

    setTimeout(function() {
        toast.style.opacity = '0';
        toast.style.transition = 'opacity 0.3s';
        setTimeout(function() {
            if (toast.parentNode) toast.parentNode.removeChild(toast);
        }, 300);
    }, 3000);
}

// === 通用 API 请求封装 ===
async function apiFetch(url, options) {
    options = options || {};
    try {
        var resp = await fetch(url, options);
        var data = await resp.json();
        if (!resp.ok) {
            throw new Error(data.error || ('HTTP ' + resp.status));
        }
        return data;
    } catch (err) {
        showToast(err.message, 'error');
        throw err;
    }
}

// === 通用 POST JSON 封装 ===
async function apiPost(url, body) {
    return apiFetch(url, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(body)
    });
}

// === 获取元素文本内容的安全方法 ===
function $(id) { return document.getElementById(id); }

// === 转义 HTML ===
function escapeHtml(str) {
    var div = document.createElement('div');
    div.appendChild(document.createTextNode(str));
    return div.innerHTML;
}
