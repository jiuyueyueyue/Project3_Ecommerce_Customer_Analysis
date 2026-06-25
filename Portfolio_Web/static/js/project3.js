/**
 * project3.js — 智能客服对话页面逻辑
 * 多轮对话、会话管理、消息渲染
 */

var sessionId = '';
var isProcessing = false;
var isTransferred = false;

// === 初始化 ===
(function init() {
    checkChatHealth();
    // 生成随机用户 ID
    if (!sessionId) {
        sessionId = '';
    }
})();

function checkChatHealth() {
    apiFetch('/api/project3/health')
        .then(function(data) {
            if (data.status === 'ok') {
                $('chatStatus').innerHTML = '🤖 在线';
            } else {
                $('chatStatus').innerHTML = '⚠️ 异常';
            }
        })
        .catch(function() {
            $('chatStatus').innerHTML = '⚠️ 离线';
        });
}

// === 发送消息 ===
function sendMessage() {
    if (isProcessing || isTransferred) return;

    var input = $('chatInput');
    var message = input.value.trim();
    if (!message) return;

    isProcessing = true;
    input.disabled = true;
    $('sendBtn').disabled = true;
    $('sendBtn').textContent = '...';

    // 渲染用户消息
    appendMessage('user', message);
    input.value = '';

    // 移除空白提示
    var hint = $('chatEmptyHint');
    if (hint) hint.style.display = 'none';

    // 添加 bot 加载状态
    var loadingMsg = appendMessage('bot', '<span class="spinner"></span> 思考中...', true);

    apiPost('/api/project3/chat', {
        message: message,
        session_id: sessionId,
        user_id: 'demo_user'
    })
    .then(function(data) {
        // 移除加载消息
        removeMessage(loadingMsg);

        // 更新 session_id
        if (data.session_id) {
            sessionId = data.session_id;
            $('sessionId').textContent = sessionId;
        }

        // 渲染 bot 回复
        var metaHtml = '';
        if (data.intent && data.intent !== 'unknown') {
            metaHtml += '<span class="msg-intent-tag">意图: ' + escapeHtml(data.intent) + '</span>';
        }
        if (data.confidence && data.confidence > 0) {
            metaHtml += '<span>置信度: ' + (data.confidence * 100).toFixed(0) + '%</span>';
        }
        if (data.transfer_human) {
            metaHtml += '<span class="msg-transfer-tag">已转人工</span>';
        }
        appendMessage('bot', data.reply || '(系统未返回回复)', false, metaHtml);

        // 更新轮次
        if (data.turn_count !== undefined) {
            $('turnCount').textContent = data.turn_count;
        }

        // 转人工处理
        if (data.transfer_human) {
            handleTransfer(data.transfer_reason || '已转接人工客服');
        }

        // 合规拦截处理
        if (data.compliance_blocked) {
            appendMessage('system', '⚠️ 消息已被合规拦截，请遵守平台规范');
        }
    })
    .catch(function(err) {
        removeMessage(loadingMsg);
        appendMessage('system', '⚠️ 请求失败: ' + escapeHtml(err.message));
    })
    .finally(function() {
        isProcessing = false;
        input.disabled = false;
        $('sendBtn').disabled = false;
        $('sendBtn').textContent = '发送';
        input.focus();
    });
}

// === 快速问题 ===
function sendQuickQuestion(question) {
    $('chatInput').value = question;
    sendMessage();
}

// === 渲染消息 ===
function appendMessage(role, content, isTemp, metaHtml) {
    var container = $('chatMessages');
    var div = document.createElement('div');
    div.className = 'chat-msg ' + role;

    if (isTemp) {
        div.setAttribute('data-temp', '1');
    }

    var html = '';

    // Avatar
    if (role === 'bot') {
        html += '<div class="msg-avatar bot-avatar">🤖</div>';
    } else if (role === 'user') {
        html += '<div class="msg-avatar user-avatar">👤</div>';
    }

    // Bubble
    html += '<div class="msg-bubble">' + content + '</div>';
    div.innerHTML = html;

    container.appendChild(div);

    // 添加元数据行
    if (metaHtml && role === 'bot') {
        var metaDiv = document.createElement('div');
        metaDiv.className = 'msg-meta';
        metaDiv.innerHTML = metaHtml;
        container.appendChild(metaDiv);
    }

    // 滚动到底部
    container.scrollTop = container.scrollHeight;

    return div;
}

function removeMessage(el) {
    if (el && el.parentNode) {
        el.parentNode.removeChild(el);
    }
}

// === 转人工 ===
function handleTransfer(reason) {
    isTransferred = true;
    $('transferNotice').style.display = 'block';
    $('transferNotice').textContent = '⚠️ ' + reason + ' — 输入已禁用，请点击「重置会话」开始新对话';
    $('chatInput').disabled = true;
    $('sendBtn').disabled = true;
}

// === 重置会话 ===
function resetChat() {
    if (sessionId) {
        apiPost('/api/project3/reset', { session_id: sessionId })
            .catch(function() { /* 忽略重置请求的异常 */ });
    }

    sessionId = '';
    isTransferred = false;
    isProcessing = false;

    // 清空消息区
    var container = $('chatMessages');
    container.innerHTML = '';

    // 恢复空白提示
    var hint = document.createElement('div');
    hint.className = 'chat-empty-hint';
    hint.id = 'chatEmptyHint';
    hint.innerHTML = '<div class="chat-empty-icon">💬</div>' +
        '<p>欢迎使用 AIoT 电商智能客服</p>' +
        '<p class="chat-empty-sub">您可以尝试询问以下问题：</p>' +
        '<div class="quick-questions">' +
        '<button class="quick-q" onclick="sendQuickQuestion(\'如何申请退货退款？\')">如何申请退货退款？</button>' +
        '<button class="quick-q" onclick="sendQuickQuestion(\'我的订单什么时候发货？\')">我的订单什么时候发货？</button>' +
        '<button class="quick-q" onclick="sendQuickQuestion(\'我要投诉\')">我要投诉</button>' +
        '<button class="quick-q" onclick="sendQuickQuestion(\'快递到哪了？\')">快递到哪了？</button>' +
        '</div>';
    container.appendChild(hint);

    // 重置 UI 状态
    $('sessionId').textContent = '—';
    $('turnCount').textContent = '0';
    $('chatInput').disabled = false;
    $('sendBtn').disabled = false;
    $('transferNotice').style.display = 'none';
    $('chatInput').value = '';
    $('chatInput').focus();

    showToast('会话已重置', 'info');
}
