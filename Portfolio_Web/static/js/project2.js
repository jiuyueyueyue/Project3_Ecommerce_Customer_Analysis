/**
 * project2.js — NLU 意图识别页面逻辑
 * 输入文本 → 实时展示分类意图 + 置信度
 */

var currentThreshold = 0.3;

// === 初始化 ===
(function init() {
    checkModelHealth();
})();

function checkModelHealth() {
    apiFetch('/api/project2/health')
        .then(function(data) {
            var dot = $('statusDot');
            var text = $('statusText');

            if (data.model_loaded) {
                dot.className = 'status-dot loaded';
                text.textContent = '模型已加载 · ' + data.label_count + ' 个意图类别: ' + data.labels.join(', ');
                $('predictBtn').disabled = false;
            } else {
                dot.className = 'status-dot error';
                var msg = '模型未加载';
                if (data.error) msg += ' — ' + data.error;
                msg += '。请运行: ' + data.training_command;
                text.textContent = msg;
                $('predictBtn').disabled = true;
                showToast('模型未加载，请先训练模型', 'error');
            }
        })
        .catch(function() {
            $('statusDot').className = 'status-dot error';
            $('statusText').textContent = '无法连接服务';
            $('predictBtn').disabled = true;
        });
}

// === 阈值滑块 ===
function updateThreshold(value) {
    currentThreshold = parseFloat(value);
    $('thresholdValue').textContent = parseFloat(value).toFixed(2);
}

// === 预测意图 ===
function predictIntent(text) {
    var inputText = text || $('intentInput').value.trim();
    if (!inputText) {
        showToast('请输入用户问句', 'error');
        return;
    }

    if (!text) {
        $('intentInput').value = inputText;
    }

    $('predictBtn').disabled = true;
    $('predictBtn').textContent = '识别中...';

    apiPost('/api/project2/predict', {
        text: inputText,
        threshold: currentThreshold
    })
    .then(function(data) {
        if (data.error) {
            showToast(data.error, 'error');
            return;
        }
        renderResults(data);
    })
    .catch(function(err) {
        showToast('识别失败: ' + err.message, 'error');
    })
    .finally(function() {
        $('predictBtn').disabled = false;
        $('predictBtn').textContent = '识别意图';
    });
}

// === 示例测试 ===
function testExample(text) {
    $('intentInput').value = text;
    predictIntent(text);
}

// === 渲染结果 ===
function renderResults(data) {
    var results = data.results || [];
    var input = data.input || '';

    $('resultInput').textContent = '"' + input + '"';
    var listEl = $('resultsList');
    listEl.innerHTML = '';

    if (results.length === 0) {
        listEl.innerHTML = '<div style="text-align:center;color:var(--text-muted);padding:16px;">' +
            '当前阈值下未匹配到意图。请尝试降低置信度阈值。</div>';
    }

    results.forEach(function(r, idx) {
        var score = r.score || 0;
        var scorePct = (score * 100).toFixed(1);
        var scoreClass = score >= 0.7 ? 'high' : (score >= 0.4 ? 'medium' : 'low');
        var barWidth = (score * 100).toFixed(0);

        var action = r.action || {};
        var route = action.route || '';
        var target = action.target || '';
        var description = action.description || '';
        var priority = action.priority || 'normal';

        var card = document.createElement('div');
        card.className = 'result-card';

        var priorityBadge = '';
        if (priority === 'urgent') priorityBadge = ' 🔴紧急';
        else if (priority === 'high') priorityBadge = ' 🟡高优';

        card.innerHTML =
            '<div class="result-header">' +
                '<div>' +
                    '<span class="result-rank">#' + (idx + 1) + '</span> ' +
                    '<span class="result-label">' + escapeHtml(r.label || '未知') + '</span>' +
                    priorityBadge +
                '</div>' +
                '<span class="result-score ' + scoreClass + '">' + scorePct + '%</span>' +
            '</div>' +
            '<div class="confidence-bar-bg">' +
                '<div class="confidence-bar-fill ' + scoreClass + '" style="width:' + barWidth + '%"></div>' +
            '</div>' +
            (route ? '<div class="result-route">' +
                '<span class="route-badge route-' + escapeHtml(route) + '">' + escapeHtml(route) + '</span>' +
                ' → ' + escapeHtml(target) +
                '<br><small style="color:var(--text-muted)">' + escapeHtml(description) + '</small>' +
            '</div>' : '');

        listEl.appendChild(card);
    });

    $('resultsSection').style.display = 'block';
    $('resultsEmpty').style.display = 'none';
}
