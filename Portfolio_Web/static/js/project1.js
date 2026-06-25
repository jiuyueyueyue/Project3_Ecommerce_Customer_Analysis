/**
 * project1.js — 数据清洗预处理流水线页面逻辑
 * CSV 上传 → 清洗分析 → 统计 + 图表展示
 */

var selectedFile = null;

// === 拖拽上传 ===
(function init() {
    var zone = $('uploadZone');
    if (!zone) return;

    zone.addEventListener('dragover', function(e) {
        e.preventDefault();
        zone.classList.add('dragover');
    });

    zone.addEventListener('dragleave', function(e) {
        e.preventDefault();
        zone.classList.remove('dragover');
    });

    zone.addEventListener('drop', function(e) {
        e.preventDefault();
        zone.classList.remove('dragover');
        var files = e.dataTransfer.files;
        if (files.length > 0) {
            handleFile(files[0]);
        }
    });

    zone.addEventListener('click', function() {
        $('fileInput').click();
    });
})();

// === 文件选择 ===
function handleFileSelect(event) {
    var files = event.target.files;
    if (files.length > 0) {
        handleFile(files[0]);
    }
}

function handleFile(file) {
    if (!file.name.toLowerCase().endsWith('.csv')) {
        showToast('仅支持 .csv 格式文件', 'error');
        return;
    }

    if (file.size > 50 * 1024 * 1024) {
        showToast('文件大小不能超过 50MB', 'error');
        return;
    }

    selectedFile = file;
    $('fileName').textContent = '📄 ' + file.name + ' (' + formatFileSize(file.size) + ')';
    $('uploadZone').style.display = 'none';
    $('uploadInfo').style.display = 'flex';
    $('datacleanEmpty').style.display = 'none';
}

function formatFileSize(bytes) {
    if (bytes < 1024) return bytes + ' B';
    if (bytes < 1024 * 1024) return (bytes / 1024).toFixed(1) + ' KB';
    return (bytes / (1024 * 1024)).toFixed(1) + ' MB';
}

function resetUpload() {
    selectedFile = null;
    $('fileInput').value = '';
    $('uploadZone').style.display = '';
    $('uploadInfo').style.display = 'none';
    $('uploadProgress').style.display = 'none';
    $('statsSection').style.display = 'none';
    $('chartsSection').style.display = 'none';
    $('datacleanEmpty').style.display = '';
}

// === 处理文件 ===
async function processFile() {
    if (!selectedFile) {
        showToast('请先选择文件', 'error');
        return;
    }

    // 显示进度条
    $('uploadInfo').style.display = 'none';
    $('uploadProgress').style.display = 'block';
    $('statsSection').style.display = 'none';
    $('chartsSection').style.display = 'none';

    updateProgress(10, '正在上传...');

    var formData = new FormData();
    formData.append('file', selectedFile);

    try {
        updateProgress(30, '正在清洗数据...');

        var resp = await fetch('/api/project1/upload', {
            method: 'POST',
            body: formData
        });

        updateProgress(70, '正在统计分析...');

        var data = await resp.json();

        if (!resp.ok) {
            throw new Error(data.error || '处理失败');
        }

        updateProgress(100, '处理完成！');

        // 渲染统计
        if (data.stats) {
            renderStats(data.stats, data.clean_row_count);
        }

        // 渲染图表
        if (data.charts && data.charts.length > 0) {
            renderCharts(data.charts);
        }

        showToast('数据处理完成！清洗后 ' + data.clean_row_count + ' 条记录', 'success');

    } catch (err) {
        showToast('处理失败: ' + err.message, 'error');
        updateProgress(0, '处理失败');
    }

    // 隐藏进度条
    setTimeout(function() {
        $('uploadProgress').style.display = 'none';
    }, 1500);
}

function updateProgress(pct, text) {
    $('progressFill').style.width = pct + '%';
    $('progressText').textContent = text + ' (' + pct + '%)';
}

// === 渲染统计 ===
function renderStats(stats, cleanRowCount) {
    var grid = $('statsGrid');
    grid.innerHTML = '';

    // 汇总统计卡片
    var totalRaw = 0;
    var totalClean = cleanRowCount || 0;

    Object.keys(stats).forEach(function(key) {
        var inner = stats[key];
        Object.keys(inner).forEach(function(subKey) {
            totalRaw += inner[subKey] || 0;
        });
    });

    var cards = [
        { label: '数据类别', value: Object.keys(stats).length + ' 类' },
        { label: '原始条目', value: totalRaw.toLocaleString() },
        { label: '清洗后', value: totalClean.toLocaleString() },
        { label: '清洗率', value: totalRaw > 0 ? ((totalClean / totalRaw) * 100).toFixed(1) + '%' : '—' },
    ];

    cards.forEach(function(c) {
        var card = document.createElement('div');
        card.className = 'stat-card';
        card.innerHTML = '<div class="stat-value">' + c.value + '</div><div class="stat-label">' + c.label + '</div>';
        grid.appendChild(card);
    });

    // 按类别展示分布
    Object.keys(stats).forEach(function(key) {
        var inner = stats[key];
        Object.keys(inner).forEach(function(subKey) {
            var count = inner[subKey];
            var card = document.createElement('div');
            card.className = 'stat-card';
            card.innerHTML = '<div class="stat-value">' + count.toLocaleString() + '</div><div class="stat-label">' + key + ' · ' + subKey + '</div>';
            grid.appendChild(card);
        });
    });

    $('statsSection').style.display = 'block';
}

// === 渲染图表 ===
function renderCharts(chartFiles) {
    var grid = $('chartsGrid');
    grid.innerHTML = '';

    chartFiles.forEach(function(filename) {
        var card = document.createElement('div');
        card.className = 'chart-card';

        var img = document.createElement('img');
        img.src = '/static/img/' + filename;
        img.alt = filename;
        img.loading = 'lazy';
        img.onerror = function() {
            // 尝试从 /charts/ 路由获取
            img.src = '/charts/' + filename;
        };

        card.appendChild(img);
        card.appendChild(document.createElement('p')).textContent = filename;
        grid.appendChild(card);
    });

    $('chartsSection').style.display = 'block';
}
