const liveGroups = [
 ['optimization', 'Optimization'],
 ['force_history', 'Force history'],
 ['force_delta', 'Force delta'],
 ['force_monitor', 'Force monitor'],
 ['physics_details', 'Physics details'],
 ['physics_monitor', 'Physics monitor'],
 ['runtime', 'Runtime'],
 ['parity', 'Validation parity and bias'],
 ['field_maps', 'Held-out field error maps'],
 ['residual_maps', 'Momentum residual maps'],
 ['wall_profiles', 'Wall profiles'],
 ['wall_surface', 'Wall surface']
];

const colors = ['#0057e7', '#c44c00', '#7c26d9', '#00833e', '#d1193e', '#007a88', '#334155'];
const livePanels = new Map();
document.getElementById('liveCharts').innerHTML = liveGroups.map(([key, label]) =>
    `<section><div class="section-title"><h3>${label}</h3><span class="muted" id="chart-${key}-updated">Waiting for update</span></div>
      <div class="plot-grid" id="chart-${key}"></div></section>`).join('');

function axisValue(value, log) {
    if (!Number.isFinite(value) || (log && value <= 0)) return NaN;
    return log ? Math.log10(value) : value;
}

function axisBounds(seriesValues, log, {startAtZero = false} = {}) {
    let low = Infinity, high = -Infinity;
    for (const values of seriesValues) {
        if (!values.length) continue;
        let min = Math.min(...values), max = Math.max(...values);
        if (log && values.length >= 10) {
            // Keep sustained changes and each series' scale. Limit isolated extremes.
            const sorted = values.slice().sort((a, b) => a - b);
            const tail = Math.max(1, Math.floor(sorted.length * .02));
            min = Math.max(min, sorted[tail] - .5);
            max = Math.min(max, sorted[sorted.length - 1 - tail] + .5);
        }
        low = Math.min(low, min);
        high = Math.max(high, max);
    }
    if (!Number.isFinite(low)) return [0, 1];
    if (startAtZero) return [0, high > 0 ? high * 1.05 : 1];
    const padding = log ? Math.max(.05, (high - low) * .05, (0.5 - (high - low)) / 2)
        : (high - low) * .05 || Math.abs(low) * .05 || .5;
    return [!log && low >= 0 ? Math.max(0, low - padding) : low - padding, high + padding];
}

function tickLabel(value, log) {
    const raw = log ? 10 ** value : value;
    const magnitude = Math.abs(raw);
    return magnitude && (magnitude < .01 || magnitude >= 100000)
        ? raw.toExponential(1) : raw.toLocaleString(undefined, {maximumSignificantDigits: 4});
}

function paintChart(canvas, chart, history) {
    const {width, height} = canvas.getBoundingClientRect();
    if (!width || !height) return;
    const scale = window.devicePixelRatio || 1;
    canvas.width = Math.round(width * scale);
    canvas.height = Math.round(height * scale);
    const ctx = canvas.getContext('2d');
    ctx.scale(scale, scale);
    ctx.font = '11px system-ui';
    if (chart.kind === 'heatmap') {
        paintMap(ctx, width, height, chart);
        return;
    }
    const left = 72, top = 12, right = width - 24, bottom = height - 44;
    const xScale = value => axisValue(value, chart.x_log);
    const yScale = value => axisValue(value, chart.y_log);
    const epochAxis = chart.x_label === 'Epoch';
    const [xmin, xmax] = epochAxis ? [history.first_epoch, history.epoch] : axisBounds(
        chart.series.map(line => line.x.map(xScale).filter(Number.isFinite)), chart.x_log);
    const ys = chart.series.flatMap(line => [line.y, line.lower ?? [], line.upper ?? []])
        .map(values => values.map(yScale).filter(Number.isFinite));
    const [ymin, ymax] = axisBounds(ys, chart.y_log, {startAtZero: chart.y_label === 'Relative L2 (%)'});
    const x = value => xmax === xmin ? (left + right) / 2 : left + (xScale(value) - xmin) / (xmax - xmin) * (right - left);
    const y = value => bottom - (yScale(value) - ymin) / (ymax - ymin) * (bottom - top);
    ctx.fillStyle = '#334155';
    ctx.strokeStyle = '#dbe2ea';
    ctx.textAlign = 'right';
    ctx.textBaseline = 'middle';
    for (let i = 0; i <= 4; ++i) {
        const fraction = i / 4, py = bottom - fraction * (bottom - top);
        ctx.beginPath(); ctx.moveTo(left, py); ctx.lineTo(right, py); ctx.stroke();
        ctx.fillText(tickLabel(ymin + fraction * (ymax - ymin), chart.y_log), left - 7, py);
    }
    ctx.textAlign = 'center';
    const ticks = xmax === xmin ? 0 : width < 350 ? 2 : 4;
    for (let i = 0; i <= ticks; ++i) {
        const fraction = ticks ? i / ticks : .5, px = left + fraction * (right - left);
        const value = xmin + fraction * (xmax - xmin);
        ctx.fillText(epochAxis ? Math.round(value).toLocaleString() : tickLabel(value, chart.x_log), px, bottom + 12);
    }
    ctx.fillText(chart.x_label + (chart.x_log ? ' (log)' : ''), (left + right) / 2, height - 8);
    ctx.save();
    ctx.translate(12, (top + bottom) / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.fillText(chart.y_label + (chart.y_log ? ' (log)' : ''), 0, 0, bottom - top);
    ctx.restore();
    ctx.save();
    ctx.beginPath(); ctx.rect(left - 2, top - 2, right - left + 4, bottom - top + 4); ctx.clip();
    ctx.lineWidth = 1.75;
    chart.series.forEach((line, index) => {
        const color = colors[index % colors.length];
        ctx.strokeStyle = color;
        ctx.fillStyle = color;
        if (line.lower && line.upper) {
            ctx.globalAlpha = .16;
            let start = 0;
            while (start < line.x.length) {
                let end = start;
                while (end < line.x.length && [x(line.x[end]), y(line.lower[end]), y(line.upper[end])].every(Number.isFinite)) ++end;
                if (end > start) {
                    ctx.beginPath();
                    ctx.moveTo(x(line.x[start]), y(line.lower[start]));
                    for (let i = start + 1; i < end; ++i) ctx.lineTo(x(line.x[i]), y(line.lower[i]));
                    for (let i = end - 1; i >= start; --i) ctx.lineTo(x(line.x[i]), y(line.upper[i]));
                    ctx.closePath(); ctx.fill();
                }
                start = end + 1;
            }
            ctx.globalAlpha = 1;
        }
        if (!line.points) {
            let connected = false;
            ctx.beginPath();
            line.x.forEach((value, i) => {
                const px = x(value), py = y(line.y[i]);
                if (!Number.isFinite(px) || !Number.isFinite(py)) { connected = false; return; }
                if (connected) ctx.lineTo(px, py);
                else ctx.moveTo(px, py);
                connected = true;
            });
            ctx.stroke();
        }
        line.x.forEach((value, i) => {
            const px = x(value), py = y(line.y[i]);
            if (Number.isFinite(px) && Number.isFinite(py)) ctx.fillRect(px - 1, py - 1, 2, 2);
        });
    });
    ctx.restore();
}

function paintMap(ctx, width, height, chart) {
    const left = 60, top = 12, right = width - 64, bottom = height - 42;
    const [xmin, xmax] = chart.x_range, [ymin, ymax] = chart.y_range;
    const x = value => left + (value - xmin) / (xmax - xmin) * (right - left);
    const y = value => bottom - (value - ymin) / (ymax - ymin) * (bottom - top);
    const color = value => {
        const t = Math.max(0, Math.min(1, chart.scale === 'log'
            ? Math.log1p(999 * value / chart.color_max) / Math.log(1000) : value / chart.color_max));
        return `hsl(${260 - 210 * t} 85% ${15 + 45 * t}%)`;
    };
    const rows = chart.values.length, cols = chart.values[0].length;
    ctx.save();
    ctx.beginPath(); ctx.rect(left, top, right-left, bottom-top); ctx.clip();
    chart.values.forEach((row, j) => row.forEach((value, i) => {
        if (value == null || !Number.isFinite(value)) return;
        ctx.fillStyle = color(value);
        ctx.fillRect(left + i * (right-left)/cols, bottom - (j+1) * (bottom-top)/rows,
                     (right-left)/cols + .5, (bottom-top)/rows + .5);
    }));
    ctx.fillStyle = 'rgba(30,30,30,.3)';
    for (const [px, py] of chart.outline) ctx.fillRect(x(px), y(py), 1.5, 1.5);
    ctx.strokeStyle = '#222';
    for (const [px, py] of chart.hotspots) {
        ctx.beginPath(); ctx.arc(x(px), y(py), 2, 0, 2*Math.PI); ctx.stroke();
    }
    ctx.restore();
    ctx.fillStyle = '#334155'; ctx.strokeStyle = '#94a3b8'; ctx.strokeRect(left, top, right-left, bottom-top);
    ctx.textAlign = 'center'; ctx.textBaseline = 'top';
    const ticks = width < 350 ? 2 : 4;
    for (let i = 0; i <= ticks; ++i) ctx.fillText(tickLabel(xmin + (xmax-xmin)*i/ticks, false), left+(right-left)*i/ticks, bottom+3);
    ctx.fillText(chart.x_label, (left+right)/2, height-12);
    ctx.textAlign = 'right'; ctx.textBaseline = 'middle';
    for (let i = 0; i <= 4; ++i) ctx.fillText(tickLabel(ymin + (ymax-ymin)*i/4, false), left-5, bottom-(bottom-top)*i/4);
    ctx.save(); ctx.translate(12, (top+bottom)/2); ctx.rotate(-Math.PI/2); ctx.textAlign = 'center'; ctx.fillText(chart.y_label, 0, 0); ctx.restore();
    for (let i = 0; i < 80; ++i) {
        const fraction = i / 79;
        const value = chart.scale === 'log' ? chart.color_max * (Math.pow(1000, fraction)-1)/999 : chart.color_max * fraction;
        ctx.fillStyle = color(value); ctx.fillRect(right+8, bottom-(bottom-top)*(i+1)/80, 10, (bottom-top)/80+1);
    }
    ctx.fillStyle = '#334155'; ctx.textAlign = 'left'; ctx.fillText(tickLabel(chart.color_max, false), right+20, top+3); ctx.fillText('0', right+20, bottom-3);
}

const chartResize = new ResizeObserver(entries => {
    for (const {target} of entries) {
        const data = livePanels.get(target);
        if (data) paintChart(target, ...data);
    }
});

function updateLiveGroup(key, charts, payload) {
    const grid = document.getElementById('chart-' + key);
    if (grid.childElementCount !== charts.length) {
        for (const canvas of grid.querySelectorAll('canvas')) {
            chartResize.unobserve(canvas);
            livePanels.delete(canvas);
        }
        grid.replaceChildren();
        for (const chart of charts) {
            const panel = document.createElement('article');
            panel.className = 'plot-panel';
            const title = document.createElement('h3');
            title.textContent = chart.title;
            const canvas = document.createElement('canvas');
            canvas.className = 'live-chart';
            canvas.setAttribute('role', 'img');
            canvas.setAttribute('aria-label', chart.title);
            const legend = document.createElement('div');
            legend.className = 'chart-legend muted';
            panel.append(title, canvas, legend);
            grid.append(panel);
            chartResize.observe(canvas);
        }
    }
    charts.forEach((chart, index) => {
        const panel = grid.children[index];
        const canvas = panel.querySelector('canvas');
        livePanels.set(canvas, [chart, payload]);
        paintChart(canvas, chart, payload);
        const legend = panel.querySelector('.chart-legend');
        legend.replaceChildren(...chart.series.map((line, i) => {
            const entry = document.createElement('span');
            const swatch = document.createElement('i');
            swatch.style.backgroundColor = colors[i % colors.length];
            entry.append(swatch, line.label);
            return entry;
        }));
        if (!chart.series.length && chart.kind !== 'heatmap') legend.textContent = 'Waiting for measurements';
        if (chart.kind === 'heatmap') legend.textContent = chart.hotspots.length ? 'Rings: largest 1% of residuals' : 'Blank bins have no points';
    });
    document.getElementById('chart-' + key + '-updated').textContent =
        `Last updated at epoch ${payload.epoch.toLocaleString()} · ${new Date(payload.updated_at * 1000).toLocaleString()}`;
}

const lastChartUpdate = new Map();
async function refreshLiveCharts(file) {
    try {
        const response = await fetch(file, {cache: 'no-store'});
        if (!response.ok) return;
        const payload = await response.json();
        if ((lastChartUpdate.get(file) ?? 0) >= payload.updated_at) return;
        for (const [key, charts] of Object.entries(payload.groups)) updateLiveGroup(key, charts, payload);
        lastChartUpdate.set(file, payload.updated_at);
    } catch (error) {
        // A new run may not have published the chart data yet.
    }
}
