(() => {
  const get = (id) => document.getElementById(id);
  const cards = [];
  let deviceSignature;
  const metricNames = ['cpu', 'gpu', 'memory', 'vram', 'npu'];
  const units = {second: '秒', minute: '分钟', hour: '小时'};
  const clock = new Intl.DateTimeFormat('zh-CN', {hour: '2-digit', minute: '2-digit', second: '2-digit', hour12: false});
  const recordTime = new Intl.DateTimeFormat('zh-CN', {month: '2-digit', day: '2-digit', hour: '2-digit', minute: '2-digit', hour12: false});
  const algorithmTime = new Intl.DateTimeFormat('zh-CN', {
    month: '2-digit', day: '2-digit', hour: '2-digit', minute: '2-digit', second: '2-digit', hour12: false,
  });
  let algorithmUntil = null;
  let historySpan = 'minute';
  let historyPage = 1;
  let historyPages = 0;
  let request;
  let sequence = 0;

  const percent = (value) => value == null ? '—' : value.toFixed(1) + '%';
  const live = () => location.hash === '#performance';
  const algorithm = () => location.hash === '#performance/algorithm';
  const history = () => algorithm() || location.hash === '#performance/history';

  function notify(message = '') {
    const node = get('performance-error');
    node.hidden = !message;
    node.textContent = message;
  }

  function activeButton(container, span) {
    for (const button of container.querySelectorAll('[data-span]')) {
      button.setAttribute('aria-pressed', String(button.dataset.span === span));
    }
  }

  function size(bytes) {
    return bytes == null ? '—' : (bytes / 2 ** 30).toFixed(1) + ' GiB';
  }

  function capacity(used, total) {
    return total == null ? '' : size(used) + ' / ' + size(total);
  }

  function syncDeviceCards(devices, npu) {
    const signature = JSON.stringify([devices.map(({id}) => id), npu?.cores.map(({id}) => id) ?? null]);
    if (signature === deviceSignature) return;
    deviceSignature = signature;
    for (const card of cards.filter((item) => item.element.dataset.device)) {
      observer.unobserve(card.canvas);
      card.element.remove();
      cards.splice(cards.indexOf(card), 1);
    }
    const definitions = devices.flatMap((device, index) => {
      const suffix = devices.length > 1 ? ' · GPU ' + (index + 1) : '';
      return [
        {key: 'gpu:' + device.id, label: 'GPU 使用率' + suffix, kind: 'gpu', id: device.id},
        {key: 'vram-used:' + device.id, label: (device.shared ? 'GPU 共享内存占用' : '显存占用') + suffix, kind: 'vram', id: device.id},
      ];
    });
    if (!devices.length && !npu) definitions.push(
      {key: 'gpu', label: 'GPU 使用率', kind: 'gpu', id: 'unavailable'},
      {key: 'vram-used:unavailable', label: '显存占用', kind: 'vram', id: 'unavailable'},
    );
    if (npu) {
      definitions.push({key: 'npu', label: 'NPU 使用率', kind: 'npu', id: 'rockchip'});
      for (const core of npu.cores) definitions.push(
        {key: 'npu:' + core.id, label: 'NPU 使用率 · ' + core.name, kind: 'npu', id: core.id},
      );
    }
    for (const [index, definition] of definitions.entries()) {
      const element = get('performance-device-card').content.firstElementChild.cloneNode(true);
      element.dataset.metric = definition.key;
      element.dataset.kind = definition.kind;
      element.dataset.device = definition.id;
      const title = element.querySelector('h2');
      title.id = 'device-metric-title-' + index;
      title.textContent = definition.label;
      element.setAttribute('aria-labelledby', title.id);
      element.querySelector('canvas').setAttribute('aria-label', title.textContent + '趋势图，用左右方向键查看采样点');
      element.querySelector('.metric-switch').setAttribute('aria-label', title.textContent + '时间跨度');
      get('performance-charts').append(element);
      bindCard(element);
    }
  }

  function describe(card, data) {
    const {metric, kind, device: key} = card.element.dataset;
    const hardware = data.hardware;
    if (!hardware && data.latest) return '服务端未返回硬件配置，请重启新版 Web 服务';
    if (metric === 'cpu') return hardware?.cpu_model || (data.latest ? 'CPU 型号不可用' : '等待采样');
    if (metric === 'memory' || kind === 'ram') return capacity(hardware?.memory_used_bytes, hardware?.memory_total_bytes)
      || (data.latest ? '内存容量不可用' : '等待采样');
    if (kind === 'npu') {
      if (hardware?.npu?.usage == null) return 'NPU 数据不可读取，请检查 Rockchip 采样服务';
      return metric === 'npu' ? hardware.npu.name + ' · 最繁忙核心'
        : hardware.npu.name + ' · ' + (hardware.npu.cores.find((item) => item.id === key)?.name || '');
    }
    const device = hardware?.gpus.find((item) => item.id === key);
    if (!device) return data.gpu_label;
    if (kind === 'gpu') return device.name + (device.usage == null ? ' · 占用率不可用' : '');
    if (device.shared) return device.name + (device.used_bytes == null
      ? ' · 共享内存用量不可用' : ' · 驱动报告的共享内存用量');
    return device.name + ' · ' + (capacity(device.used_bytes, device.total_bytes) || '显存数据不可用');
  }

  const usesBytes = (card) => ['ram', 'vram'].includes(card.element.dataset.kind);
  const chartInset = (card) => usesBytes(card) ? 61 : 42;

  function graph(card) {
    const {canvas, points} = card;
    const {clientWidth: width, clientHeight: height} = canvas;
    if (width < 64 || !height) return;
    const ratio = window.devicePixelRatio || 1;
    canvas.width = Math.round(width * ratio);
    canvas.height = Math.round(height * ratio);
    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
    const style = getComputedStyle(card.element);
    const token = (name) => style.getPropertyValue(name).trim();
    const left = chartInset(card), right = width - 4, top = 12, bottom = height - 26;
    const pointCount = points.length || (card.span === 'hour' ? 24 : 60);
    const x = (index) => left + index / Math.max(1, pointCount - 1) * (right - left);
    const absolute = usesBytes(card);
    const read = (point) => point?.[card.element.dataset.metric];
    const valueOf = (point) => typeof point === 'number' ? point : point?.mean;
    const max = absolute ? Math.max(card.capacity || 0, 2 ** 30,
      ...points.map((point) => valueOf(read(point)) || 0)) : 100;
    const format = absolute ? size : percent;
    const y = (value) => bottom - value / max * (bottom - top);
    ctx.font = '11px ' + token('--font-ui');
    ctx.fillStyle = token('--color-muted');
    ctx.strokeStyle = token('--color-divider');
    ctx.textAlign = 'right';
    ctx.textBaseline = 'middle';
    for (const fraction of [1, .75, .5, .25, 0]) {
      const value = fraction * max;
      const line = y(value);
      ctx.beginPath();
      ctx.moveTo(left, line);
      ctx.lineTo(right, line);
      ctx.stroke();
      ctx.fillText(absolute ? size(value) : value + '%', left - 7, line);
    }
    const unit = units[card.span];
    ctx.textBaseline = 'alphabetic';
    for (const fraction of [0, 1 / 3, 2 / 3, 1]) {
      const index = Math.round(fraction * (pointCount - 1));
      const label = fraction === 1 ? '现在' : (pointCount - 1 - index) + unit + '前';
      ctx.textAlign = fraction === 0 ? 'left' : fraction === 1 ? 'right' : 'center';
      ctx.fillText(label, x(index), height - 5);
    }
    ctx.strokeStyle = ctx.fillStyle = token('--metric-color');
    ctx.lineWidth = 2;
    ctx.beginPath();
    let connected = false;
    points.forEach((point, index) => {
      const value = valueOf(read(point));
      if (value == null) {
        connected = false;
      } else if (connected) {
        ctx.lineTo(x(index), y(value));
      } else {
        ctx.moveTo(x(index), y(value));
        connected = true;
      }
    });
    ctx.stroke();
    points.forEach((point, index) => {
      const value = valueOf(read(point));
      if (value == null || (valueOf(read(points[index - 1])) != null && index !== card.selected)) return;
      ctx.beginPath();
      ctx.arc(x(index), y(value), index === card.selected ? 4 : 2, 0, 2 * Math.PI);
      ctx.fill();
    });
    const point = card.selected == null ? null : points[card.selected];
    card.tooltip.hidden = !point;
    if (point) {
      const metric = read(point);
      const text = clock.format(point.at * 1000) + ' · ' + format(valueOf(metric))
        + (metric?.peak == null ? '' : ' · 峰值 ' + format(metric.peak));
      card.tooltip.textContent = text;
      card.tooltip.style.left = Math.max(0, Math.min(width - card.tooltip.offsetWidth, x(card.selected) - 40)) + 'px';
      if (document.activeElement === canvas && card.reader.textContent !== text) card.reader.textContent = text;
    }
  }

  async function api(path, signal) {
    const response = await window.HawkeyeAuth.request(path, {signal});
    if (!response.ok) throw new Error('暂时无法加载性能数据');
    return response.json();
  }

  function renderReviews(metrics) {
    const panel = get('review-performance');
    const rows = [];
    for (const review of Object.values(metrics || {})) {
      const title = document.createElement('strong');
      title.textContent = review.device + ' · 最近一次复核 ' + review.seconds.toFixed(2) + ' 秒';
      if (review.depth_device) title.textContent += ' · 深度 ' + review.depth_device + ' · 场景线程 ' + review.scene_workers;
      if (review.peak_bytes) title.textContent += ' · 峰值预留显存 ' + size(review.peak_bytes);
      rows.push(title);
      const calls = review.calls;
      if (!calls) continue;
      for (const [name, label] of [['seg', '实例分割'], ['parts_batch', '人体解析'], ['depth_forward', '深度估计']]) {
        const samples = calls[name + '_samples'];
        const seconds = review.seconds_by_stage['review_' + name];
        if (!samples || !seconds) continue;
        const batches = calls[name + '_batches'];
        const line = document.createElement('div');
        line.textContent = label + ' · ' + seconds.toFixed(2) + ' 秒 · ' + batches + ' 批 · 平均每批 ' +
          (samples / batches).toFixed(1) + ' 个样本 · ' + (samples / seconds).toFixed(1) + ' 样本/秒';
        rows.push(line);
      }
      if (calls.cache_requests) {
        const detail = document.createElement('div');
        detail.textContent = '解码缓存命中率 ' + percent(100 * (calls.cache_hits || 0) / calls.cache_requests) +
          ' · 降级 ' + ((calls.batch_retries || 0) + (calls.review_schp_batch_fallback || 0)) + ' 次';
        rows.push(detail);
      }
    }
    panel.hidden = !rows.length;
    panel.replaceChildren(...rows);
  }

  async function loadLive(signal, ticket) {
    const groups = new Map();
    for (const card of cards) {
      if (!groups.has(card.span)) groups.set(card.span, []);
      groups.get(card.span).push(card);
    }
    const results = await Promise.allSettled(Array.from(groups, async ([span, group]) => {
      let data;
      try {
        data = await api('/api/performance/live?span=' + span, signal);
      } catch (error) {
        if (ticket === sequence && !signal.aborted) {
          for (const card of group) card.element.querySelector('.metric-value').textContent = '—';
        }
        throw error;
      }
      if (ticket !== sequence || signal.aborted || !live()) return true;
      renderReviews(data.review_metrics);
      syncDeviceCards(data.hardware?.gpus || [], data.hardware?.npu);
      for (const card of cards.filter((item) => item.span === span)) {
        const metric = card.element.dataset.metric;
        card.points = data.points;
        const device = data.hardware?.gpus.find((item) => item.id === card.element.dataset.device);
        card.capacity = metric === 'ram_used' ? data.hardware?.memory_total_bytes : device?.total_bytes;
        card.element.querySelector('.metric-value').textContent = (usesBytes(card) ? size : percent)(data.latest?.[metric]);
        card.element.querySelector('.metric-source').textContent = describe(card, data);
        graph(card);
      }
      return data.history_available;
    }));
    if (ticket !== sequence || signal.aborted) return;
    const unavailable = results.some((item) => item.status === 'rejected');
    const storage = results.some((item) => item.value === false);
    notify(unavailable ? '暂时无法加载性能数据，正在重试' : storage ? '性能历史暂时无法保存' : '');
  }

  async function loadHistory(signal, ticket) {
    const algorithmMode = algorithm();
    const path = algorithmMode
      ? '/api/performance/algorithm?page=' + historyPage + (algorithmUntil === null ? '' : '&until=' + algorithmUntil)
      : '/api/performance/history?span=' + historySpan + '&page=' + historyPage;
    const data = await api(path, signal);
    if (ticket !== sequence || signal.aborted || !history()) return;
    if (algorithmMode) algorithmUntil = data.until;
    historyPages = data.pages;
    const rows = data.rows.map((point) => {
      const row = document.createElement('tr');
      row.insertCell().textContent = (algorithmMode ? algorithmTime : recordTime).format(point.at * 1000);
      for (const metric of metricNames) {
        const cell = row.insertCell();
        const value = point[metric];
        cell.textContent = percent(algorithmMode ? value : value?.mean);
        if (!algorithmMode && value) {
          const peak = document.createElement('small');
          peak.className = 'muted performance-peak';
          peak.textContent = '峰值 ' + percent(value.peak);
          cell.append(peak);
        }
      }
      if (algorithmMode) {
        row.insertCell().textContent = processingStages[point.stage]?.filter(Boolean).join(' · ')
          || (point.stage === 'initializing' ? '初始化算法' : '阶段暂不可用');
      }
      return row;
    });
    get('performance-history-rows').replaceChildren(...rows);
    get('performance-history-empty').hidden = Boolean(rows.length);
    get('performance-history-empty').textContent = algorithmMode
      ? '过去 24 小时暂无算法运行采样' : '暂无采样记录';
    get('performance-pages').hidden = historyPages < 2;
    get('performance-prev').disabled = historyPage <= 1;
    get('performance-next').disabled = historyPage >= historyPages;
    get('performance-page-number').textContent = historyPage + ' / ' + historyPages;
    notify();
  }

  async function refresh() {
    const ticket = ++sequence;
    request?.abort();
    request = null;
    if (!live() && !history()) return;
    const controller = new AbortController();
    request = controller;
    try {
      if (live()) await loadLive(controller.signal, ticket);
      else await loadHistory(controller.signal, ticket);
    } catch (error) {
      if (ticket === sequence && !controller.signal.aborted) notify(error.message);
    } finally {
      if (request === controller) request = null;
    }
  }

  function route() {
    const records = history();
    const algorithmMode = algorithm();
    historyPage = 1;
    algorithmUntil = null;
    historyPages = 0;
    get('performance-history-rows').replaceChildren();
    get('performance-history-empty').hidden = true;
    get('performance-pages').hidden = true;
    get('performance-charts').hidden = records;
    get('review-performance').hidden = true;
    get('performance-history-title').textContent = algorithmMode ? '算法开启时性能记录' : '24 小时记录';
    get('performance-history-span').hidden = algorithmMode;
    get('performance-algorithm-refresh').hidden = !algorithmMode;
    get('performance-phase-column').hidden = !algorithmMode;
    get('performance-history').hidden = !records;
    get('performance-live-link').hidden = !records;
    get('performance-record-links').hidden = records;
    notify();
    refresh();
  }

  const observer = new ResizeObserver(() => { if (live()) cards.forEach(graph); });
  function bindCard(element) {
    const card = {
      element, canvas: element.querySelector('canvas'), span: 'second', points: [], selected: null,
      tooltip: element.querySelector('.metric-tooltip'), reader: element.querySelector('.metric-reader'),
    };
    cards.push(card);
    observer.observe(card.canvas);
    const switcher = card.element.querySelector('.metric-switch');
    switcher.addEventListener('click', (event) => {
      const button = event.target.closest('[data-span]');
      if (!button || button.dataset.span === card.span) return;
      card.span = button.dataset.span;
      card.points = [];
      card.selected = null;
      activeButton(switcher, card.span);
      graph(card);
      refresh();
    });
    card.canvas.addEventListener('pointermove', (event) => {
      if (!card.points.length) return;
      const left = chartInset(card);
      const fraction = (event.offsetX - left) / Math.max(1, card.canvas.clientWidth - left - 4);
      card.selected = Math.max(0, Math.min(card.points.length - 1, Math.round(fraction * (card.points.length - 1))));
      graph(card);
    });
    card.canvas.addEventListener('keydown', (event) => {
      if (!card.points.length || !['ArrowLeft', 'ArrowRight'].includes(event.key)) return;
      event.preventDefault();
      const direction = event.key === 'ArrowLeft' ? -1 : 1;
      card.selected = Math.max(0, Math.min(card.points.length - 1, (card.selected ?? card.points.length - 1) + direction));
      graph(card);
    });
    for (const type of ['pointerleave', 'blur']) card.canvas.addEventListener(type, () => {
      card.selected = null;
      graph(card);
    });
  }

  for (const element of document.querySelectorAll('.metric-card')) bindCard(element);
  syncDeviceCards([]);

  get('performance-history-span').addEventListener('click', (event) => {
    const button = event.target.closest('[data-span]');
    if (!button || button.dataset.span === historySpan) return;
    historySpan = button.dataset.span;
    historyPage = 1;
    activeButton(get('performance-history-span'), historySpan);
    refresh();
  });
  get('performance-algorithm-refresh').addEventListener('click', () => {
    algorithmUntil = null;
    historyPage = 1;
    refresh();
  });
  get('performance-prev').addEventListener('click', () => { if (historyPage > 1) { historyPage--; refresh(); } });
  get('performance-next').addEventListener('click', () => { if (historyPage < historyPages) { historyPage++; refresh(); } });
  window.addEventListener('hashchange', route);
  document.addEventListener('visibilitychange', () => { if (!document.hidden && live()) refresh(); });
  setInterval(() => { if (live() && !document.hidden && !request) refresh(); }, 1000);
  route();
})();
