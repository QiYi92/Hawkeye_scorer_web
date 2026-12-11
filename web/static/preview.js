(() => {
  const get = (id) => document.getElementById(id);
  const input = get('preview-url');
  const image = get('preview-frame');
  const empty = get('preview-empty');
  const status = get('preview-status');
  const message = get('preview-message');
  const toggle = get('toggle-preview');
  const save = get('save-preview');
  const sidebarToggle = get('sidebar-toggle');
  const layout = sidebarToggle.closest('.app-layout');
  const sourcePath = '/api/preview/source';
  let playback;
  let sourceRequest;
  let frameUrl;
  let edited = false;

  function showMessage(text, error = false) {
    message.textContent = text;
    message.hidden = !text;
    message.dataset.error = String(error);
  }

  async function request(path, options) {
    const response = await window.HawkeyeAuth.request(path, options);
    if (!response.ok) {
      const body = await response.json().catch(() => ({}));
      throw new Error(body.detail || '预览服务暂不可用');
    }
    return response;
  }

  async function loadAddress() {
    const controller = new AbortController();
    sourceRequest?.abort();
    sourceRequest = controller;
    try {
      const response = await request(sourcePath, {signal: controller.signal});
      const {url} = await response.json();
      if (!edited && !controller.signal.aborted) input.value = url;
    } catch (error) {
      if (!controller.signal.aborted) showMessage(error.message, true);
    }
  }

  function address() {
    input.value = input.value.trim();
    if (!input.reportValidity()) {
      input.setAttribute('aria-invalid', 'true');
      return '';
    }
    if (!input.value.startsWith('rtsp://')) {
      input.setAttribute('aria-invalid', 'true');
      showMessage('请输入以 rtsp:// 开头的视频流地址', true);
      input.focus();
      return '';
    }
    return input.value;
  }

  function updateFrame(bytes) {
    const previous = frameUrl;
    frameUrl = bytes ? URL.createObjectURL(new Blob([bytes], {type: 'image/jpeg'})) : undefined;
    if (frameUrl) image.src = frameUrl;
    else image.removeAttribute('src');
    image.hidden = !frameUrl;
    empty.hidden = Boolean(frameUrl);
    if (previous) URL.revokeObjectURL(previous);
  }

  function stopPlayback(label) {
    playback?.abort();
    playback = undefined;
    toggle.textContent = '播放';
    status.textContent = label;
    updateFrame();
  }

  // Network reads may split a frame or contain more than one frame.
  async function receiveFrames(response, controller) {
    const reader = response.body.getReader();
    let chunk = new Uint8Array();

    async function read(size) {
      const data = new Uint8Array(size);
      let offset = 0;
      while (offset < size) {
        if (!chunk.length) {
          const result = await reader.read();
          if (result.done) return null;
          chunk = result.value;
        }
        const count = Math.min(size - offset, chunk.length);
        data.set(chunk.subarray(0, count), offset);
        chunk = chunk.subarray(count);
        offset += count;
      }
      return data;
    }

    try {
      while (playback === controller) {
        const header = await read(4);
        if (!header) break;
        const length = new DataView(header.buffer).getUint32(0);
        if (length === 0) throw new Error('预览连接数已达上限，请稍后重试');
        if (length === 1) throw new Error('等待视频画面超时，请检查机位连接');
        if (length > 2 * 1024 * 1024) throw new Error('收到的视频帧无效');
        const frame = await read(length);
        if (!frame || playback !== controller) break;
        updateFrame(frame);
        if (status.textContent !== '正在播放') status.textContent = '正在播放';
      }
      if (playback === controller) {
        throw new Error(frameUrl ? '视频流已断开，可点击播放重试' : '无法获取视频画面，请检查 RTSP 地址和机位');
      }
    } finally {
      reader.releaseLock();
    }
  }

  input.addEventListener('input', () => {
    edited = true;
    input.removeAttribute('aria-invalid');
    showMessage('');
  });
  save.addEventListener('click', async () => {
    const url = address();
    if (!url) return;
    sourceRequest?.abort();
    save.disabled = true;
    showMessage('');
    try {
      await request(sourcePath, {
        method: 'PUT',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({url}),
      });
      if (input.value === url) edited = false;
      showMessage('实时预览和计分的 RTSP 地址已保存');
    } catch (error) {
      showMessage(error.message, true);
    } finally {
      save.disabled = false;
    }
  });

  get('preview-form').addEventListener('submit', async (event) => {
    event.preventDefault();
    if (playback) {
      stopPlayback('已暂停');
      return;
    }
    const url = address();
    if (!url) return;
    const controller = new AbortController();
    playback = controller;
    toggle.textContent = '暂停';
    status.textContent = '正在连接';
    showMessage('');
    try {
      const response = await request('/api/preview/stream', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({url}),
        signal: controller.signal,
      });
      await receiveFrames(response, controller);
    } catch (error) {
      if (playback === controller) {
        stopPlayback('连接已结束');
        showMessage(error.message, true);
      }
    }
  });

  function showPage() {
    const page = location.hash === '#scoring' ? 'scoring'
      : /^#history(?:\/|$)/.test(location.hash) ? 'history'
      : /^#performance(?:\/(?:history|algorithm))?$/.test(location.hash) ? 'performance' : 'preview';
    get('preview').hidden = page !== 'preview';
    get('scoring').hidden = page !== 'scoring';
    get('history-page').hidden = page !== 'history';
    get('performance-page').hidden = page !== 'performance';
    get('connection').hidden = page === 'preview';
    for (const key of ['preview', 'scoring', 'history', 'performance']) {
      get('nav-' + key).setAttribute('aria-current', page === key ? 'page' : 'false');
    }
    if (page !== 'scoring') get('clip').pause();
    if (page === 'preview') {
      if (!edited) loadAddress();
    } else {
      sourceRequest?.abort();
      stopPlayback('未播放');
    }
  }

  sidebarToggle.addEventListener('click', () => {
    const collapsed = layout.toggleAttribute('data-sidebar-collapsed');
    const label = collapsed ? '展开侧栏' : '收起侧栏';
    sidebarToggle.setAttribute('aria-expanded', String(!collapsed));
    sidebarToggle.setAttribute('aria-label', label);
    sidebarToggle.title = label;
    for (const link of get('sidebar-nav').querySelectorAll('a')) {
      if (collapsed) link.title = link.textContent.trim();
      else link.removeAttribute('title');
    }
  });

  window.addEventListener('hashchange', showPage);
  window.addEventListener('pagehide', () => {
    sourceRequest?.abort();
    stopPlayback('未播放');
  });
  window.addEventListener('pageshow', (event) => {
    if (event.persisted) showPage();
  });
  showPage();
})();
