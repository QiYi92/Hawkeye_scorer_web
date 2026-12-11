(() => {
  const get = (id) => document.getElementById(id);
  const pageSize = 50;
  let offset = 0;
  let request = 0;
  let runId = '';
  let landingCursor = null;
  let deleting = null;
  const logDialog = get('history-log-dialog');
  let logRequest;
  const videoDialog = get('history-video-dialog');
  const deleteDialog = get('history-delete-dialog');
  const video = get('history-video');

  const logPosition = draggableDialog(logDialog, get('history-log-handle'));
  const videoPosition = draggableDialog(videoDialog, get('history-video-handle'));
  const fullscreen = get('history-video-fullscreen');
  const videoWindow = get('history-video-window');

  const player = typeof window.Plyr === 'function' ? new window.Plyr(video, {
    controls: ['play', 'progress', 'current-time', 'duration', 'settings'],
    settings: ['speed'],
    speed: {selected: 1, options: [0.25, 0.5, 1, 1.5, 2]},
    fullscreen: {enabled: false},
    storage: {enabled: false},
    iconUrl: '/static/vendor/plyr-3.8.5/plyr.svg',
    invertTime: false,
    hideControls: false,
    i18n: {
      play: '播放', pause: '暂停', seek: '播放进度', seekLabel: '{currentTime} / {duration}',
      played: '已播放', buffered: '已缓冲', currentTime: '当前时间', duration: '总时长',
      settings: '设置', speed: '播放速度', normal: '正常', back: '返回',
    },
  }) : null;

  async function api(path, options) {
    const response = await window.HawkeyeAuth.request(path, options);
    if (response.status === 204) return;
    const data = await response.json();
    if (!response.ok) throw new Error(typeof data.detail === 'string' ? data.detail : '请求失败，请重试');
    return data;
  }

  function status(text = '') {
    const message = get('history-message');
    message.textContent = text;
    message.hidden = !text;
  }

  function date(value) {
    return new Date(value).toLocaleString('zh-CN', {hour12: false});
  }

  function play(run, sequence, label) {
    get('history-video-title').textContent = label + ' 触地回放';
    get('history-video-error').hidden = true;
    if (player?.ready) player.speed = 1;
    else video.playbackRate = 1;
    video.src = '/api/runs/' + run + '/landings/' + sequence + '/video';
    videoDialog.showModal();
    videoPosition.center();
  }

  function action(label, className, onClick) {
    const button = document.createElement('button');
    button.type = 'button';
    button.className = className;
    button.textContent = label;
    button.addEventListener('click', onClick);
    return button;
  }

  function confirmDelete(run) {
    deleting = run;
    get('history-delete-text').textContent = date(run.created_at) + ' 的计分运行';
    get('history-delete-error').textContent = '';
    deleteDialog.showModal();
  }

  function historyRow(run) {
    const row = document.createElement('tr');
    const link = document.createElement('a');
    link.href = '#history/' + run.id;
    link.className = 'export';
    link.textContent = date(run.created_at);
    row.insertCell().append(link);
    const elapsed = Date.parse(run.finished_at) - Date.parse(run.started_at);
    row.insertCell().textContent = Number.isFinite(elapsed) && elapsed >= 0 ? (elapsed / 1000).toFixed(1) + ' 秒' : '—';
    row.insertCell().textContent = run.source_name;
    row.insertCell().textContent = run.media_seconds.toFixed(1) + ' 秒';
    row.insertCell().textContent = run.landing_count;
    row.insertCell().textContent = stateName[run.status];
    const button = action('删除', 'stop', () => confirmDelete(run));
    button.setAttribute('aria-label', '删除 ' + link.textContent + ' 的计分记录');
    row.insertCell().append(button);
    return row;
  }

  async function showList(ticket) {
    get('history-prev').disabled = true;
    get('history-next').disabled = true;
    const data = await api('/api/history?offset=' + offset);
    if (ticket !== request) return;
    if (!data.runs.length && offset > 0) {
      offset -= pageSize;
      return showList(ticket);
    }
    get('history-runs').replaceChildren(...data.runs.map(historyRow));
    get('history-empty').hidden = Boolean(data.runs.length);
    get('history-pages').hidden = !offset && !data.has_more;
    get('history-page-number').textContent = '第 ' + (offset / pageSize + 1) + ' 页';
    get('history-prev').disabled = !offset;
    get('history-next').disabled = !data.has_more;
    status();
  }

  function showScores(data, run) {
    for (const score of data.rows) {
      const row = get('history-scores').insertRow();
      const label = athleteLabel(score.sequence_no);
      row.insertCell().textContent = label;
      row.insertCell().textContent = score.contact_seconds.toFixed(3) + ' 秒';
      row.insertCell().textContent = score.score ?? '—';
      row.insertCell().textContent = score.score_status;
      const view = action('查看回放', 'secondary', () => play(run, score.sequence_no, label));
      view.setAttribute('aria-label', '查看 ' + label + ' 的触地回放');
      row.insertCell().append(view);
    }
    landingCursor = data.next_before;
    get('history-more').hidden = !landingCursor;
    get('history-no-scores').hidden = Boolean(get('history-scores').rows.length);
  }

  function showLogs(entries) {
    const items = entries.map(({time, level, message}) => {
      const item = document.createElement('p');
      item.className = 'terminal-line';
      item.dataset.level = level;
      item.textContent = '[' + date(time) + '] ' + message;
      return item;
    });
    get('history-log').replaceChildren(...(items.length ? items : ['本次运行没有可查看的归档日志。']));
  }

  async function showDetail(ticket, run) {
    const scores = await api('/api/runs/' + run + '/landings');
    if (ticket !== request) return;
    const record = scores.run;
    if (activeStates.has(record.status)) throw new Error('运行结束后才能查看历史记分');
    get('history-run-info').textContent = [date(record.created_at), record.source_name, stateName[record.status]].join(' · ');
    get('history-workbook').hidden = !scores.workbook;
    get('history-workbook').href = '/api/runs/' + run + '/workbook';
    get('history-scores').replaceChildren();
    showScores(scores, run);
    get('history-open-log').disabled = false;
    get('history-detail').hidden = false;
    status();
  }

  async function refresh() {
    if (logDialog.open) logDialog.close();
    if (videoDialog.open) videoDialog.close();
    const ticket = ++request;
    const route = /^#history(?:\/([\da-f-]{36}))?$/i.exec(location.hash);
    if (!route) {
      if (deleteDialog.open) deleteDialog.close();
      if (location.hash.startsWith('#history/')) location.replace('#history');
      return;
    }
    runId = route[1] || '';
    get('history-list').hidden = Boolean(runId);
    get('history-refresh').hidden = Boolean(runId);
    get('history-detail-actions').hidden = !runId;
    get('history-open-log').disabled = true;
    get('history-detail').hidden = true;
    status('正在加载…');
    try {
      if (runId) await showDetail(ticket, runId);
      else await showList(ticket);
    } catch (error) {
      if (ticket === request) status(error.message);
    }
  }

  function draggableDialog(dialog, handle) {
    let x = 0;
    let y = 0;
    let drag;
    function move(nextX, nextY) {
      if (dialog.contains(document.fullscreenElement) || dialog.classList.contains('history-video-expanded')) return;
      const {width, height} = dialog.getBoundingClientRect();
      const horizontal = Math.max(0, (document.documentElement.clientWidth - width) / 2 - 8);
      const vertical = Math.max(0, (document.documentElement.clientHeight - height) / 2 - 8);
      x = Math.max(-horizontal, Math.min(horizontal, nextX));
      y = Math.max(-vertical, Math.min(vertical, nextY));
      dialog.style.setProperty('--dialog-x', x + 'px');
      dialog.style.setProperty('--dialog-y', y + 'px');
    }
    handle.addEventListener('pointerdown', (event) => {
      if (event.button !== 0 || !event.isPrimary || event.target.closest('button') ||
          dialog.contains(document.fullscreenElement) || dialog.classList.contains('history-video-expanded')) return;
      handle.setPointerCapture(event.pointerId);
      drag = {id: event.pointerId, x: event.clientX - x, y: event.clientY - y};
    });
    handle.addEventListener('pointermove', (event) => {
      if (drag?.id === event.pointerId) move(event.clientX - drag.x, event.clientY - drag.y);
    });
    handle.addEventListener('lostpointercapture', () => { drag = undefined; });
    window.addEventListener('resize', () => { if (dialog.open) move(x, y); });
    return {center: () => move(0, 0), fit: () => move(x, y)};
  }

  get('history-open-log').addEventListener('click', async () => {
    logRequest?.abort();
    const controller = new AbortController();
    logRequest = controller;
    const log = get('history-log');
    log.textContent = '正在加载运行日志…';
    logDialog.showModal();
    logPosition.center();
    log.scrollTop = 0;
    try {
      const data = await api('/api/history/' + runId + '/logs', {signal: controller.signal});
      if (logRequest === controller && logDialog.open) {
        showLogs(data.entries);
        logPosition.fit();
      }
    } catch (error) {
      if (!controller.signal.aborted && logDialog.open) log.textContent = error.message;
    }
  });
  get('history-log-close').addEventListener('click', () => logDialog.close());
  logDialog.addEventListener('close', () => {
    if (logDialog.open) return;
    logRequest?.abort();
  });

  get('history-refresh').addEventListener('click', refresh);
  get('history-prev').addEventListener('click', () => { offset -= pageSize; refresh(); });
  get('history-next').addEventListener('click', () => { offset += pageSize; refresh(); });
  get('history-more').addEventListener('click', async () => {
    const ticket = request;
    const run = runId;
    const button = get('history-more');
    button.disabled = true;
    try {
      const data = await api('/api/runs/' + run + '/landings?before=' + landingCursor);
      if (ticket === request) showScores(data, run);
    } catch (error) {
      if (ticket === request) status(error.message);
    } finally {
      button.disabled = false;
    }
  });
  get('history-delete-cancel').addEventListener('click', () => deleteDialog.close());
  get('history-delete-confirm').addEventListener('click', async () => {
    if (!deleting) return;
    const confirm = get('history-delete-confirm');
    confirm.disabled = true;
    try {
      await api('/api/history/' + deleting.id, {method: 'DELETE'});
      deleteDialog.close();
      await refresh();
    } catch (error) {
      get('history-delete-error').textContent = error.message;
    } finally {
      confirm.disabled = false;
    }
  });
  function updateFullscreenIcon(expanded) {
    const label = expanded ? '退出全屏' : '全屏';
    fullscreen.title = label;
    fullscreen.setAttribute('aria-label', label);
    fullscreen.setAttribute('aria-pressed', String(expanded));
  }

  function expandVideo(expanded) {
    videoDialog.classList.toggle('history-video-expanded', expanded);
    updateFullscreenIcon(expanded);
    if (videoDialog.open && !expanded) videoPosition.fit();
  }

  fullscreen.addEventListener('click', async () => {
    if (document.fullscreenElement === videoWindow) {
      await document.exitFullscreen();
      return;
    }
    if (videoDialog.classList.contains('history-video-expanded')) {
      expandVideo(false);
      return;
    }
    if (document.fullscreenEnabled && videoWindow.requestFullscreen) {
      try {
        await videoWindow.requestFullscreen();
        return;
      } catch {
        // Fall back to filling the browser viewport when native fullscreen is unavailable.
      }
    }
    if (videoDialog.open) expandVideo(true);
  });
  document.addEventListener('fullscreenchange', () => {
    if (document.fullscreenElement === videoWindow) updateFullscreenIcon(true);
    else if (!videoDialog.classList.contains('history-video-expanded')) expandVideo(false);
  });
  videoDialog.addEventListener('cancel', (event) => {
    if (!videoDialog.classList.contains('history-video-expanded')) return;
    event.preventDefault();
    expandVideo(false);
  });
  get('history-video-close').addEventListener('click', () => videoDialog.close());
  videoDialog.addEventListener('close', () => {
    expandVideo(false);
    if (document.fullscreenElement === videoWindow) document.exitFullscreen().catch(() => {});
    video.pause();
    video.removeAttribute('src');
    video.load();
  });
  function showVideoError(message) {
    const feedback = get('history-video-error');
    feedback.textContent = message;
    feedback.hidden = false;
  }

  video.addEventListener('error', () => {
    if (videoDialog.open) showVideoError('回放暂不可用。');
  });
  window.addEventListener('hashchange', refresh);
  refresh();
})();
