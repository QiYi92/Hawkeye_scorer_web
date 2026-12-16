const byId = (id) => document.getElementById(id);
const activeStates = new Set(['queued', 'running', 'stopping']);
const stateName = {
  queued: '排队中', running: '正在计分', stopping: '停止接收，处理队列中',
  completed: '已完成', stopped: '已停止', failed: '运行失败', interrupted: '已中断',
};
let selectedRun = '';
let activeRun = null;
let selectedClip = null;
let lastRows = [];
let nextBefore = null;
let historyKey = '';
let rowsKey = '';
let requestId = 0;
let changing = false;
let terminalVisible = false;
let terminalRun = '';
let terminalAfter = 0;
let terminalArchived = false;
const terminalLimit = 500;

async function api(path, payload) {
  const options = payload === undefined ? {} : {
    method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(payload),
  };
  const response = await window.HawkeyeAuth.request(path, options);
  const data = await response.json();
  if (!response.ok) {
    throw new Error(typeof data.detail === 'string' ? data.detail : '请求失败，请稍后重试');
  }
  return data;
}

function say(text = '') {
  byId('notice').hidden = !text;
  byId('notice').textContent = text;
}

function clearClip() {
  const video = byId('clip');
  if (selectedClip !== null) {
    video.pause();
    video.removeAttribute('src');
    video.load();
  }
  selectedClip = null;
  video.hidden = true;
  byId('clip-label').textContent = '';
  byId('no-clip').hidden = false;
}

function athleteLabel(sequence) {
  return '#' + String(sequence).padStart(5, '0');
}

function viewClip(row) {
  if (selectedClip === row.sequence_no) return;
  selectedClip = row.sequence_no;
  byId('clip').src = '/api/runs/' + selectedRun + '/landings/' + selectedClip + '/video';
  byId('clip').hidden = false;
  byId('no-clip').hidden = true;
  byId('clip-label').textContent = athleteLabel(selectedClip) + ' · ' + row.contact_seconds.toFixed(3) + ' 秒';
  for (const tr of byId('rows').children) {
    tr.dataset.selected = String(Number(tr.dataset.sequence) === selectedClip);
    tr.querySelector('button').setAttribute('aria-pressed', tr.dataset.selected);
  }
}

function renderHistory(runs) {
  const key = JSON.stringify(runs.map(({id, status}) => [id, status]));
  if (key === historyKey) return;
  historyKey = key;
  const select = byId('run');
  const choices = runs.map((run) => {
    const date = new Date(run.created_at).toLocaleString('zh-CN', {hour12: false});
    return new Option(date + ' · ' + stateName[run.status], run.id);
  });
  select.replaceChildren(...(choices.length ? choices : [new Option('暂无运行', '')]));
  select.value = selectedRun;
  select.disabled = !choices.length;
}

function runStatus(run, source) {
  byId('source').textContent = (run?.source_name || source.source_name) + (source.source_kind === 'replay' ? ' · 回放' : '');
  byId('state').textContent = run ? stateName[run.status] : '待开始';
  byId('elapsed').textContent = run ? run.media_seconds.toFixed(1) + ' 秒' : '—';
  const total = run?.total_segments;
  byId('total-segments').textContent = total == null ? '—' : total + ' 段';
  const waiting = run?.pending_scoring_segments;
  byId('pending-scoring').textContent = waiting == null ? '—' : waiting + ' 段';
  const scored = run?.scored_landings;
  byId('completed-scoring').textContent = scored == null ? '—' : scored + ' 条';
  const progress = byId('progress');
  progress.hidden = !run?.duration_seconds;
  if (run?.duration_seconds) {
    progress.max = run.duration_seconds;
    progress.value = run.media_seconds;
  }
}

const processingStages = {
  pose_waiting: ['鹰眼识别阶段', '等待运动员降落'],
  pose_approach: ['鹰眼识别阶段', '跟踪运动员进场'],
  pose_contact: ['鹰眼识别阶段', '运动员触地确认'],
  pose_confirmed: ['鹰眼识别阶段', '姿态确认降落'],
  clip_sealed: ['降落片段已封存', '提交单人复核'],
  review_waiting: ['降落片段已封存', '提交单人复核'],
  review_tracking: ['片段复核阶段', '锁定运动员轨迹'],
  review_analysis: ['片段复核阶段', '单人落点分析'],
  review_contact: ['片段复核', '触地与靶盘复核'],
  review_complete: ['片段复核完成', ''],
};

function renderProcessing(run, snapshot) {
  const status = run?.status;
  const active = activeStates.has(status);
  const phase = run && snapshot?.run_id === run.id ? snapshot : null;
  const queues = byId('queue-status');
  queues.hidden = !active || phase?.active_reviews == null;
  if (!queues.hidden) {
    const frames = phase.pose_total ? phase.pose_processed + '/' + phase.pose_total + ' 帧' : '等待片段';
    const queued = run.queued_segments ?? 0;
    queues.textContent = '接收队列 ' + queued + ' 段待取 · 姿态识别 ' + frames +
      ' · 片段复核队列 ' + phase.waiting_reviews + ' 条等待，' + phase.active_reviews + ' 条运行中';
  }
  let labels = processingStages[phase?.stage] || ['待开始', '等待开始计分'];
  if (active && !phase) labels = ['鹰眼识别阶段', '等待运动员降落'];
  if (status === 'failed' || status === 'interrupted' || status === 'stopped') {
    labels = [stateName[status], phase ? labels[1] : ''];
  } else if (status === 'completed' && phase && phase.stage !== 'review_complete') {
    labels = ['处理结束', '视频片段处理结束'];
  }
  const stage = byId('processing-stage');
  const detail = byId('processing-detail');
  const label = '【' + labels[0] + '】';
  if (stage.textContent !== label) stage.textContent = label;
  if (detail.textContent !== labels[1]) detail.textContent = labels[1];
  const meter = byId('processing-meter');
  meter.max = phase?.total || 1;
  if (active && !phase?.total) meter.removeAttribute('value');
  else meter.value = Math.min(phase?.processed || 0, meter.max);
}

function renderScores(data) {
  byId('total').textContent = data.total;
  byId('pending').textContent = data.total - data.scored;
  byId('no-rows').hidden = Boolean(lastRows.length);
  byId('more').hidden = !nextBefore;
  const workbook = byId('workbook');
  workbook.hidden = activeStates.has(data.run.status) || !data.workbook;
  workbook.href = '/api/runs/' + selectedRun + '/workbook';
  const key = JSON.stringify(lastRows);
  if (key === rowsKey) return;
  rowsKey = key;
  const list = lastRows.map((item) => {
    const row = document.createElement('tr');
    row.dataset.sequence = item.sequence_no;
    row.dataset.selected = String(item.sequence_no === selectedClip);
    const player = document.createElement('button');
    player.type = 'button';
    player.className = 'score-link';
    player.textContent = athleteLabel(item.sequence_no);
    player.setAttribute('aria-pressed', row.dataset.selected);
    player.setAttribute('aria-label', '查看 ' + player.textContent + ' 的触地回放');
    player.addEventListener('click', () => viewClip(item));
    row.insertCell().append(player);
    row.insertCell().textContent = item.contact_seconds.toFixed(3) + ' 秒';
    row.insertCell().textContent = item.score ?? '—';
    const status = row.insertCell();
    status.textContent = item.score_status;
    status.className = item.score_status === '已计分' ? 'score-status done' : 'score-status';
    return row;
  });
  byId('rows').replaceChildren(...list);
}

function terminalStatus(message) {
  const status = byId('terminal-status');
  if (status.textContent !== message) status.textContent = message;
}

function clearTerminal(run = '') {
  terminalRun = run;
  terminalAfter = 0;
  terminalArchived = false;
  byId('terminal-entries').replaceChildren();
  byId('terminal-hint').textContent = run
    ? '正在等待 Demo16 输出…'
    : '开始计分后，此处将显示 Demo16 运行信息。';
  byId('terminal-hint').hidden = false;
}

function appendTerminal(entries) {
  const container = byId('terminal-lines');
  const list = byId('terminal-entries');
  const follow = container.scrollHeight - container.clientHeight - container.scrollTop <= 16;
  let top = container.scrollTop;
  const fragment = document.createDocumentFragment();
  const levels = {INFO: '信息', WARNING: '警告', ERROR: '错误', CRITICAL: '错误'};
  for (const entry of entries) {
    const line = document.createElement('div');
    line.className = 'terminal-line';
    line.dataset.level = entry.level;
    const time = new Date(entry.time).toLocaleTimeString('zh-CN', {hour12: false});
    line.textContent = '[' + time + '] ' + (levels[entry.level] || '信息') + '  ' + entry.message;
    fragment.append(line);
  }
  const extra = Math.max(0, list.childElementCount + entries.length - terminalLimit);
  for (let index = 0; index < extra; index++) {
    top -= list.firstElementChild.offsetHeight;
    list.firstElementChild.remove();
  }
  byId('terminal-hint').hidden = true;
  list.append(fragment);
  container.scrollTop = follow ? container.scrollHeight : Math.max(0, top);
}

function terminalIsOpen() {
  return terminalVisible && location.hash === '#scoring';
}

async function refreshTerminal(ticket, run) {
  const id = terminalRun;
  if (!id) {
    terminalStatus('暂无进行中的计分任务');
    return;
  }
  const active = activeStates.has(run?.status);
  const summary = run
    ? stateName[run.status] + ' · ' + new Date(run.created_at).toLocaleString('zh-CN', {hour12: false})
    : '本次计分日志';
  const isCurrent = () => ticket === requestId && terminalIsOpen() && id === terminalRun;
  terminalStatus(summary);
  if (!active && terminalArchived) return;
  try {
    if (!active) {
      const data = await api('/api/history/' + id + '/logs');
      if (!isCurrent()) return;
      const unread = data.entries.filter((entry) => entry.sequence > terminalAfter);
      if (unread.length) appendTerminal(unread);
      const hint = byId('terminal-hint');
      if (!hint.hidden) hint.textContent = '本次运行没有可查看的日志。';
      terminalArchived = true;
      return;
    }
    const data = await api('/api/runs/' + id + '/logs?after=' + terminalAfter);
    if (!isCurrent() || !data.active) return;
    if (data.reset) clearTerminal(id);
    if (data.entries.length) appendTerminal(data.entries);
    const hint = byId('terminal-hint');
    if (!hint.hidden) {
      hint.textContent = run.status === 'queued'
        ? '等待计分进程领取任务。请确认已启动 Hawkeye Web + Worker。'
        : '计分进程已领取任务，正在等待 Demo16 输出…';
    }
    terminalAfter = data.next_after;
  } catch {
    if (isCurrent()) terminalStatus(summary + ' · 日志暂不可用');
  }
}

async function refresh() {
  const ticket = ++requestId;
  const connection = byId('connection');
  try {
    const overview = await api('/api/status');
    if (ticket !== requestId) return;
    activeRun = overview.runs.find((run) => activeStates.has(run.status)) || null;
    renderProcessing(activeRun || overview.runs[0], overview.processing_progress);
    if (activeRun && activeRun.id !== terminalRun) clearTerminal(activeRun.id);
    const selected = overview.runs.find((run) => run.id === selectedRun) || activeRun || overview.runs[0];
    if ((selected?.id || '') !== selectedRun) selectRun(selected?.id || '');
    runStatus(selected, overview);
    renderHistory(overview.runs);
    byId('run').value = selectedRun;
    connection.textContent = '数据库已连接';
    connection.dataset.online = 'true';
    byId('start').disabled = changing || Boolean(activeRun) || !overview.source_ready;
    byId('stop').hidden = !activeRun;
    byId('stop').disabled = changing || activeRun?.status === 'stopping';
    say((!activeRun && overview.source_message) || selected?.message || '');
    if (terminalIsOpen()) {
      await refreshTerminal(ticket, overview.runs.find((run) => run.id === terminalRun));
      return;
    }
    if (!selectedRun) return;
    const run = selectedRun;
    const data = await api('/api/runs/' + run + '/landings');
    if (ticket !== requestId || run !== selectedRun) return;
    if (lastRows.length <= 100) {
      nextBefore = data.next_before;
    }
    const oldestLoaded = lastRows.at(-1)?.sequence_no;
    const latest = new Set(data.rows.map((row) => row.sequence_no));
    const older = lastRows.filter((row) => !latest.has(row.sequence_no));
    lastRows = older.length && oldestLoaded <= (data.next_before ?? 0) ? [...data.rows, ...older] : data.rows;
    renderScores(data);
  } catch (error) {
    if (ticket !== requestId) return;
    connection.textContent = '服务暂不可用';
    connection.dataset.online = 'false';
    byId('start').disabled = true;
    byId('stop').disabled = true;
    say(error.message);
    if (terminalIsOpen()) terminalStatus('暂时无法获取计分任务');
  }
}

function selectRun(run) {
  selectedRun = run;
  lastRows = [];
  nextBefore = null;
  rowsKey = '';
  clearClip();
  byId('rows').replaceChildren();
  byId('total').textContent = '—';
  byId('pending').textContent = '—';
  byId('no-rows').hidden = false;
  byId('more').hidden = true;
  byId('workbook').hidden = true;
}

byId('score-view-toggle').addEventListener('click', () => {
  terminalVisible = !terminalVisible;
  byId('score-results').hidden = terminalVisible;
  byId('score-export').hidden = terminalVisible;
  byId('score-terminal').hidden = !terminalVisible;
  byId('scores-title').textContent = terminalVisible ? '调试终端' : '降落成绩';
  byId('score-view-toggle').textContent = terminalVisible ? '降落成绩' : '调试终端';
  refresh();
});

const duration = byId('duration');
const durationSeconds = byId('duration-seconds');

function updateCustomDuration() {
  const custom = duration.value === 'custom';
  byId('custom-duration').hidden = !custom;
  durationSeconds.disabled = !custom;
  return custom;
}

duration.addEventListener('change', () => {
  if (updateCustomDuration()) durationSeconds.focus();
});
window.addEventListener('pageshow', updateCustomDuration);
updateCustomDuration();

byId('start-form').addEventListener('submit', async (event) => {
  event.preventDefault();
  const custom = duration.value === 'custom';
  if (custom && !durationSeconds.reportValidity()) return;
  const seconds = custom ? durationSeconds.valueAsNumber
    : duration.value === '' ? null : Number(duration.value);
  changing = true;
  byId('start').disabled = true;
  try {
    const started = await api('/api/runs', {duration_seconds: seconds});
    if (terminalRun !== started.id) clearTerminal(started.id);
    selectRun(started.id);
    changing = false;
    await refresh();
  } catch (error) {
    changing = false;
    say(error.message);
  }
});
byId('stop').addEventListener('click', async () => {
  if (!activeRun) return;
  changing = true;
  byId('stop').disabled = true;
  try {
    await api('/api/runs/' + activeRun.id + '/stop', {});
    changing = false;
    await refresh();
  } catch (error) {
    changing = false;
    say(error.message);
  }
});
byId('run').addEventListener('change', () => {
  selectRun(byId('run').value);
  refresh();
});
byId('more').addEventListener('click', async () => {
  if (!nextBefore) return;
  const run = selectedRun;
  byId('more').disabled = true;
  try {
    const data = await api('/api/runs/' + run + '/landings?before=' + nextBefore);
    if (run !== selectedRun) return;
    const current = new Set(lastRows.map((row) => row.sequence_no));
    lastRows.push(...data.rows.filter((row) => !current.has(row.sequence_no)));
    nextBefore = data.next_before;
    renderScores(data);
  } catch (error) {
    say(error.message);
  } finally {
    byId('more').disabled = false;
  }
});

async function poll() {
  await refresh();
  setTimeout(poll, 2000);
}
poll();
