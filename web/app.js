'use strict';

const {queue, detail, summary, evaluation, report} = window.ROBOAUDIT;
const $ = id => document.getElementById(id);
const icon = name => `<svg class="ico" aria-hidden="true"><use href="assets/icons.svg#${name}"/></svg>`;
const escapeText = value => String(value).replace(/[&<>"']/g, char =>
  ({'&':'&amp;', '<':'&lt;', '>':'&gt;', '"':'&quot;', "'":'&#39;'}[char]));
const robot = name => ({
  unitreeh1_fold_clothes:'Unitree H1', aloha_static_cups_open:'ALOHA',
  svla_so101_pickplace:'SO-101', utokyo_xarm_pick_and_place:'xArm'
})[name] || name;
const fault = code => ({
  frozen_video:'Camera freeze', video_missing:'Missing video', camera_joint_desync:'Sync offset',
  frozen_state:'Frozen joint state', gripper_stuck:'Stuck gripper', instruction_swap:'Task swap',
  joint_spike:'Joint spike', dropped_frames:'Dropped frames'
})[code] || code.replaceAll('_',' ');
const number = row => row.key.split('/').pop();
const fmt = seconds => seconds.toFixed(2) + 's';
const cap = (n,max) => Math.max(0,Math.min(n,max));
const makeLink = row => '#review/' + encodeURIComponent(row.key);
const video = $('video');
const decisions = new Map();
const reviewKey = row => 'roboaudit:v1:' + row.key;
const flagged = queue.filter(r => r.issues.length);
const opening = queue.find(row => row.key === 'unitreeh1_fold_clothes/0032') || queue[0];
const palette = ['#63d9c4','#a58bff','#60b4ff','#f1c267','#ec8ac1','#b1d878'];
let selected, record, event, visible = [], mode = 'all', channels = [], time = 0;
let speed = 1, loop = false, noticeTimer, anim, dragging = false;

for (const el of document.querySelectorAll('[data-icon]')) {
  el.insertAdjacentHTML('afterbegin',icon(el.dataset.icon));
}
for (const name of Object.keys(summary.datasets)) $('dataset').add(new Option(robot(name),name));
$('flags').textContent = flagged.length;
try {
  for (const row of queue) {
    const value = localStorage.getItem(reviewKey(row));
    if (['confirm','dismiss','accept','investigate'].includes(value)) decisions.set(row.key,value);
  }
} catch { /* Session-only review still works when storage is restricted. */ }

function notify(message) {
  clearTimeout(noticeTimer);
  $('toast').textContent = message;
  noticeTimer = setTimeout(() => $('toast').textContent = '',2400);
}

function modal(title, body) {
  $('dialogTitle').textContent = title;
  $('dialogBody').innerHTML = body;
  $('dialog').showModal();
}
$('close').onclick = () => $('dialog').close();
$('dialog').onclick = e => { if (e.target === $('dialog')) $('dialog').close(); };

const verdict = {
  confirm:'Issue confirmed', dismiss:'Flag dismissed', accept:'Accepted', investigate:'Needs review'
};
function renderQueue(reveal=false) {
  const query = $('search').value.trim().toLowerCase();
  visible = queue.filter(row => {
    if ($('dataset').value && $('dataset').value !== row.dataset) return false;
    if ($('clips').checked && !detail[row.key]?.clip) return false;
    if (mode === 'flagged' && !row.issues.length) return false;
    if (mode === 'reviewed' && !decisions.has(row.key)) return false;
    return [row.key,robot(row.dataset),row.task,'episode '+number(row),...row.codes.map(fault)]
      .some(value => value.toLowerCase().includes(query));
  });
  $('count').textContent = visible.length;
  $('work').hidden = !visible.length;
  $('noResults').hidden = !!visible.length;
  if (!visible.length) video.pause();
  for (const b of $('modes').children) b.setAttribute('aria-pressed',b.dataset.mode === mode);
  const previous = $('list').scrollTop;
  $('list').innerHTML = visible.map(row => {
    const d = detail[row.key], reviewed = decisions.get(row.key);
    const badge = reviewed ? verdict[reviewed] : row.codes.length ? fault(row.codes[0]) : 'No flags';
    const thumb = d?.clip && d.thumbnail != null
      ? `<span class="thumb pic" style="background-position:center ${d.thumbnail * 100 / Math.max(1,clipCount-1)}%"></span>`
      : `<span class="thumb">${icon(row.codes.includes('video_missing')?'video-off':'rows-3')}</span>`;
    return `<button class="row" aria-current="${selected === row}" data-rank="${row.rank}">
      ${thumb}<span><strong>Episode ${escapeText(number(row))}</strong>
      <small>${escapeText(robot(row.dataset))} · ${row.seconds.toFixed(1)}s</small>
      <em class="${reviewed?'done':row.issues.length?'issue':''}">${escapeText(badge)}</em></span>
      <span class="rank">${reviewed?icon('circle-check'):'#'+row.rank}</span></button>`;
  }).join('') || `<div style="padding:22px"><p>${mode==='reviewed' && !decisions.size?'Your reviewed episodes will appear here.':'No matching episodes.'}</p><br><button class="text" id="clear">Show all episodes</button></div>`;
  if ($('clear')) $('clear').onclick = resetFilters;
  $('list').scrollTop = previous;
  if (reveal) {
    const active = $('list').querySelector('[aria-current=true]');
    if (active) {
      const parent = $('list').getBoundingClientRect(), rect = active.getBoundingClientRect();
      if (rect.top < parent.top) $('list').scrollTop += rect.top-parent.top;
      if (rect.bottom > parent.bottom) $('list').scrollTop += rect.bottom-parent.bottom;
    }
  }
  const count = flagged.filter(r => decisions.has(r.key)).length;
  $('progress').innerHTML = `<div class="line">Flags reviewed <span class="push">${count} / ${flagged.length}</span></div>
    <div class="meter"><i style="width:${100*count/Math.max(1,flagged.length)}%"></i></div>`;
  const pos = visible.indexOf(selected);
  $('prev').disabled = pos <= 0;
  $('next').disabled = !visible.length || pos === visible.length-1;
}

const clipCount = Object.values(detail).filter(d => d.clip).length;
function resetFilters() {
  mode = 'all';
  $('dataset').value = $('search').value = '';
  $('clips').checked = false;
  renderQueue(true);
}
$('resetQueue').onclick = resetFilters;
function openQueue(open) {
  $('review').classList.toggle('open',open);
  if (open) renderQueue(true);
}
$('openQueue').onclick = () => openQueue(true);
$('closeQueue').onclick = $('scrim').onclick = () => openQueue(false);
$('filters').onclick = () => {
  $('options').hidden = !$('options').hidden;
  $('filters').setAttribute('aria-expanded',!$('options').hidden);
};
$('reset').onclick = resetFilters;
$('list').onclick = e => {
  const button = e.target.closest('[data-rank]');
  if (button) choose(queue.find(r => r.rank === Number(button.dataset.rank)));
};
function filter() {
  renderQueue();
  $('list').scrollTop = 0;
  if (visible.length && !visible.includes(selected)) choose(visible[0],true);
}
$('search').oninput = $('dataset').onchange = $('clips').onchange = filter;
$('modes').onclick = e => {
  const button = e.target.closest('[data-mode]');
  if (button) { mode = button.dataset.mode; filter(); }
};
function step(direction) {
  const pos = visible.indexOf(selected);
  const row = visible[pos+direction];
  if (row) choose(row);
}
$('prev').onclick = () => step(-1);
$('next').onclick = () => step(1);

function findings() {
  const row = selected;
  $('status').textContent = 'Rank #' + row.rank;
  $('finding').innerHTML = row.issues.map((issue,index) => {
    let extra = '';
    if (issue.start_s != null) {
      const end = Math.min(row.seconds,issue.start_s + issue.frames / summary.datasets[row.dataset].fps);
      extra = `<button class="text replay" data-start="${issue.start_s}" title="Replay with context">${icon('play')}${fmt(issue.start_s)} – ${fmt(end)}</button>`;
    } else if (issue.offset_s != null) {
      extra = `<span class="bad">${Math.round(issue.offset_s*1000)} ms relative to dataset</span>`;
    }
    return `<div class="alert"><strong class="line">${icon('triangle-alert')}${escapeText(fault(issue.code))}</strong>
      <p>${escapeText(issue.detail)}</p>${extra}</div>`;
  }).join('') || `<div class="alert clean"><strong class="line">${icon('circle-check')}No flags</strong>
    <p>No automatic check crossed its threshold.</p></div>`;
  const fields = [['Priority score',row.score.toFixed(2)],['Frames',row.frames.toLocaleString()],
    ['Joint channels',summary.datasets[row.dataset].robot_state_dims]];
  if (event) fields.push(['Frozen frames',event.frames+' · '+fmt(event.end-event.start)]);
  $('facts').innerHTML = fields.map(([name,value]) => `<div class="fact">${name}<b>${value}</b></div>`).join('') +
    '<div class="fact"><button class="text" id="evidence">All checks '+icon('chevron-right')+'</button></div>';
  $('evidence').onclick = showChecks;
  for (const b of document.querySelectorAll('.replay')) b.onclick = () => {
    if (!record?.clip) return;
    seek(Number(b.dataset.start)-.55);
    play();
  };
  if (record?.comparison) {
    $('finding').querySelector('.alert').insertAdjacentHTML('beforeend',
      '<button class="text" id="compare">'+icon('layers-3')+'Compare frames</button>');
    $('compare').onclick = compareFrames;
  }
  renderDecision();
}
function compareFrames() {
  video.pause();
  const {row, indices} = record.comparison;
  const [first,last] = indices;
  const maxRow = Object.values(detail).filter(d => d.comparison).length-1;
  const images = indices.map((i,n) => `<button data-time="${record.t[i]}">
    <span class="still" style="background-position:${100*n}% ${100*row/Math.max(1,maxRow)}%"></span>
    ${n===0?'Start':'End'} · ${fmt(record.t[i])}</button>`).join('');
  const changes = record.joints.map((values,i) => ({
    name:record.names[i] || 'Joint '+i, change:Math.abs(values[last]-values[first])
  })).sort((a,b) => b.change-a.change);
  const bars = changes.slice(0,4).map(({name,change},i) => `
    <div class="diff">${escapeText(name)}<div class="meter"><i style="width:${100*change}%;background:${palette[i]}"></i></div>
      <b>${(change*100).toFixed(1)}%</b></div>`).join('');
  modal('Inside the freeze',`<p>Episode ${escapeText(number(selected))} · Two preview frames sampled ${fmt(record.t[last]-record.t[first])} apart. Select a frame to seek.</p>
    <div class="pair">${images}</div><h3>Largest changes in joint position</h3>${bars}
    <p>Absolute change between samples, as a percentage of each joint’s range in this episode. The camera check runs on the original frames.</p>`);
  for (const b of document.querySelectorAll('.pair button')) b.onclick = () => {
    $('dialog').close();
    seek(Number(b.dataset.time));
  };
}
function showChecks() {
  const evidence = Object.entries(selected.evidence || {}).sort((a,b) => b[1]-a[1]);
  modal('Check evidence',`<p>Each value is relative to its check threshold. A value of 1.0 reaches that threshold. Priority combines flag severity and the strongest near miss, capped at 0.99.</p>
    ${evidence.map(([key,value]) => `<div class="fact"><span class="${selected.codes.includes(key)?'bad':''}">${escapeText(fault(key))}</span><b>${value.toFixed(3)}</b></div>`).join('')}
    <a class="btn" rel="noopener" target="_blank" href="https://huggingface.co/datasets/lerobot/${encodeURIComponent(selected.dataset)}">Source dataset ${icon('external-link')}</a>`);
}
function renderDecision() {
  const decision = decisions.get(selected.key);
  $('decision').innerHTML = decision ?
    `<div class="line good">${icon('circle-check')}${verdict[decision]}<button class="btn push" data-action="">Undo</button></div>` :
    `<div class="line"><button class="btn" data-action="${selected.issues.length?'dismiss':'investigate'}">${icon(selected.issues.length?'x':'flag')}${selected.issues.length?'Dismiss':'Flag'}</button>
    <button class="btn primary" data-action="${selected.issues.length?'confirm':'accept'}">${icon('check')}${selected.issues.length?'Confirm':'Accept'}</button></div>`;
}
$('decision').onclick = e => {
  const button = e.target.closest('[data-action]');
  if (!button) return;
  const value = button.dataset.action;
  if (value) decisions.set(selected.key,value);
  else decisions.delete(selected.key);
  try {
    if (value) localStorage.setItem(reviewKey(selected),value);
    else localStorage.removeItem(reviewKey(selected));
    notify(value?'Decision saved in this browser':'Decision removed');
  } catch { notify('Saved for this session only. Export to keep your review.'); }
  renderDecision();
  filter();
};

function choose(row,keepDrawer=false) {
  if (!keepDrawer) openQueue(false);
  video.pause();
  cancelAnimationFrame(anim);
  selected = row;
  record = detail[row.key];
  const info = summary.datasets[row.dataset];
  const timed = row.issues.find(i => i.start_s != null);
  event = timed ? {start:timed.start_s, end:Math.min(row.seconds,timed.start_s+timed.frames/info.fps), frames:timed.frames,code:timed.code} : null;
  $('episode').textContent = 'Episode ' + number(row);
  $('task').textContent = row.task;
  $('robot').textContent = robot(row.dataset);
  const cameraName = info.camera.split('.').pop().replace(/^cam_/,'').replaceAll('_',' ').toUpperCase();
  $('camera').innerHTML = icon('video') + (cameraName === 'IMAGE' ? 'CAMERA' : escapeText(cameraName)+' CAM');
  $('rate').textContent = info.fps+' FPS';
  $('duration').textContent = fmt(row.seconds);
  $('seek').max = row.seconds;
  $('region').hidden = !event;
  if (event) {
    $('region').style.left = event.start*100/row.seconds+'%';
    $('region').style.width = (event.end-event.start)*100/row.seconds+'%';
  }
  loop = false;
  $('loop').setAttribute('aria-pressed',false);
  $('loop').title = event?'Loop flagged interval with context':'Loop episode';
  $('loop').setAttribute('aria-label',$('loop').title);
  $('empty').hidden = Boolean(record?.clip);
  video.hidden = !record?.clip;
  $('transport').hidden = !record?.clip;
  if (record?.clip) {
    video.src = record.clip;
    video.playbackRate = speed;
  } else {
    video.removeAttribute('src');
    video.load();
    const missing = row.codes.includes('video_missing');
    $('empty').innerHTML = icon(missing?'video-off':'film') +
      (missing?'<h2>No video at recorded span</h2><p>The recorded camera span returned no frames. The joint trace is available below.</p>':
        '<h2>Metadata only</h2><p>The public sample includes footage for '+clipCount+' episodes. Use the inspection panel to explore the recorded checks.</p><button class="btn" id="showClips">Show episodes with video</button>');
    if ($('showClips')) $('showClips').onclick = () => {
      resetFilters();
      $('clips').checked = true;
      $('options').hidden = false;
      $('filters').setAttribute('aria-expanded',true);
      filter();
    };
  }
  time = 0;
  $('telemetry').hidden = !record;
  channels = record ? record.joints.slice(0,4).map((_,index) => index) : [];
  renderQueue(true);
  findings();
  renderLegend();
  updatePlayer();
  plot();
  if (location.hash !== makeLink(row)) history.replaceState(null,'',makeLink(row));
}
video.onloadedmetadata = () => {
  if (!record?.clip) return;
  video.playbackRate = speed;
  seek(event ? Math.max(0,event.start-.38) : 0);
};
video.onerror = () => {
  if (!record?.clip || !video.getAttribute('src')) return;
  $('empty').innerHTML = icon('video-off')+'<h2>Preview unavailable</h2><p>Check the clip file or try a browser with H.264 support.</p>';
  $('empty').hidden = false;
  video.hidden = $('transport').hidden = true;
};
function seek(seconds) {
  time = cap(seconds,selected.seconds);
  if (record?.clip && video.readyState >= 1) video.currentTime = Math.min(time, video.duration);
  updatePlayer();
}
function updatePlayer() {
  $('current').textContent = fmt(time);
  $('seek').value = time;
  $('played').style.width = time / selected.seconds * 100 + '%';
  const marker = $('cursor');
  marker.style.left = (34 + time/selected.seconds*($('plot').clientWidth-50))+'px';
  marker.firstChild.textContent = fmt(time);
  marker.firstChild.style.transform = time/selected.seconds > .93 ? 'translateX(-85%)':'translateX(-50%)';
  $('eventTag').hidden = !event || time < event.start || time >= event.end || !record?.clip;
  if (!$('eventTag').hidden) $('eventTag').textContent = fault(event.code);
  const label = video.paused?'Play':'Pause';
  if ($('play').title !== label) {
    $('play').innerHTML = icon(label.toLowerCase());
    $('play').title = label;
    $('play').setAttribute('aria-label',label);
  }
}
function tick() {
  time = video.currentTime;
  if (loop && event && time >= event.end+.4) seek(event.start-.4);
  updatePlayer();
  if (!video.paused) anim = requestAnimationFrame(tick);
}
async function play() {
  if (!record?.clip) return;
  try { await video.play(); }
  catch(error) { if (error.name !== 'AbortError') notify('Playback unavailable. Try opening the clip in another browser.'); }
}
video.onplay = () => { cancelAnimationFrame(anim); tick(); };
video.onpause = () => { cancelAnimationFrame(anim); updatePlayer(); };
video.onseeked = () => { if (record?.clip) {time = video.currentTime; updatePlayer();} };
video.onended = () => { if (loop) {seek(event?event.start-.4:0);play();} };
video.onclick = $('play').onclick = () => video.paused?play():video.pause();
$('seek').oninput = e => seek(Number(e.target.value));
function stepFrame(direction) {
  if (!record?.clip) return;
  video.pause();
  const fps = summary.datasets[selected.dataset].fps;
  seek((Math.round(time*fps)+direction)/fps);
}
$('back').onclick = () => stepFrame(-1);
$('forward').onclick = () => stepFrame(1);
$('loop').onclick = () => {
  loop = !loop;
  $('loop').setAttribute('aria-pressed',loop);
  if (loop) { if (event) seek(event.start-.4); play(); }
};
$('speed').onchange = e => {speed = Number(e.target.value); video.playbackRate = speed;};
$('full').onclick = async () => {
  if (document.fullscreenElement) await document.exitFullscreen();
  else if ($('player').requestFullscreen) await $('player').requestFullscreen();
  else if (video.webkitEnterFullscreen) video.webkitEnterFullscreen();
  else notify('Fullscreen is unavailable in this browser');
};

function renderLegend() {
  if (!record) return;
  $('legend').innerHTML = channels.map((id,i) =>
    `<button data-channel="${id}" aria-pressed="true"><i class="dot" style="--color:${palette[i]}"></i>${escapeText(record.names[id] || 'Joint '+id)}</button>`).join('');
  $('interval').textContent = event ? fault(event.code)+' · '+fmt(event.start)+' – '+fmt(event.end) : '';
  $('traceNote').textContent = 'Normalized per joint · '+record.t.length+' samples';
}
$('legend').onclick = e => {
  const channel = e.target.closest('button');
  if (!channel) return;
  channel.setAttribute('aria-pressed',channel.getAttribute('aria-pressed')!=='true');
  plot();
};
$('channels').onclick = () => {
  modal('Joint channels','<p>Choose up to six traces to compare.</p><div class="channelsGrid">'+
    record.joints.map((_,i)=>`<label><input type="checkbox" value="${i}" ${channels.includes(i)?'checked':''}>${escapeText(record.names[i]||'Joint '+i)}</label>`).join('')+
    '</div><button class="btn primary" id="apply">Apply selection</button>');
  const checked = () => Array.from($('dialogBody').querySelectorAll('input:checked'));
  const limit = () => {
    const n = checked().length;
    $('apply').disabled = n===0;
    for (const input of $('dialogBody').querySelectorAll('input')) input.disabled = !input.checked && n>=6;
  };
  $('dialogBody').querySelector('.channelsGrid').onchange = limit;
  limit();
  $('apply').onclick = () => {
    channels = checked().map(box => Number(box.value));
    $('dialog').close();
    renderLegend();
    plot();
  };
};
function plot() {
  const c = $('plot');
  if (!record || !c.clientWidth) return;
  const ctx = c.getContext('2d'), w = c.clientWidth, h = c.clientHeight;
  const scale = window.devicePixelRatio || 1;
  c.width = w*scale;
  c.height = h*scale;
  ctx.scale(scale,scale);
  const left = 34, right = w-16, top = 12, bottom = h-26;
  const x = t => left + t/selected.seconds * (right-left);
  const y = v => bottom - v * (bottom-top);
  function line(x0,y0,x1,y1,color) {
    ctx.strokeStyle = color;
    ctx.beginPath();
    ctx.moveTo(x0,y0);
    ctx.lineTo(x1,y1);
    ctx.stroke();
  }
  ctx.font = '11px Mono, monospace';
  ctx.fillStyle = '#999fab';
  ctx.textAlign = 'right';
  for (let i=0;i<=4;i++) {
    line(left,y(i/4),right,y(i/4),'#2b2e35');
    if (i%2===0) ctx.fillText((i/4).toFixed(1),left-10,y(i/4)+4);
  }
  ctx.textAlign = 'center';
  const step = Math.max(.5,Math.ceil(selected.seconds*55/(right-left)));
  for (let t=0;t<selected.seconds-step*.45;t+=step) {
    line(x(t),top,x(t),bottom,'#272a30');
    ctx.fillText(t+'s',x(t),h-5);
  }
  ctx.fillText(Number(selected.seconds.toFixed(1))+'s',right,h-5);
  if (event) {
    ctx.fillStyle = '#ff875224';
    ctx.fillRect(x(event.start),top,x(event.end)-x(event.start),bottom-top);
    ctx.setLineDash([3,3]);
    for (const sec of [event.start,event.end]) line(x(sec),top,x(sec),bottom,'#ff8752bc');
    ctx.setLineDash([]);
  }
  ctx.lineWidth = 1.65;
  ctx.lineJoin = 'round';
  channels.forEach((id,i) => {
    if ($('legend').children[i].getAttribute('aria-pressed')==='false') return;
    ctx.strokeStyle = palette[i];
    ctx.beginPath();
    record.joints[id].forEach((value,j) => ctx.lineTo(x(record.t[j]),y(value)));
    ctx.stroke();
  });
  updatePlayer();
}
const canvas = $('plot');
function scrub(e) {
  const pos = e.clientX-canvas.getBoundingClientRect().left-34;
  seek(pos/(canvas.clientWidth-50)*selected.seconds);
}
canvas.onpointerdown = e => {
  canvas.setPointerCapture(e.pointerId);
  dragging = true;
  scrub(e);
};
canvas.onpointermove = e => { if (dragging) scrub(e); };
canvas.onlostpointercapture = () => dragging = false;
new ResizeObserver(plot).observe(canvas);
document.fonts.ready.then(plot);

function datasetCards() {
  const cards = report.report_cards.map(card => {
    const name = card.dataset, data = summary.datasets[name], coverage = report.coverage[name];
    const cells = coverage.episodes_per_cell.slice().reverse().flat();
    const max = Math.max(...cells);
    const grid = cells.map(n=>`<i title="${n} episodes" style="background:${n?'rgba(255,137,81,'+(.18+.82*n/max)+')':'#292c32'}"></i>`).join('');
    const lag = data.sync_lag_frames ? `<p>Typical camera–joint lag: ${fmt(data.sync_lag_frames/data.fps)} (${data.sync_lag_frames} frames).</p>` : '';
    return `<article class="panel">
      <div class="line"><h2>${escapeText(robot(name))}</h2><span class="push grade ${card.grade==='A'?'good':'bad'}">${escapeText(card.grade)}</span></div>
      <p>${escapeText(card.tasks.join(' · '))}</p>
      <div class="line">${card.flagged} / ${card.episodes} flagged <span class="push">${card.median_seconds}s median · ${data.fps} FPS</span></div>
      <div class="cover"><div class="heat" style="grid-template-columns:repeat(${coverage.grid},1fr)">${grid}</div>
      <div><h3>Joint space coverage</h3><p>${coverage.thin_cells} of ${coverage.occupied_cells} visited cells appear in 5% or fewer episodes.</p>
      <p>Two principal components explain ${Math.round(coverage.explained_variance_2pc*100)}% of variance.</p></div></div>
      ${Object.entries(card.issues).map(([key,n])=>`<p class="bad">${n} × ${escapeText(fault(key))}</p>`).join('')}
      ${lag}${card.quirks.map(q=>'<p>'+escapeText(q)+'</p>').join('')}
      <div class="line"><button class="btn" data-dataset="${escapeText(name)}">View episodes</button>
      <a class="push" target="_blank" rel="noopener" href="https://huggingface.co/datasets/lerobot/${encodeURIComponent(name)}">Source ${icon('external-link')}</a></div>
    </article>`;
  });
  $('datasets').innerHTML = `<h1>Datasets</h1><p>${summary.episodes} demonstrations · ${summary.frames.toLocaleString()} frames · ${flagged.length} flagged episodes</p>
    <div class="cards">${cards.join('')}</div><div class="note">Grades reflect the share of episodes without flags. Brighter cells show more visits within each dataset.
    <a href="https://github.com/Nurarara/RoboAudit/blob/main/scripts/report_card.py" target="_blank" rel="noopener">Grading method ${icon('external-link')}</a></div>`;
}
$('datasets').onclick = e => {
  const button = e.target.closest('[data-dataset]');
  if (!button) return;
  resetFilters();
  $('dataset').value = button.dataset.dataset;
  $('options').hidden = false;
  $('filters').setAttribute('aria-expanded',true);
  location.hash = makeLink(queue.find(r => r.dataset === button.dataset.dataset));
};
function metrics() {
  const pooled = evaluation.pooled, at15 = pooled['15%'];
  const rows = Object.entries(pooled).map(([budget,r]) => `
    <div class="evalRow"><div class="line">Review ${budget}<strong class="push">${r.found} / ${r.planted}</strong></div>
    <div class="meter"><i style="width:${r.found*100/r.planted}%"></i><b style="left:${r.random_mean*100/r.planted}%"></b></div>
    <p style="margin:0">Random expectation · ${r.random_mean}</p></div>`).join('');
  const family = Object.entries(evaluation.pooled_families).map(([key,r])=>`<div class="evalRow"><div class="line">${escapeText(fault(key))}
    <strong class="push">${r.flagged} / ${r.planted}</strong></div><div class="meter"><i style="width:${r.flagged*100/r.planted}%"></i></div></div>`).join('');
  $('evaluation').innerHTML = `<h1>Evaluation</h1><p>Five seeded trials · 115 episodes per trial · 17 faults planted in each trial</p>
  <div class="cards"><article class="panel"><h2>Recovery by review budget</h2>
  <div class="big">${Math.round(100*at15.found/at15.planted)}% recovery</div>
  <p>Reviewing the top 15% found ${at15.found} of ${at15.planted} planted faults. White ticks mark the expected random count.</p>${rows}</article>
  <article class="panel"><h2>Automatic flags by fault type</h2><p>These counts include every planted episode that triggered a check, at any rank.</p>${family}</article></div>
  <article class="note">Mean AUC ${evaluation.auc_mean} · ${evaluation.pooled_clean_flagged.join(' / ')} unmodified trial entries flagged
  <a href="https://github.com/Nurarara/RoboAudit/blob/main/EVALUATION.md" target="_blank" rel="noopener">Full protocol ${icon('external-link')}</a></article>
  <p>The trials reuse the same episode split. The joint spike check was revised after earlier runs, so these results describe this benchmark. Small spikes and similar task descriptions remain difficult.</p>`;
}

function route() {
  const [page,key] = location.hash.slice(1).split('/');
  const view = ['evaluation','datasets'].includes(page)?page:'review';
  for (const link of document.querySelectorAll('nav a')) {
    link.classList.toggle('active',link.hash === '#'+view);
    if (link.hash === '#'+view) link.setAttribute('aria-current','page');
    else link.removeAttribute('aria-current');
  }
  for (const main of document.querySelectorAll('main')) main.hidden = main.id !== view;
  video.pause();
  if (view === 'review') {
    const match = queue.find(row => encodeURIComponent(row.key)===key);
    if (match && !visible.includes(match) && $('dataset').value!==match.dataset) resetFilters();
    choose(match || selected || opening);
  }
  window.scrollTo(0,0);
}
window.onhashchange = route;
$('share').onclick = async () => {
  try { await navigator.clipboard.writeText(location.href); notify('Episode link copied'); }
  catch { modal('Episode link','<input readonly aria-label="Episode link" value="'+escapeText(location.href)+'">'); }
};
function exportCSV(rows) {
  const quote = value => {
    let text = String(value);
    if (typeof value === 'string' && /^[=+@\-\t\r]/.test(text)) text = "'"+text;
    return '"'+text.replaceAll('"','""')+'"';
  };
  const lines = [['rank','dataset','episode','task','seconds','score','flags','review_decision'],
    ...rows.map(row => [row.rank,row.dataset,number(row),row.task,row.seconds,row.score,row.codes.join('|'),decisions.get(row.key)||''])];
  const csv = lines.map(row => row.map(quote).join(',')).join('\r\n');
  const link = document.createElement('a');
  link.href = URL.createObjectURL(new Blob([csv],{type:'text/csv;charset=utf-8'}));
  link.download = 'roboaudit-'+rows.length+'-episodes.csv';
  link.click();
  setTimeout(()=>URL.revokeObjectURL(link.href),3000);
  $('dialog').close();
}
$('export').onclick = () => {
  modal('Export CSV','<p>Includes audit ranks, flags and your saved decisions.</p>');
  const choices = [['Full queue',queue],['Reviewed episodes',queue.filter(r=>decisions.has(r.key))]];
  if (visible.length !== queue.length && !$('review').hidden) choices.splice(1,0,['Current filter',visible]);
  for (const [title,rows] of choices) {
    const button = document.createElement('button');
    button.className = 'btn';
    button.textContent = title+' ('+rows.length+')';
    button.disabled = !rows.length;
    button.onclick = () => exportCSV(rows);
    $('dialogBody').append(button);
  }
};
$('shortcuts').onclick = () => modal('Review shortcuts',[
  ['Play or pause','Space'],['Next / previous episode','J / K'],['Step one frame','← / →'],
  ['Loop with context','L'],['Search','/'],['Keyboard shortcuts','?']
].map(([action,key])=>`<div class="fact">${action}<kbd>${key}</kbd></div>`).join(''));
document.onkeydown = e => {
  if (e.metaKey || e.altKey || e.ctrlKey || $('dialog').open || $('review').hidden) return;
  if (e.key === 'Escape') { openQueue(false); $('search').blur(); return; }
  if (e.target.matches('input,select,textarea') || (e.key===' ' && e.target.matches('button,a'))) return;
  const actions = {
    ' ':()=> $('play').click(), j:()=>step(1), k:()=>step(-1), l:()=>$('loop').click(),
    ArrowLeft:()=>stepFrame(-1), ArrowRight:()=>stepFrame(1),
    '/':()=>{ if (matchMedia('(max-width:1050px)').matches) openQueue(true); $('search').focus(); },
    '?':()=>$('shortcuts').click()
  };
  if (!visible.length && !['/','?'].includes(e.key)) return;
  if (Object.hasOwn(actions,e.key)) { e.preventDefault(); actions[e.key](); }
};
datasetCards();
metrics();
route();
