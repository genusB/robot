'use strict';
// Inspire RH56DFTP hand page. Shares $, owner, config, request and notice with app.js.
(() => {
  let hcfg = null, hstate = null, hgen = null, hbusy = false, liveTimer = null, simTimer = null;
  let steps = [], simStatus = null, simDrag = null, simPending = {azimuth:0, elevation:0, zoom:1};
  const pose = [1000, 1000, 1000, 1000, 1000, 1000], keep = [false, false, false, false, false, false];
  const KEEP = -1;
  const onHandTab = () => !$('hand').hidden;
  const owns = () => Boolean(hstate?.connected && hstate.owner === owner && hgen);
  const degrees = (dof, v) => { const [lo, hi] = hcfg.angle_degrees[dof]; return lo + (hi - lo) * v / 1000; };
  const clampInt = (value, lo, hi) => Math.min(hi, Math.max(lo, Math.round(Number(value) || 0)));
  const speed = () => clampInt($('handSpeed').value, 0, 1000);
  const force = () => clampInt($('handForce').value, 0, 3000);
  const angles = () => pose.map((v, i) => keep[i] ? KEEP : v);
  const post = (path, data, timeout) => request('/api/hand/' + path, data, timeout);
  const who = () => ({owner, generation: hgen});

  function say(message, error=false) { notice(message, error); }

  // ---------------------------------------------------------------- building
  function buildPose() {
    const box = $('handPose');
    hcfg.dofs.forEach((name, dof) => {
      const row = document.createElement('div'); row.className = 'hand-pose-row';
      const label = Object.assign(document.createElement('label'), {htmlFor: 'handPose' + dof, textContent: name});
      const input = Object.assign(document.createElement('input'), {type: 'range', min: 0, max: 1000, step: 10, value: pose[dof], id: 'handPose' + dof});
      const value = Object.assign(document.createElement('output'), {id: 'handPoseValue' + dof});
      const keepBox = Object.assign(document.createElement('label'), {className: 'hand-keep', title: 'Send −1: this DOF does not move'});
      const check = Object.assign(document.createElement('input'), {type: 'checkbox', id: 'handKeep' + dof});
      keepBox.append(check, document.createTextNode(' Keep'));
      input.addEventListener('input', () => { pose[dof] = Number(input.value); renderPose(); queueLive(); });
      check.addEventListener('change', () => { keep[dof] = check.checked; renderPose(); queueLive(); });
      row.append(label, input, value, keepBox); box.append(row);
    });
    renderPose();
  }
  function renderPose() {
    pose.forEach((v, dof) => {
      $('handPose' + dof).value = v; $('handPose' + dof).disabled = keep[dof];
      $('handKeep' + dof).checked = keep[dof];
      $('handPoseValue' + dof).textContent = keep[dof] ? 'keep' : `${v} · ${degrees(dof, v).toFixed(0)}°`;
    });
  }
  function buildTable() {
    hcfg.dofs.forEach((name, dof) => {
      const tr = document.createElement('tr');
      tr.innerHTML = '<td></td><td class="num"></td><td><div class="hand-bar"><i></i><b></b></div><span class="num"></span></td><td class="num"></td><td class="num"></td><td class="num"></td><td></td><td class="num"></td>';
      tr.cells[0].textContent = name; tr.id = 'handRow' + dof;
      $('handRows').append(tr);
    });
  }
  function buildTactile() {
    for (const [name, rows, cols] of hcfg.tactile) {
      const pad = document.createElement('figure'); pad.className = 'tactile-pad';
      const canvas = Object.assign(document.createElement('canvas'), {width: cols * 6, height: rows * 6, id: 'tactile_' + name});
      const caption = Object.assign(document.createElement('figcaption'), {textContent: name.replace('_', ' ')});
      const max = Object.assign(document.createElement('span'), {id: 'tactileMax_' + name, textContent: '0'});
      caption.append(' ', max); pad.append(canvas, caption); $('handTactile').append(pad);
    }
  }
  function buildPresets() {
    const box = $('handPresets'); box.replaceChildren();
    const groups = {};
    for (const m of hcfg.movements) (groups[m.group] ||= []).push(m);
    for (const [group, items] of Object.entries(groups)) {
      box.append(Object.assign(document.createElement('div'), {className: 'group-label', textContent: group.toUpperCase()}));
      const grid = document.createElement('div'); grid.className = 'hand-preset-grid';
      for (const m of items) {
        const cell = document.createElement('div'); cell.className = 'hand-preset';
        const play = Object.assign(document.createElement('button'), {type: 'button', className: 'action-button hand-play', textContent: m.label});
        play.title = (m.note ? m.note + ' ' : '') + `${m.steps.length} step${m.steps.length === 1 ? '' : 's'}.`;
        play.dataset.movement = m.id;
        play.addEventListener('click', () => playMovement({id: m.id}, m.label));
        cell.append(play);
        const edit = Object.assign(document.createElement('button'), {type: 'button', className: 'hand-mini', textContent: 'Edit', title: 'Copy its steps into the builder'});
        edit.addEventListener('click', () => { steps = m.steps.map(s => structuredClone(s)); $('handName').value = m.builtin ? m.label + ' (copy)' : m.label; renderSteps(); say(`Loaded "${m.label}" into the builder.`); });
        cell.append(edit);
        if (!m.builtin) {
          const del = Object.assign(document.createElement('button'), {type: 'button', className: 'hand-mini danger', textContent: 'Delete'});
          del.addEventListener('click', () => deleteMovement(m));
          cell.append(del);
        }
        grid.append(cell);
      }
      box.append(grid);
    }
    setButtons();
  }

  // ---------------------------------------------------------------- steps
  function currentStep() {
    const withLimits = $('handStepLimits').checked;
    return {angles: angles(), speed: withLimits ? Array(6).fill(speed()) : null, force: withLimits ? Array(6).fill(force()) : null, hold: 0, timeout: 3};
  }
  function renderSteps() {
    const body = $('handSteps'); body.replaceChildren();
    steps.forEach((s, index) => {
      const tr = document.createElement('tr');
      const cell = text => { const td = document.createElement('td'); td.textContent = text; tr.append(td); return td; };
      cell(String(index + 1));
      cell(s.angles.map(v => v === KEEP ? '–' : v).join(' ')).className = 'num';
      cell(s.speed ? String(s.speed[0]) + (new Set(s.speed).size > 1 ? '…' : '') : 'prev.');
      cell(s.force ? String(s.force[0]) + (new Set(s.force).size > 1 ? '…' : '') + ' g' : 'prev.');
      for (const [key, lo, hi] of [['hold', 0, 30], ['timeout', 0.2, 30]]) {
        const td = document.createElement('td');
        const input = Object.assign(document.createElement('input'), {type: 'number', min: lo, max: hi, step: 0.1, value: s[key], className: 'hand-num'});
        input.addEventListener('change', () => { s[key] = Math.min(hi, Math.max(lo, Number(input.value) || lo)); input.value = s[key]; });
        td.append(input); tr.append(td);
      }
      const tools = document.createElement('td'); tools.className = 'hand-step-tools';
      for (const [label, title, fn] of [['Load', 'Put this step on the sliders', () => loadStep(s)], ['↑', 'Move up', () => moveStep(index, -1)],
                                        ['↓', 'Move down', () => moveStep(index, 1)], ['✕', 'Delete step', () => { steps.splice(index, 1); renderSteps(); }]]) {
        const b = Object.assign(document.createElement('button'), {type: 'button', className: 'hand-mini', textContent: label, title});
        b.addEventListener('click', fn); tools.append(b);
      }
      tr.append(tools); body.append(tr);
    });
    $('handStepsEmpty').hidden = steps.length > 0;
    setButtons();
  }
  function loadStep(s) {
    s.angles.forEach((v, i) => { keep[i] = v === KEEP; if (v !== KEEP) pose[i] = v; });
    if (s.speed) $('handSpeed').value = s.speed[0];
    if (s.force) $('handForce').value = s.force[0];
    renderLimits(); renderPose();
  }
  function moveStep(index, delta) {
    const to = index + delta;
    if (to < 0 || to >= steps.length) return;
    [steps[index], steps[to]] = [steps[to], steps[index]]; renderSteps();
  }

  // ---------------------------------------------------------------- commands
  async function act(fn, success) {
    try { const result = await fn(); if (success) say(success); return result; }
    catch (error) { say(error.message, true); }
    finally { await refresh(); }
  }
  async function sendPose(live=false) {
    if (!owns()) return;
    const body = {...who(), angles: angles(), speed: Array(6).fill(speed()), force: Array(6).fill(force())};
    if (live) { try { await post('command', body, 1500); } catch (error) { say(error.message, true); } return; }
    await act(() => post('command', body), 'Pose sent. Watch the hand to verify it.');
  }
  function queueLive() {
    if (!$('handLive').checked || !owns() || liveTimer) return;
    liveTimer = setTimeout(() => { liveTimer = null; sendPose(true); }, 120);
  }
  async function playMovement(what, label) {
    if (!owns()) { say('Enable hand control first.', true); return; }
    // Speed and force sliders apply to steps that do not set their own.
    await post('command', {...who(), speed: Array(6).fill(speed()), force: Array(6).fill(force())}).catch(() => {});
    await act(() => post('play', {...who(), ...what, loop: $('handLoop').checked, label}), `Playing "${label}". Stop or Esc holds the hand.`);
  }
  async function deleteMovement(m) {
    await act(() => post('delete', {id: m.id}), `Deleted "${m.label}".`);
    await reloadConfig();
  }
  async function stopHand(message='Stop: the hand holds its current position.') {
    streaming = false; clearTimeout(streamTimer);
    try { await post('stop', {}, 2000); say(message); }
    catch (error) { say('Stop not confirmed: ' + error.message + ' Use the hand\'s power switch if it keeps moving.', true); }
    await refresh();
  }
  function release(reason) {
    if (streaming) { streaming = false; clearTimeout(streamTimer); }
    recording = false;
    if (!hgen) return;
    hgen = null;
    fetch('/api/hand/disable', {method: 'POST', headers: {'Content-Type': 'application/json', 'X-Control-Token': config.token},
                                body: JSON.stringify({owner}), keepalive: true}).catch(() => {});
    say(reason);
    setButtons();
  }
  async function heartbeat() {
    if (hgen && hstate?.connected) {
      try { await post('heartbeat', who(), 1200); }
      catch (error) { hgen = null; say('Hand control ended: ' + error.message, true); }
    }
    setTimeout(heartbeat, 400);
  }

  // ---------------------------------------------------------------- rendering
  function setButtons() {
    const connected = Boolean(hstate?.connected), mine = owns();
    $('handConnect').disabled = hbusy || connected;
    $('handDisconnect').disabled = hbusy || !connected;
    $('handTarget').disabled = $('handAddress').disabled = $('handPort').disabled = hbusy || connected;
    $('handEnable').disabled = hbusy || !connected || Boolean(hstate?.owner && !mine);
    $('handEnable').textContent = mine ? '◈  Disable hand control' : hstate?.owner ? 'Controlled by another tab' : '◇  Enable hand control';
    $('handEnable').classList.toggle('is-armed', mine);
    $('handClear').disabled = !mine;
    $('handSend').disabled = $('handCopy').disabled = !mine;
    $('handPlay').disabled = !mine || steps.length === 0;
    document.querySelectorAll('.hand-play').forEach(b => { b.disabled = !mine; });
  }
  function renderLimits() {
    $('handSpeedLabel').textContent = speed();
    $('handForceLabel').textContent = force() + ' g';
  }
  function render() {
    const s = hstate;
    if (!s) return;
    const sim = s.target === 'sim';
    $('handBadge').textContent = !s.connected ? 'OFFLINE' : sim ? 'SIMULATOR' : 'LIVE HAND';
    $('handBadge').className = 'pill ' + (!s.connected ? 'neutral' : sim ? 'sim' : 'live');
    $('handLink').textContent = s.connected ? `${s.address}:${s.port}` : 'NOT CONNECTED';
    if (s.connected) $('handPort').value = s.port;            // the fields show the actual connection
    const st = s.state || {};
    hcfg.dofs.forEach((name, dof) => {
      const row = $('handRow' + dof); if (!row) return;
      const target = st.angle_set?.[dof], actual = st.angle_act?.[dof];
      row.cells[1].textContent = target === undefined ? '—' : target === KEEP ? 'keep' : target;
      row.querySelector('.hand-bar i').style.width = actual === undefined ? '0' : actual / 10 + '%';
      row.querySelector('.hand-bar b').style.left = target === undefined || target < 0 ? '-10px' : target / 10 + '%';
      row.cells[2].querySelector('span').textContent = actual ?? '—';
      row.cells[3].textContent = actual === undefined ? '—' : degrees(dof, actual).toFixed(0) + '°';
      row.cells[4].textContent = st.force_act ? st.force_act[dof] + ' g' : '—';
      row.cells[5].textContent = st.current ? st.current[dof] + ' mA' : '—';
      const errors = st.error_text?.[dof] || [];
      row.cells[6].textContent = errors.length ? errors.join(', ') : (st.status_text?.[dof] ?? '—');
      row.cells[6].className = errors.length ? 'danger-text' : st.status?.[dof] === 3 ? 'hand-force' : '';
      row.cells[7].textContent = st.temp ? st.temp[dof] + ' °C' : '—';
    });
    for (const [name, rows, cols] of hcfg.tactile) {
      const pad = s.tactile?.[name], canvas = $('tactile_' + name), ctx = canvas.getContext('2d');
      $('tactileMax_' + name).textContent = pad ? pad.max : '—';
      for (let r = 0; r < rows; r++) for (let c = 0; c < cols; c++) {
        const v = pad ? pad.values[r * cols + c] / 4095 : 0;
        ctx.fillStyle = `hsl(${220 - 220 * v}, ${v > 0 ? 80 : 10}%, ${v > 0 ? 35 + 25 * v : 90}%)`;
        ctx.fillRect(c * 6, r * 6, 5, 5);
      }
    }
    $('handTactileNote').textContent = s.tactile_ok === false ? 'NOT AVAILABLE ON THIS HAND' : s.connected && sim ? 'SIMULATED · APPROXIMATE' : '17 PADS · 0–4095';
    const playing = s.player;
    $('handPlaying').hidden = !playing;
    if (playing) $('handPlaying').textContent = `Playing "${playing.label}": step ${playing.index + 1} of ${playing.steps}${playing.loop ? ' · looping' : ''}`;
    document.querySelectorAll('.hand-play').forEach(b => b.classList.toggle('is-playing', Boolean(playing && b.textContent === playing.label)));
    const log = $('handEvents'); log.replaceChildren();
    for (const e of s.events || []) {
      const li = document.createElement('li'), time = document.createElement('time'), msg = document.createElement('span');
      time.textContent = e.time; msg.textContent = e.message; li.className = e.level; li.append(time, msg); log.append(li);
    }
    if (hgen && s.owner !== owner) hgen = null;
    setButtons();
  }
  async function refresh() {
    try { hstate = await request('/api/hand/status'); render(); } catch (_) { /* app.js reports a dead service */ }
  }
  async function poll() { if (onHandTab()) await refresh(); setTimeout(poll, onHandTab() ? 250 : 1000); }
  async function reloadConfig() { hcfg = await request('/api/hand/config'); buildPresets(); }

  // ---------------------------------------------------------------- simulator view
  function renderSim(status) {
    simStatus = status;
    const wanted = onHandTab() && $('handTarget').value === 'sim';
    const running = Boolean(wanted && status?.running);
    $('handSim').hidden = !running;
    $('handSimMissing').hidden = !wanted || running;
    $('handViewTag').textContent = running ? 'SIMULATOR VIEW + STATE' : 'LIVE STATE';
    const img = $('handView');
    if (running && !img.getAttribute('src')) img.src = '/hand/sim/stream.mjpg?t=' + Date.now();
    if (!running && img.getAttribute('src')) img.removeAttribute('src');
    // The view shows the hand simulator on its own Modbus port; connect to that one, not another simulator's hand.
    const port = running ? status.service?.port : null;
    if (port && !hstate?.connected && document.activeElement !== $('handPort')) $('handPort').value = port;
    const other = Boolean(port && hstate?.connected && hstate.target === 'sim' && hstate.port !== port);
    $('handSimWarning').hidden = !other;
    if (other) $('handSimWarning').textContent = `This view shows the hand simulator on port ${port}, but the console is connected to port ${hstate.port} `
      + '(another simulator, such as the robot + hands one), so nothing here moves. Disconnect, then connect again.';
    if (!running) return;
    const h = status.service || {};
    $('handObject').value = h.object || 'none';
    $('handSimStatus').textContent = `Real time ${status.realtime.toFixed(2)}× · ${h.side || ''} hand · object ${h.object} · ${h.writes} writes` +
      (h.rejected ? ` · ${h.rejected} rejected` : '') + (h.event ? ' — ' + h.event : '');
  }
  async function pollSim() {
    try { renderSim(onHandTab() ? await request('/api/hand/sim/status', undefined, 2500) : null); } catch (_) { renderSim(null); }
    setTimeout(pollSim, 1000);
  }
  async function simControl(control) {
    try { renderSim(await post('sim', {control}, 3000)); } catch (error) { say(error.message, true); }
  }
  function queueCamera() {
    if (simTimer) return;
    simTimer = setTimeout(() => { const camera = simPending; simPending = {azimuth:0, elevation:0, zoom:1}; simTimer = null; simControl({camera}); }, 70);
  }


  // ---------------------------------------------------------------- camera control (WiLoR tracker)
  let tracker = null, streaming = false, streamTimer = null, recording = false, lastRecorded = null, lastRecordAt = 0, liveConfirmed = false;
  const COUNTDOWN = 3;
  function buildTrackerValues() {
    hcfg.dofs.forEach((name, dof) => {
      const row = Object.assign(document.createElement('div'), {className: 'camera-value'});
      row.append(Object.assign(document.createElement('span'), {textContent: name}),
                 Object.assign(document.createElement('div'), {className: 'hand-bar camera-bar', innerHTML: '<i></i><b></b>'}),
                 Object.assign(document.createElement('output'), {id: 'trackerValue' + dof, textContent: '—'}));
      $('trackerValues').append(row);
    });
  }
  function trackerFresh() {
    const t = tracker?.tracking;
    return Boolean(tracker?.running && t?.detected && t.values && (tracker.now - t.time) < 0.5);
  }
  function renderTracker() {
    const running = Boolean(tracker?.running) && onHandTab();
    const img = $('trackerView');
    if (running && !img.getAttribute('src')) img.src = '/hand/tracker/stream.mjpg?t=' + Date.now();
    if (!running && img.getAttribute('src')) img.removeAttribute('src');
    $('trackerOff').hidden = running;
    const t = tracker?.tracking || {};
    $('trackerBadge').textContent = !tracker?.running ? 'TRACKER OFF' : !tracker.ready ? 'LOADING' : !tracker.mano ? 'DETECTOR ONLY' : t.detected ? 'TRACKING' : 'NO HAND';
    $('trackerBadge').className = 'pill ' + (trackerFresh() ? 'armed' : tracker?.running ? 'sim' : 'neutral');
    $('trackerInfo').textContent = tracker?.running ? `${tracker.device} · ${tracker.fps} FPS · ${tracker.latency_ms} MS` : 'WILOR · 3D HAND RECONSTRUCTION ON THE GPU';
    $('trackerStatus').textContent = !tracker?.running ? 'Not running. Start it with the command shown on the left (first time: run the setup, see the hand guide).'
      : tracker.error ? tracker.error
      : `Running on ${tracker.device}, ${tracker.fps} frames/s, ${tracker.latency_ms} ms per frame. ` + (t.detected ? `Your ${t.side} hand, confidence ${t.confidence}.` : 'Show your hand to the camera.');
    const actual = hstate?.state?.angle_act;
    hcfg.dofs.forEach((_, dof) => {
      const v = t.values?.[dof];
      const row = $('trackerValue' + dof).parentElement;
      row.querySelector('i').style.width = v === undefined ? '0' : v / 10 + '%';
      row.querySelector('b').style.left = actual ? actual[dof] / 10 + '%' : '-10px';
      $('trackerValue' + dof).textContent = v === undefined ? '—' : v;
    });
    const cal = tracker?.calibration?.custom;
    $('calibState').textContent = !cal ? '' : cal.open && cal.closed ? 'CALIBRATED' : cal.open || cal.closed ? 'HALF CALIBRATED' : 'DEFAULT RANGES';
    if (tracker?.running && document.activeElement !== $('trackerCamera')) $('trackerCamera').value = String(tracker.camera);
    if (tracker?.running && document.activeElement !== $('trackerHand')) $('trackerHand').value = tracker.hand;
    if (tracker?.running) $('trackerMirror').checked = tracker.mirror;
    $('trackerAssist').disabled = !tracker?.running || Boolean(tracker.assist_error);
    if (tracker?.running) $('trackerAssist').checked = Boolean(tracker.assist);
    $('trackerAssist').parentElement.title = tracker?.assist_error || $('trackerAssist').parentElement.title;
    const a = t.assist;
    $('assistState').textContent = !tracker?.assist || !a ? '' : a.pinch > 0 ? `OK/PINCH ${Math.round(a.pinch * 100)}%`
      : a.fist > 0 ? `THUMB ACROSS ${Math.round(a.fist * 100)}%` : '';
    const sim = hstate?.target === 'sim';
    const canStream = owns() && Boolean(tracker?.running && tracker.mano);
    $('streamStart').disabled = !canStream || streaming;
    $('streamEnd').disabled = !streaming;
    $('streamHelp').textContent = !hstate?.connected ? 'Connect a hand (01) and enable hand control first.'
      : !owns() ? 'Enable hand control (01) first.'
      : !tracker?.mano ? 'Waiting for full tracking (MANO model).'
      : `Start control to make the ${sim ? 'simulated' : 'LIVE'} hand follow yours. Speed and force limit come from 03.`;
    const st = hstate?.stream;
    $('streamState').textContent = st ? `${st.state} · ${st.writes} poses sent · ${st.seconds} s`
      : streaming ? 'starting…' : hstate?.stream_last?.reason ? hstate.stream_last.reason + '.' : '';
    $('streamStart').classList.toggle('is-streaming', Boolean(st));
    if (!streaming) showCountdown($('streamCountdown'), null, false);
    else if (st) showCountdown($('streamCountdown'), st, true);   // until the first status arrives, the beat updates it
    ['camStep1', 'camStep2', 'camStep3', 'camStep4', 'camStep5', 'camStep6'].forEach((id, i) => {
      const done = [Boolean(tracker?.running && tracker.mano), Boolean(t.detected), cal?.open && cal?.closed, trackerFresh(), Boolean(st), recording][i];
      $(id).classList.toggle('done', Boolean(done));
    });
    $('recordToggle').textContent = recording ? '■ Stop recording' : '● Record steps';
    $('recordState').textContent = recording ? `${steps.length} STEPS` : '';
  }
  async function pollTracker() {
    if (onHandTab()) {
      try { tracker = await request('/api/hand/tracker/status', undefined, 1000); } catch (_) { tracker = null; }
      renderTracker();
      if (recording) recordStep();
    }
    setTimeout(pollTracker, onHandTab() ? 200 : 1000);
  }
  async function trackerControl(control) {
    try { tracker = await post('tracker', {control}, 3000); renderTracker(); return true; }
    catch (error) { say(error.message, true); return false; }
  }
  async function startStream() {
    if (streaming || !owns()) return;
    if (hstate?.target !== 'sim' && !liveConfirmed) {
      if (!await confirmText('Camera control of the LIVE hand', 'After a 3-2-1 countdown the real hand follows your hand in front of the camera until you end control: peace signs with both hands for a second, End control, or Esc. Keep the force limit low and the hand clear of people and objects. It then holds its last position.')) return;
      liveConfirmed = true;
    }
    streaming = true; clearTimeout(streamTimer); renderTracker();
    try {
      await post('command', {...who(), speed: Array(6).fill(speed()), force: Array(6).fill(force())});
      await post('stream/start', {...who(), live_ok: hstate?.target !== 'sim', countdown: COUNTDOWN, end_gesture: true});
    } catch (error) { streaming = false; say(error.message, true); renderTracker(); return; }
    say('Camera control starts in 3 seconds. End it with peace signs ✌✌ (both hands), End control or Esc.');
    const beat = async () => {
      if (!streaming) return;
      try {
        const view = await post('stream/beat', who(), 600);
        showCountdown($('streamCountdown'), view, true);
      } catch (error) {
        streaming = false; await refresh();
        const reason = hstate?.stream_last?.reason;
        say(reason ? reason + '.' : 'Camera control ended: ' + error.message, !reason);
        return;
      }
      streamTimer = setTimeout(beat, 100);
    };
    beat();
  }
  async function stopStream(message, reason = 'End control') {
    if (!streaming) return;
    streaming = false; clearTimeout(streamTimer);
    try { await post('stream/stop', {reason}, 1500); } catch (_) { /* the lease lapses on its own */ }
    if (message) say(message);
    refresh();
  }
  function recordStep() {
    const v = tracker?.tracking?.values;
    if (!trackerFresh() || !v) return;
    const now = Date.now();
    if (lastRecorded && (now - lastRecordAt < 400 || Math.max(...v.map((x, i) => Math.abs(x - lastRecorded[i]))) < 80)) return;
    if (steps.length >= 60) { recording = false; say('Recording stopped: a movement holds at most 60 steps.', true); return; }
    steps.push({angles: v.map(x => clampInt(x, 0, 1000)), speed: Array(6).fill(speed()), force: Array(6).fill(force()), hold: 0, timeout: 3});
    lastRecorded = v.slice(); lastRecordAt = now; renderSteps();
  }
  function wireCamera() {
    buildTrackerValues();
    $('trackerCamera').addEventListener('change', () => trackerControl({camera: Number($('trackerCamera').value)}));
    $('trackerHand').addEventListener('change', () => trackerControl({hand: $('trackerHand').value}));
    $('trackerMirror').addEventListener('change', () => trackerControl({mirror: $('trackerMirror').checked}));
    $('trackerAssist').addEventListener('change', () => trackerControl({assist: $('trackerAssist').checked}));
    $('calibOpen').addEventListener('click', async () => { if (await trackerControl({calibrate: 'open'})) say('Open hand recorded.'); });
    $('calibFist').addEventListener('click', async () => { if (await trackerControl({calibrate: 'closed'})) say('Fist recorded.'); });
    $('calibReset').addEventListener('click', async () => { if (await trackerControl({calibrate: 'reset'})) say('Calibration back to default ranges.'); });
    $('streamStart').addEventListener('click', startStream);
    $('streamEnd').addEventListener('click', () => stopStream('Camera control ended.', 'End control'));
    $('recordToggle').addEventListener('click', () => {
      recording = !recording; lastRecorded = null;
      say(recording ? 'Recording: each clear change of your hand pose becomes a step in 05.' : `Recording stopped: ${steps.length} steps in the builder.`);
      renderTracker();
    });
  }

  // ---------------------------------------------------------------- events
  function targetChanged() {
    const t = hcfg.targets[$('handTarget').value];
    $('handAddress').value = t.address || $('handAddress').value || '';
    $('handAddress').readOnly = $('handTarget').value !== 'custom';
    $('handTargetHelp').textContent = $('handTarget').value === 'sim'
      ? 'Start the simulator: .venv\\Scripts\\python.exe -m g1_control.sim.inspire_hand (add --side left for a left hand).'
      : `Live hand over Ethernet (Modbus TCP). Needs the console started with -Robot and this PC on the hand's subnet.` +
        ($('handTarget').value.startsWith('g1') ? ' On the G1 the hands sit on 192.168.123.x; do not run Unitree\'s hand driver at the same time.' : '');
    renderSim(simStatus);
  }
  function wire() {
    $('handTarget').addEventListener('change', targetChanged);
    $('handConnect').addEventListener('click', async () => {
      hbusy = true; setButtons();
      await act(() => post('connect', {target: $('handTarget').value, address: $('handAddress').value.trim(), port: Number($('handPort').value)}, 8000),
                'Hand connected. Reading only; enable hand control to move it.');
      hbusy = false; setButtons();
    });
    $('handDisconnect').addEventListener('click', async () => { release('Hand control released.'); await act(() => post('disconnect', {}), 'Hand disconnected.'); });
    $('handEnable').addEventListener('click', async () => {
      if (owns()) { await act(() => post('disable', {owner}), 'Hand control disabled.'); hgen = null; setButtons(); return; }
      if (!document.hasFocus()) { say('Keep this window focused to enable hand control.', true); return; }
      const result = await act(() => post('enable', {owner}), 'Hand control enabled. Stop or Esc holds the hand where it is.');
      if (result) { hgen = result.generation; await refresh(); }
    });
    $('handClear').addEventListener('click', () => act(() => post('clear_errors', who()), 'Clear errors sent.'));
    $('handStop').addEventListener('click', () => stopHand());
    $('handSend').addEventListener('click', () => sendPose());
    $('handCopy').addEventListener('click', () => {
      const actual = hstate?.state?.angle_act; if (!actual) return;
      actual.forEach((v, i) => { pose[i] = clampInt(v, 0, 1000); keep[i] = false; }); renderPose(); say('Sliders set to the measured angles.');
    });
    $('handAddStep').addEventListener('click', () => {
      if (steps.length >= 60) { say('A movement holds at most 60 steps.', true); return; }
      steps.push(currentStep()); renderSteps();
    });
    $('handClearSteps').addEventListener('click', () => { steps = []; renderSteps(); });
    $('handPlay').addEventListener('click', () => playMovement({steps}, $('handName').value.trim() || 'Custom steps'));
    $('handSave').addEventListener('click', async () => {
      const result = await act(() => post('save', {label: $('handName').value, steps}), `Saved "${$('handName').value.trim()}".`);
      if (result) await reloadConfig();
    });
    $('handExport').addEventListener('click', () => {
      const blob = new Blob([JSON.stringify({label: $('handName').value.trim() || 'movement', steps}, null, 1)], {type: 'application/json'});
      const a = Object.assign(document.createElement('a'), {href: URL.createObjectURL(blob), download: ($('handName').value.trim() || 'hand-movement') + '.json'});
      a.click(); setTimeout(() => URL.revokeObjectURL(a.href), 1000);
    });
    $('handImport').addEventListener('change', async () => {
      const file = $('handImport').files[0]; if (!file) return;
      try {
        const data = JSON.parse(await file.text());
        if (!Array.isArray(data.steps)) throw new Error('The file has no "steps" list.');
        steps = data.steps; $('handName').value = data.label || file.name.replace(/\.json$/, ''); renderSteps();
        say(`Imported ${steps.length} steps. They are range-checked when you save or play them.`);
      } catch (error) { say('Import failed: ' + error.message, true); }
      $('handImport').value = '';
    });
    for (const id of ['handSpeed', 'handForce']) $(id).addEventListener('input', () => { renderLimits(); queueLive(); });
    $('handObject').addEventListener('change', () => simControl({object: $('handObject').value}));
    $('handViewReset').addEventListener('click', () => simControl({camera: {reset: true}}));
    $('handSimReset').addEventListener('click', () => simControl({robot: {reset: true}}));
    const img = $('handView');
    img.addEventListener('pointerdown', e => { simDrag = {x: e.clientX, y: e.clientY}; img.setPointerCapture(e.pointerId); e.preventDefault(); });
    img.addEventListener('pointermove', e => {
      if (!simDrag) return;
      simPending.azimuth -= (e.clientX - simDrag.x) * 0.4; simPending.elevation -= (e.clientY - simDrag.y) * 0.3;
      simDrag = {x: e.clientX, y: e.clientY}; queueCamera();
    });
    for (const type of ['pointerup', 'pointercancel', 'lostpointercapture']) img.addEventListener(type, () => { simDrag = null; });
    img.addEventListener('wheel', e => { e.preventDefault(); simPending.zoom *= e.deltaY > 0 ? 1.1 : 1 / 1.1; queueCamera(); }, {passive: false});
    img.addEventListener('dblclick', () => simControl({camera: {reset: true}}));
    img.addEventListener('error', () => img.removeAttribute('src'));
    document.addEventListener('keydown', e => { if (e.key === 'Escape' && hstate?.connected && onHandTab()) stopHand(); });
    window.addEventListener('blur', () => release('Hand control released because the window lost focus.'));
    document.addEventListener('visibilitychange', () => { if (document.hidden) release('Hand control released because the page was hidden.'); });
    window.addEventListener('pagehide', () => release('Hand control released.'));
    document.querySelectorAll('.nav').forEach(b => b.addEventListener('click', () => {
      if (b.dataset.tab !== 'hand') release('Hand control released when you left the hand page.');
      else { refresh(); renderSim(simStatus); }
    }));
  }

  async function boot() {
    try {
      hcfg = await request('/api/hand/config');
      for (const [key, t] of Object.entries(hcfg.targets)) $('handTarget').append(new Option(`${t.label}${t.address ? ' · ' + t.address : ''}`, key));
      buildPose(); buildTable(); buildTactile(); buildPresets(); renderSteps(); renderLimits(); wire(); wireCamera(); targetChanged();
      await refresh(); poll(); pollSim(); pollTracker(); heartbeat();
    } catch (error) { console.error('Hand page failed to start', error); }
  }
  boot();
})();
