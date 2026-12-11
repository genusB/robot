'use strict';
// Robot + hands page: the simulated G1 with both Inspire hands (mujoco_g1 --hands) and its objects.
// Shares $, owner, config, state, request, notice, ownControl, sendAction, buttons, simControl, refreshStatus
// and confirmText with app.js. Robot commands go through the same paths as the Control room.
(() => {
  const SIDES = ['left', 'right'];
  const PORTS = {right: 6000, left: 6001};
  const PRESETS = ['open', 'rest', 'wrap', 'fist', 'pinch', 'point'];
  const hands = {left: {gen: null, state: null, busy: false}, right: {gen: null, state: null, busy: false}};
  let sim = null, labels = {}, viewDrag = null, viewPending = {azimuth: 0, elevation: 0, zoom: 1}, viewTimer = null;
  const onPage = () => !$('full').hidden;
  const post = (path, data, timeout) => request('/api/hand/' + path, data, timeout);
  const owns = side => Boolean(hands[side].state?.connected && hands[side].state.owner === owner && hands[side].gen);
  const el = (tag, props = {}, ...children) => { const e = Object.assign(document.createElement(tag), props); e.append(...children); return e; };

  // ---------------------------------------------------------------- building
  function buildHands(movements) {
    for (const m of movements) labels[m.id] = m.label;
    for (const box of document.querySelectorAll('.full-hand')) {
      const side = box.dataset.side, title = side === 'left' ? 'Left hand' : 'Right hand';
      box.append(
        el('div', {className: 'full-hand-head'}, el('strong', {textContent: title}), el('span', {className: 'pill neutral', id: `fullHandBadge_${side}`, textContent: 'OFFLINE'})),
        el('div', {className: 'full-row'},
          el('button', {type: 'button', className: 'secondary', id: `fullHandConnect_${side}`, textContent: 'Connect'}),
          el('button', {type: 'button', className: 'arm-button', id: `fullHandEnable_${side}`, textContent: '◇  Enable'})),
        el('div', {className: 'full-presets', id: `fullPresets_${side}`}),
        el('div', {className: 'full-bars', id: `fullBars_${side}`}));
      for (const id of PRESETS) {
        const button = el('button', {type: 'button', className: 'hand-mini full-preset', textContent: labels[id] || id});
        button.dataset.side = side; button.dataset.movement = id;
        button.addEventListener('click', () => play(side, id));
        $(`fullPresets_${side}`).append(button);
      }
      for (const name of ['Little', 'Ring', 'Middle', 'Index', 'Thumb bend', 'Thumb rot.']) {
        $(`fullBars_${side}`).append(el('div', {className: 'full-bar'}, el('span', {textContent: name}), el('div', {className: 'hand-bar'}, el('i'), el('b')), el('output')));
      }
      $(`fullHandConnect_${side}`).addEventListener('click', () => toggleConnect(side));
      $(`fullHandEnable_${side}`).addEventListener('click', () => toggleEnable(side));
    }
  }
  function buildGestures() {
    for (const action of config.actions.filter(a => a.group === 'Gestures')) {
      const button = el('button', {type: 'button', className: 'action-button', disabled: true}, el('span', {className: 'action-name', textContent: action.label}));
      button.addEventListener('click', () => sendAction(action));
      buttons.push({button, action});
      $('fullGestures').append(button);
    }
  }

  // ---------------------------------------------------------------- hands
  async function act(side, fn, success) {
    hands[side].busy = true; renderHand(side);
    try { const result = await fn(); if (success) notice(success); return result; }
    catch (error) { notice(error.message, true); }
    finally { hands[side].busy = false; await refreshHand(side); }
  }
  async function toggleConnect(side) {
    if (hands[side].state?.connected) {
      release(side, null);
      return act(side, () => post('disconnect', {side}), `${side === 'left' ? 'Left' : 'Right'} hand disconnected.`);
    }
    await act(side, () => post('connect', {side, target: 'sim', address: '127.0.0.1', port: PORTS[side]}, 8000),
              `${side === 'left' ? 'Left' : 'Right'} hand connected (simulator, port ${PORTS[side]}). Enable it to move it.`);
  }
  async function toggleEnable(side) {
    if (owns(side)) { release(side, `${side === 'left' ? 'Left' : 'Right'} hand control disabled.`); return; }
    if (!document.hasFocus()) { notice('Keep this window focused to enable hand control.', true); return; }
    const result = await act(side, () => post('enable', {side, owner}), `${side === 'left' ? 'Left' : 'Right'} hand control enabled.`);
    if (result) hands[side].gen = result.generation;
    renderHand(side);
  }
  async function play(side, id) {
    if (!owns(side)) { notice('Enable that hand first.', true); return; }
    await act(side, () => post('play', {side, owner, generation: hands[side].gen, id, label: labels[id] || id}));
  }
  function release(side, message) {
    if (!hands[side].gen) return;
    hands[side].gen = null;
    fetch('/api/hand/disable', {method: 'POST', headers: {'Content-Type': 'application/json', 'X-Control-Token': config.token},
                                body: JSON.stringify({side, owner}), keepalive: true}).catch(() => {});
    if (message) notice(message);
    renderHand(side);
  }
  const releaseAll = message => { let any = false; for (const side of SIDES) { any ||= Boolean(hands[side].gen); release(side, null); } if (any && message) notice(message); };
  async function stopHands() {
    for (const side of SIDES) if (hands[side].state?.connected) await post('stop', {side}, 2000).catch(error => notice(error.message, true));
    notice('Stop: both hands hold where they are.');
  }
  async function heartbeat() {
    for (const side of SIDES) {
      if (!hands[side].gen) continue;
      try { await post('heartbeat', {side, owner, generation: hands[side].gen}, 1200); }
      catch (error) { hands[side].gen = null; notice(`${side === 'left' ? 'Left' : 'Right'} hand control ended: ${error.message}`, true); }
    }
    setTimeout(heartbeat, 400);
  }
  async function refreshHand(side) {
    try { hands[side].state = await request('/api/hand/status?side=' + side); } catch (_) { return; }
    if (hands[side].gen && hands[side].state.owner !== owner) hands[side].gen = null;
    renderHand(side);
  }
  function renderHand(side) {
    const h = hands[side], s = h.state, mine = owns(side), connected = Boolean(s?.connected);
    if (!$(`fullHandBadge_${side}`)) return;
    const live = connected && s.target !== 'sim';
    $(`fullHandBadge_${side}`).textContent = !connected ? 'OFFLINE' : mine ? 'ENABLED' : live ? 'LIVE HAND' : 'SIMULATOR';
    $(`fullHandBadge_${side}`).className = 'pill ' + (!connected ? 'neutral' : mine ? 'armed' : live ? 'live' : 'sim');
    const elsewhere = connected && s.port !== PORTS[side];
    $(`fullHandConnect_${side}`).textContent = connected ? 'Disconnect' : 'Connect';
    $(`fullHandConnect_${side}`).disabled = h.busy || !sim?.hands;
    $(`fullHandConnect_${side}`).title = elsewhere ? `Connected to ${s.address}:${s.port}, not this simulator's ${side} hand.` : '';
    $(`fullHandEnable_${side}`).disabled = h.busy || !connected || Boolean(s?.owner && !mine);
    $(`fullHandEnable_${side}`).textContent = mine ? '◈  Disable' : s?.owner ? 'Another tab' : '◇  Enable';
    $(`fullHandEnable_${side}`).classList.toggle('is-armed', mine);
    document.querySelectorAll(`.full-preset[data-side="${side}"]`).forEach(b => {
      b.disabled = !mine;
      b.classList.toggle('is-playing', Boolean(s?.player && labels[b.dataset.movement] === s.player.label));
    });
    const st = s?.state || {};
    [...$(`fullBars_${side}`).children].forEach((row, dof) => {
      const actual = st.angle_act?.[dof], target = st.angle_set?.[dof], force = st.force_act?.[dof];
      row.querySelector('i').style.width = actual === undefined ? '0' : actual / 10 + '%';
      row.querySelector('b').style.left = target === undefined || target < 0 ? '-10px' : target / 10 + '%';
      row.querySelector('output').textContent = actual === undefined ? '—' : force ? `${actual} · ${force} g` : String(actual);
    });
  }

  // ---------------------------------------------------------------- simulator
  async function refreshSim() {
    try { sim = await request('/api/sim/status', undefined, 2500); } catch (_) { sim = null; }
    renderSim();
  }
  function renderSim() {
    const running = Boolean(sim?.running), withHands = running && Boolean(sim.hands);
    $('fullMissing').hidden = withHands;
    $('fullGrid').hidden = !withHands;
    $('fullMissing').firstChild.textContent = running && !sim.hands
      ? 'The running simulator has no hands. Stop it and start the one with hands (and stop the stand-alone hand simulator first):'
      : 'Start the simulator with hands in a terminal (stop the plain one and the stand-alone hand simulator first):';
    $('fullBadge').textContent = !running ? 'NOT RUNNING' : withHands ? 'SIMULATION' : 'NO HANDS';
    $('fullBadge').className = 'pill ' + (withHands ? 'sim' : 'neutral');
    const img = $('fullView');
    if (withHands && onPage() && !img.getAttribute('src')) img.src = '/sim/stream.mjpg?t=' + Date.now();
    if ((!withHands || !onPage()) && img.getAttribute('src')) img.removeAttribute('src');
    for (const side of SIDES) renderHand(side);
    if (!withHands) return;
    const s = sim.service, parts = [`Real time ${sim.realtime.toFixed(2)}×`];
    if (s) { parts.push(s.fsm_name); if (s.gesture) parts.push(s.gesture); }
    parts.push(sim.band.enabled ? `support band ${sim.band.length.toFixed(2)} m` : 'support band released');
    $('fullStatus').textContent = parts.join(' · ') + (sim.objects?.event ? ' — ' + sim.objects.event : '');
    document.querySelectorAll('[data-view]').forEach(b => b.classList.toggle('is-playing', b.dataset.view === sim.view));
    $('fullFollow').setAttribute('aria-pressed', String(sim.camera.track));
    renderObjects();
  }
  function renderObjects() {
    const list = $('fullObjects'); list.replaceChildren();
    const objects = sim?.objects?.objects || {};
    const placed = Object.entries(objects).filter(([, o]) => o.placed);
    const removeButton = name => {
      const button = el('button', {type: 'button', className: 'hand-mini', textContent: 'Remove'});
      button.addEventListener('click', () => objects_({action: 'remove', object: name}));
      return button;
    };
    const table = sim?.objects?.table;
    if (table) list.append(el('li', {}, el('span', {textContent: 'Table, 0.74 m high'}), removeButton('table')));
    for (const [name, o] of placed) {
      const z = o.pos[2];
      const where = o.touching ? `in the ${o.touching} hand` : o.floating ? 'held against the palm' : z < 0.25 ? 'on the floor'
        : table && z > 0.72 && z < 0.9 ? 'on the table' : `at ${z.toFixed(2)} m`;
      list.append(el('li', {}, el('span', {textContent: `${o.label}: ${where}`}), removeButton(name)));
    }
    if (!list.children.length) list.append(el('li', {className: 'muted', textContent: 'No objects in the scene.'}));
  }
  async function objects_(request_) {
    try { sim = await request('/api/sim/control', {objects: request_}, 3000); renderSim(); }
    catch (error) { notice(error.message, true); }
  }
  async function view(control) {
    try { sim = await request('/api/sim/control', control, 3000); renderSim(); }
    catch (error) { notice(error.message, true); }
  }
  async function give() {
    const object = $('fullGiveObject').value, side = $('fullGiveSide').value;
    await objects_({action: 'hand', object, side});
    if (owns(side)) setTimeout(() => play(side, 'wrap'), 250);
    else notice(`The ${object} is held against the ${side} palm for 4 s. Enable the ${side} hand and play Wrap grip, or it will drop.`);
  }

  // ---------------------------------------------------------------- camera teleoperation
  let tracker = null, teleop = null, driving = false, driveTimer = null;
  async function refreshTeleop() {
    try { tracker = await request('/api/hand/tracker/status', undefined, 1500); } catch (_) { tracker = null; }
    try { teleop = await request('/api/teleop/status', undefined, 1500); } catch (_) { teleop = null; }
    renderTeleop();
  }
  function renderTeleop() {
    const running = Boolean(tracker?.running);
    $('teleopMissing').hidden = running;
    $('teleopBody').hidden = !running;
    $('teleopBadge').textContent = !running ? 'TRACKER OFF' : tracker.error && !tracker.ready ? 'TRACKER ERROR' : driving || teleop?.running ? 'DRIVING' : 'TRACKING';
    $('teleopBadge').className = 'pill ' + (!running ? 'neutral' : driving || teleop?.running ? 'live' : 'armed');
    const img = $('teleopView');
    if (running && onPage() && !img.getAttribute('src')) img.src = '/hand/tracker/stream.mjpg?t=' + Date.now();
    if ((!running || !onPage()) && img.getAttribute('src')) img.removeAttribute('src');
    if (!running) return;
    $('teleopInfo').textContent = `${tracker.device || ''} · hands ${tracker.fps} fps`
      + (tracker.body_ready ? ` · body ${tracker.body_model || ''} ${tracker.body_fps} fps, ${tracker.body_latency_ms ?? '?'} ms` : '')
      + (tracker.video ? ' · VIDEO CLIP' : '');
    const fresh = t => Boolean(t?.detected) && Math.abs((tracker.now || 0) - (t.time || 0)) < 0.5;
    const seen = [['BODY', fresh(tracker.body)], ['LEFT HAND', fresh(tracker.hands?.left)], ['RIGHT HAND', fresh(tracker.hands?.right)]];
    $('teleopSeen').replaceChildren(...seen.map(([label, on]) => el('span', {className: on ? 'on' : '', textContent: (on ? '✓ ' : '· ') + label})));
    if (tracker.error) $('teleopSeen').append(el('span', {textContent: tracker.error}));
    $('teleopAssist').disabled = Boolean(tracker.assist_error);
    $('teleopAssist').checked = Boolean(tracker.assist);
    for (const side of SIDES) {                                 // what the fingertip assist is doing right now
      const a = fresh(tracker.hands?.[side]) && tracker.assist ? tracker.hands[side].assist : null;
      const what = !a ? '' : a.pinch > 0 ? `OK/pinch ${Math.round(a.pinch * 100)}%` : a.fist > 0 ? `thumb across ${Math.round(a.fist * 100)}%` : '';
      if (what) $('teleopSeen').append(el('span', {className: 'on', textContent: `${side} hand: ${what}`}));
    }
    if (tracker.body_error) $('teleopSeen').append(el('span', {textContent: tracker.body_error}));
    const t = teleop?.running ? teleop : null, last = teleop?.last;
    const ready = ownControl() && config.motion_modes.concat([4]).includes(state?.fsm);
    $('teleopStart').disabled = !ready || driving;
    $('teleopStart').title = ready ? '' : 'Arm the robot and bring it to Lock Stand or Main Operation Control first (01).';
    $('teleopStart').classList.toggle('is-held', driving);
    $('teleopStart').textContent = driving ? '● Control on' : '▶ Start control';
    $('teleopEnd').disabled = !driving;
    for (const id of ['fullCountdown', 'teleopCountdown']) if (!driving || t) showCountdown($(id), t, driving);
    const outOfView = teleop?.settings?.arm_filter === 1;    // One-Euro holds an arm only when it is out of view
    const modes = t?.arm_modes ? Object.entries(t.arm_modes).map(([side, mode]) => `${side} ${mode === 'hold' ? (outOfView ? 'out of view, holding' : 'holding') : 'following'}`).join(', ') : '';
    $('teleopLegsHelp').hidden = !$('teleopLegs').checked;
    $('teleopTorso').disabled = $('teleopWrists').disabled = !$('teleopArms').checked || driving;
    $('teleopState').textContent = t
      ? `${t.state}${t.arms ? ` · arm weight ${Math.round(t.weight * 100)}% · ${modes || 'arms seen: none'}` : ''}${t.wrists ? ` · wrists: ${t.wrists.length ? t.wrists.join(', ') : 'no hands seen, holding'}` : ''}${t.hands.length ? ` · hands: ${t.hands.join(', ')}` : ''}${legsText(t)}${t.reason ? ' — ' + t.reason : ''}`
      : last ? `Stopped after ${last.seconds} s: ${last.reason || 'released'}.` : ready ? 'Ready.' : 'Arm the robot and bring it to Main Operation Control first.';
  }
  function legsText(t) {
    const legs = t.legs;
    if (!legs) return '';
    const torso = t.torso && t.waist !== null ? ` · waist ${Math.round(t.waist * 180 / Math.PI)}°${t.waist_limited ? ' (limited while walking)' : ''}` : '';
    if (!t.walking) return torso;
    const [forward, left, turn] = legs.velocity;
    const moves = [forward > 0 ? `forward ${forward.toFixed(2)} m/s` : forward < 0 ? `back ${(-forward).toFixed(2)} m/s` : '',
                   left ? `${left > 0 ? 'left' : 'right'} ${Math.abs(left).toFixed(2)} m/s` : '',
                   turn ? `turning ${turn > 0 ? 'left' : 'right'} ${Math.abs(turn).toFixed(2)} rad/s` : ''].filter(Boolean);
    return `${torso} · walk: ${legs.note}${moves.length ? ' → ' + moves.join(', ') : ''}`;
  }
  async function startDrive() {
    if (driving) return;
    if (!ownControl()) { notice('Arm the robot first (01).', true); return; }
    const want = {left: $('teleopLeft').checked, right: $('teleopRight').checked};
    const handGens = {};
    for (const side of SIDES) if (want[side] && owns(side)) handGens[side] = hands[side].gen;
    driving = true; renderTeleop();
    try {
      const legs = $('teleopLegs').checked, arms = $('teleopArms').checked, torso = arms && $('teleopTorso').checked;
      const wrists = arms && $('teleopWrists').checked;
      teleop = await request('/api/teleop/start', {owner, generation, arms, hands: handGens, mirror: $('teleopMirror').checked,
                                                   countdown: 3, end_gesture: true, legs, torso, wrists}, 4000);
      const skipped = SIDES.filter(side => want[side] && !handGens[side]);
      notice('Control starts in 3 seconds' + (legs || torso ? ': keep still on your spot, facing the camera' : '')
             + '. End it with peace signs ✌✌ (both hands), End control or Esc.'
             + (skipped.length ? ` Not driving the ${skipped.join(' and ')} hand: enable it in 02.` : ''));
      beatDrive();
    } catch (error) { driving = false; notice(error.message, true); }
    renderTeleop();
  }
  async function beatDrive() {
    if (!driving) return;
    try { teleop = await request('/api/teleop/beat', {owner, generation}, 1500); }
    catch (error) {
      driving = false;
      try { teleop = await request('/api/teleop/status', undefined, 1500); } catch (_) { /* reported below */ }
      const reason = teleop?.last?.reason;
      notice(reason ? `Camera control ended: ${reason}.` : 'Camera control ended: ' + error.message, !reason || !reason.startsWith('End'));
      renderTeleop(); return;
    }
    renderTeleop();
    driveTimer = setTimeout(beatDrive, 100);
  }
  function stopDrive(reason = 'Released') {
    if (!driving) return;
    driving = false; clearTimeout(driveTimer);
    fetch('/api/teleop/stop', {method: 'POST', headers: {'Content-Type': 'application/json', 'X-Control-Token': config.token},
                               body: JSON.stringify({reason}), keepalive: true}).catch(() => {});
    renderTeleop();
  }
  async function calibrate(which) {
    try { tracker = await request('/api/hand/tracker', {control: {calibrate: which, side: 'both'}}, 3000); notice(which === 'reset' ? 'Hand calibration reset to defaults.' : `Calibrated: ${which === 'open' ? 'open hands' : 'fists'}.`); }
    catch (error) { notice(error.message, true); }
    renderTeleop();
  }
  const STABILITY = [['teleopCutoff', 'cutoff_hz', v => `${Number(v).toFixed(1)} Hz`],
                     ['teleopInterval', 'interval_deg', v => `${v}°`], ['teleopSmoothing', 'smoothing_s', v => `${Number(v).toFixed(2)} s`],
                     ['teleopHandInterval', 'hand_interval', v => `${Math.round(v / 10)}%`]];
  let stabilityTimer = null;
  function stabilityValues() {
    return {...Object.fromEntries(STABILITY.map(([id, key]) => [key, Number($(id).value)])), arm_depth: $('teleopDepthFix').checked ? 1 : 0,
            arm_filter: Number($('teleopFilter').value)};
  }
  function renderStability() {
    for (const [id, , label] of STABILITY) $(id + 'Label').textContent = label($(id).value);
    const filter = $('teleopFilter').value;      // show the chosen arm filter's settings only
    document.querySelectorAll('.teleop-stability [data-filter]').forEach(node => { node.hidden = node.dataset.filter !== filter; });
  }
  function sendStability() {
    clearTimeout(stabilityTimer);
    stabilityTimer = setTimeout(async () => {
      const values = stabilityValues();
      try { localStorage.setItem('g1.teleop.stability', JSON.stringify(values)); } catch (_) { /* private mode */ }
      try { teleop = await request('/api/teleop/settings', values, 2000); renderTeleop(); }
      catch (error) { notice(error.message, true); }
    }, 200);
  }
  function wireStability() {
    try {
      const saved = JSON.parse(localStorage.getItem('g1.teleop.stability') || 'null');
      if (saved) for (const [id, key] of STABILITY) if (typeof saved[key] === 'number') $(id).value = saved[key];
      if (saved && typeof saved.arm_depth === 'number') $('teleopDepthFix').checked = saved.arm_depth === 1;   // (depth_fix was the old experiment)
      if (saved && (saved.arm_filter === 0 || saved.arm_filter === 1)) $('teleopFilter').value = String(saved.arm_filter);
    } catch (_) { /* private mode or bad data: keep the defaults */ }
    renderStability();
    for (const [id] of STABILITY) $(id).addEventListener('input', () => { renderStability(); sendStability(); });
    $('teleopDepthFix').addEventListener('change', sendStability);
    $('teleopLegs').addEventListener('change', renderTeleop);
    $('teleopArms').addEventListener('change', renderTeleop);
    $('teleopAssist').addEventListener('change', async () => {
      try { tracker = await request('/api/hand/tracker', {control: {assist: $('teleopAssist').checked}}, 3000); }
      catch (error) { notice(error.message, true); }
      renderTeleop();
    });
    $('teleopFilter').addEventListener('change', () => { renderStability(); sendStability(); });
    sendStability();
  }
  function wireTeleop() {
    wireStability();
    $('teleopStart').addEventListener('click', startDrive);
    $('teleopEnd').addEventListener('click', () => stopDrive('End control'));
    document.querySelectorAll('[data-teleop-calibrate]').forEach(b => b.addEventListener('click', () => calibrate(b.dataset.teleopCalibrate)));
    document.addEventListener('keydown', e => { if (e.key === 'Escape') stopDrive('Esc'); });
    window.addEventListener('blur', () => stopDrive('Window lost focus'));
    document.addEventListener('visibilitychange', () => { if (document.hidden) stopDrive('Page hidden'); });
    window.addEventListener('pagehide', () => stopDrive('Page closed'));
    document.querySelectorAll('.nav').forEach(b => b.addEventListener('click', () => { if (b.dataset.tab !== 'full') stopDrive('Left the page'); }));
  }

  // ---------------------------------------------------------------- robot
  async function connectAndArm() {
    try {
      if (!state?.connected) {
        if ($('connectionMode').value !== 'sim') { $('connectionMode').value = 'sim'; modeChanged(); }
        $('connectButton').click();
        for (let i = 0; i < 40 && !state?.connected; i++) await new Promise(r => setTimeout(r, 250));
        if (!state?.connected) return;
      }
      if (!ownControl()) $('armButton').click();
    } catch (error) { notice(error.message, true); }
  }
  function renderRobot() {
    if (!state || !$('fullConnect')) return;
    const armed = ownControl();
    $('fullRobotLink').textContent = state.connected ? (state.mode === 'sim' ? 'SIMULATOR · DDS' : 'LIVE ROBOT') : 'NOT CONNECTED';
    $('fullConnect').textContent = !state.connected ? 'Connect & arm' : armed ? 'Armed' : state.armed ? 'Armed in another tab' : 'Arm';
    $('fullConnect').disabled = armed || Boolean(state.armed && !armed);
    $('fullAuthority').textContent = armed ? `${fsmName(state.fsm)} · this console has control. Esc stops and disarms.`
      : state.connected ? 'Connected. Arm to send commands.' : 'Connects to the simulator over DDS and arms this console.';
  }

  // ---------------------------------------------------------------- wiring
  function wire() {
    $('fullConnect').addEventListener('click', connectAndArm);
    $('fullHandsStop').addEventListener('click', stopHands);
    $('fullClear').addEventListener('click', () => objects_({action: 'clear'}));
    $('fullScene').addEventListener('click', () => objects_({action: 'scene'}));
    $('fullGive').addEventListener('click', give);
    document.querySelectorAll('[data-objects]').forEach(b => b.addEventListener('click', () => objects_(JSON.parse(b.dataset.objects))));
    document.querySelectorAll('[data-view]').forEach(b => b.addEventListener('click', () => view({view: {preset: b.dataset.view}})));
    $('fullFollow').addEventListener('click', () => view({camera: {track: $('fullFollow').getAttribute('aria-pressed') !== 'true'}}));
    document.querySelectorAll('[data-full-band]').forEach(b => b.addEventListener('click', () => view({band: {delta: Number(b.dataset.fullBand)}})));
    $('fullRobotReset').addEventListener('click', async () => {
      if (await confirmText('Reset all', 'Puts the simulated robot back in the support band in Zero Torque Mode, opens both hands and clears the objects.'))
        view({robot: {reset: true}});
    });
    const img = $('fullView');
    const queue = () => {
      if (viewTimer) return;
      viewTimer = setTimeout(() => { const camera = viewPending; viewPending = {azimuth: 0, elevation: 0, zoom: 1}; viewTimer = null; view({camera}); }, 70);
    };
    img.addEventListener('pointerdown', e => { viewDrag = {x: e.clientX, y: e.clientY}; img.setPointerCapture(e.pointerId); e.preventDefault(); });
    img.addEventListener('pointermove', e => {
      if (!viewDrag) return;
      viewPending.azimuth -= (e.clientX - viewDrag.x) * 0.4; viewPending.elevation -= (e.clientY - viewDrag.y) * 0.3;
      viewDrag = {x: e.clientX, y: e.clientY}; queue();
    });
    for (const type of ['pointerup', 'pointercancel', 'lostpointercapture']) img.addEventListener(type, () => { viewDrag = null; });
    img.addEventListener('wheel', e => { e.preventDefault(); viewPending.zoom *= e.deltaY > 0 ? 1.1 : 1 / 1.1; queue(); }, {passive: false});
    img.addEventListener('dblclick', () => view({camera: {reset: true}}));
    img.addEventListener('error', () => img.removeAttribute('src'));
    document.addEventListener('keydown', e => { if (e.key === 'Escape' && onPage()) stopHands(); });
    window.addEventListener('blur', () => releaseAll('Hand control released because the window lost focus.'));
    document.addEventListener('visibilitychange', () => { if (document.hidden) releaseAll('Hand control released because the page was hidden.'); });
    window.addEventListener('pagehide', () => releaseAll(null));
    document.querySelectorAll('.nav').forEach(b => b.addEventListener('click', () => {
      if (b.dataset.tab !== 'full') releaseAll('Hand control released when you left the Robot + hands page.');
      else { refreshSim(); SIDES.forEach(refreshHand); }
    }));
  }
  async function poll() {
    if (onPage()) { await refreshSim(); await Promise.all(SIDES.map(refreshHand)); renderRobot(); await refreshTeleop(); }
    setTimeout(poll, onPage() ? 500 : 1500);
  }
  async function boot() {
    for (let i = 0; i < 100 && !(typeof config === 'object' && config?.actions); i++) await new Promise(r => setTimeout(r, 50));
    try {
      const hcfg = await request('/api/hand/config');
      buildHands(hcfg.movements); buildGestures(); wire(); wireTeleop();
      poll(); heartbeat();
    } catch (error) { console.error('Robot + hands page failed to start', error); }
  }
  boot();
})();
