'use strict';
const $ = id => document.getElementById(id);
const owner = crypto.randomUUID();
let config, state, generation = null, sequence = 0, busy = false, actionBusy = false;
let pointerDirection = null, spaceHeld = false, pendingHeartbeat = false, stopping = false;
const keys = new Set();
const vectors = {forward:[1,0,0], back:[-1,0,0], left:[0,1,0], right:[0,-1,0], turnLeft:[0,0,1], turnRight:[0,0,-1]};
const keyDirections = {w:'forward',s:'back',a:'left',d:'right',q:'turnLeft',e:'turnRight'};
const driveAreas = () => [document.getElementById('driveFocus'), document.getElementById('fullDrive')].filter(Boolean);
const inDriveArea = element => driveAreas().some(area => area.contains(element));
const buttons = [];
// The address field holds the robot NIC in robot mode and the DDS bind address in simulator mode.
const addresses = {robot:'192.168.123.222', sim:'127.0.0.1'};
let addressMode = 'sim';

// Camera control overlay: 3, 2, 1 during the countdown, GO when control begins, then the end gesture's progress.
const countdownGo = new WeakMap();
function showCountdown(element, view, active) {
  if (!element) return;
  const now = Date.now();
  if (!active || !view) { element.hidden = true; countdownGo.delete(element); return; }
  element.classList.remove('ending');
  if (view.countdown > 0) {
    element.hidden = false; element.textContent = String(Math.ceil(view.countdown)); countdownGo.set(element, now + 800);
  } else if (view.ending > 0) {
    element.hidden = false; element.classList.add('ending');
    const track = document.createElement('span'), fill = document.createElement('i');
    track.className = 'countdown-track'; fill.style.width = Math.min(100, view.ending * 100) + '%';
    track.append(fill);
    element.replaceChildren(document.createTextNode('✌✌ Ending… hold'), track);
  } else if ((countdownGo.get(element) || 0) > now) {
    element.hidden = false; element.textContent = 'GO';
  } else element.hidden = true;
}
function notice(message, error=false) {
  $('notice').textContent = message;
  $('notice').classList.toggle('error', error);
}
async function request(path, data, timeout=5000) {
  const response = await fetch(path, {
    method: data === undefined ? 'GET' : 'POST',
    headers: data === undefined ? {} : {'Content-Type':'application/json', 'X-Control-Token':config.token},
    body: data === undefined ? undefined : JSON.stringify(data),
    signal: AbortSignal.timeout(timeout), cache:'no-store',
  });
  const result = await response.json();
  if (!response.ok) throw new Error(result.error || `Request failed (${response.status})`);
  return result;
}
const fsmName = fsm => fsm === null || fsm === undefined ? '—' : (config?.fsm_names?.[fsm] ?? `FSM ${fsm}`);
const hasFsm = () => state?.fsm !== null && state?.fsm !== undefined;
const inMotionMode = () => hasFsm() && config.motion_modes.includes(state.fsm);
function ownControl() { return Boolean(state?.armed && state.owner === owner && generation); }
// unitree_mujoco without the launcher's service has no velocity input; only Isaac Lab Wholebody tasks read rt/run_command/cmd.
function noVelocityReader() { return state?.mode === 'sim' && state?.telemetry?.command_readers === 0; }
// With a motion service, walking needs Main Operation Control; without one (Isaac Lab) there is no mode to check.
const canWalk = () => !noVelocityReader() && (!hasFsm() || inMotionMode());
function allowed(action) {
  return !hasFsm() || action.allowed_from === null || action.allowed_from.includes(state.fsm);
}
function whyNot(action) {
  if (action.allowed_from.every(f => config.motion_modes.includes(f))) return `Needs Main Operation Control (now ${fsmName(state.fsm)}).`;
  const from = [...new Set(action.allowed_from.map(fsmName))].join(', ');
  return `Entered from ${from} in Unitree’s mode diagram (now ${fsmName(state.fsm)}).`;
}
function clearInput() {
  pointerDirection = null; spaceHeld = false; keys.clear();
  document.querySelectorAll('.motion').forEach(el => el.classList.remove('pressed'));
}
function currentVelocity() {
  const result = [0,0,0];
  if (!ownControl() || actionBusy || !canWalk() || document.hidden || !document.hasFocus()) return result;
  const directions = pointerDirection ? [pointerDirection] : spaceHeld ? [...keys].map(key => keyDirections[key]).filter(Boolean) : [];
  for (const direction of directions) vectors[direction].forEach((v,i) => result[i] += v);
  const linear = Math.hypot(result[0], result[1]);
  if (linear) { result[0] *= Number($('speed').value) / linear; result[1] *= Number($('speed').value) / linear; }
  result[2] = Math.sign(result[2]) * Number($('turnSpeed').value);
  return result;
}
async function heartbeat() {
  if (generation && !pendingHeartbeat && !stopping) {
    pendingHeartbeat = true;
    const activeGeneration = generation;
    try {
      await request('/api/drive', {owner, generation:activeGeneration, sequence:++sequence, velocity:currentVelocity()}, 1500);
    } catch (error) {
      if (generation === activeGeneration && !error.message.includes('Stale drive')) {
        await stopControl('Control heartbeat failed. ' + error.message, true);
      }
    } finally { pendingHeartbeat = false; }
  }
  setTimeout(heartbeat, 110);
}
async function releaseMovement() {
  clearInput();
  if (!generation || stopping) return;
  try { await request('/api/drive', {owner, generation, sequence:++sequence, velocity:[0,0,0]}, 1500); }
  catch (error) {
    // A delayed, older heartbeat can be rejected after this newer zero command.
    if (!error.message.includes('Stale drive')) await stopControl(error.message, true);
  }
}
async function stopControl(message='Stop requested. Verify the robot has stopped before approaching.', error=false) {
  clearInput();
  generation = null;
  if (state) state.armed = false;
  if (stopping) return;
  stopping = true;
  render();
  try {
    const result = await request('/api/stop', {}, 2500);
    if (result.error) notice('Stop was not acknowledged: ' + result.error + ' Use the physical controller.', true);
    else notice(message, error);
  } catch (_) { notice('Local service unavailable. Stop is unconfirmed; use the physical controller.', true); }
  finally { stopping = false; }
}
function backgroundStop() {
  if (!generation) return;
  generation = null; clearInput();
  if (state) state.armed = false;
  fetch('/api/stop', {method:'POST', headers:{'Content-Type':'application/json','X-Control-Token':config.token}, body:'{}', keepalive:true}).catch(()=>{});
  notice('Control disarmed because the console lost focus.'); render();
}
function setButtonState() {
  const active = ownControl();
  const walk = canWalk();
  document.querySelectorAll('.motion').forEach(button => {
    button.disabled = !active || actionBusy || !walk;
    button.title = noVelocityReader() ? 'No simulator reads rt/run_command/cmd. unitree_mujoco is low-level only; use an Isaac Lab Wholebody task.'
      : !walk ? `Walking needs Main Operation Control (now ${fsmName(state?.fsm)}).` : '';
  });
  for (const {button,action} of buttons) {
    const supported = !state?.connected || (state.capabilities || []).includes(action.method);
    const advertised = action.method !== 'ExecuteAction' || state?.arm_ids?.includes(action.args[0]);
    const permitted = !state?.connected || allowed(action);
    button.disabled = !active || busy || actionBusy || !advertised || !supported || !permitted;
    button.title = !supported ? 'Needs the robot’s built-in motion service; this simulator connection drives velocity only.'
      : !advertised ? 'Not advertised by this robot. Check the arm service or firmware.'
      : !permitted ? whyNot(action)
      : [action.remote && `Remote: ${action.remote}.`, action.caution || action.note].filter(Boolean).join(' ') || action.label;
  }
  const checksDone = state?.mode === 'sim' || ['checkClear','checkSupport','checkNormal'].every(id => $(id).checked);
  $('armButton').disabled = busy || !state?.connected || Boolean(state?.armed && !active) || (!active && !checksDone);
  $('armButton').textContent = active ? '◈  Disarm this console' : state?.armed ? 'Control owned by another tab' : '◇  Arm this console';
  $('armButton').classList.toggle('is-armed', active);
  $('connectButton').disabled = busy || Boolean(state?.connected);
  $('disconnectButton').disabled = busy || !state?.connected;
  $('connectionMode').disabled = busy || Boolean(state?.connected);
  $('address').disabled = busy || Boolean(state?.connected);
  const simRunning = Boolean(simStatus?.running);
  $('simFloor').disabled = !simRunning || !simStatus?.band?.enabled;
  $('simRobotReset').disabled = !simRunning || !simStatus?.can_reset;
}
function render() {
  if (!state) return;
  const active = ownControl();
  const badges = {sim:['SIMULATOR','sim'], robot:['LIVE ROBOT','live']};
  const [badgeText, badgeClass] = badges[state.mode] || ['OFFLINE','neutral'];
  $('modeBadge').textContent = badgeText;
  $('modeBadge').className = 'pill ' + badgeClass;
  $('topStatus').className = 'status' + (state.connected ? ' connected' : '');
  $('topStatus').replaceChildren(document.createElement('i'), document.createTextNode(state.connected ? 'Service connected' : 'Disconnected'));
  $('serviceValue').textContent = state.connected ? {sim:'Simulator streaming', robot:'Responding'}[state.mode] : 'Not connected';
  const readers = state.telemetry?.command_readers;
  $('serviceDetail').textContent = state.reply_age === null ? 'Read-only check before arming'
    : `Last reply ${state.reply_age.toFixed(1)} s ago` + (readers === undefined ? '' : ` · ${readers} velocity reader${readers === 1 ? '' : 's'}`);
  $('fsmValue').textContent = hasFsm() ? fsmName(state.fsm) : '—';
  $('fsmDetail').textContent = hasFsm() ? `FSM ${state.fsm} · GetFsmId` : state.connected ? 'No motion service (velocity only)' : 'Reported by GetFsmId';
  $('authorityValue').textContent = active ? 'This console' : state.armed ? 'Another browser' : 'Disarmed';
  $('authorityDetail').textContent = state.armed ? 'Live browser heartbeat required' : 'No browser owns control';
  const velocity = state.velocity || [0,0,0];
  $('velocityValue').replaceChildren(document.createTextNode(Math.hypot(velocity[0],velocity[1]).toFixed(2) + ' '), Object.assign(document.createElement('small'),{textContent:'m/s'}));
  $('yawValue').textContent = velocity[2].toFixed(2) + ' rad/s rotation';
  $('driveBadge').textContent = noVelocityReader() ? 'NO VELOCITY INPUT' : state.connected && !canWalk() ? 'NEEDS MAIN OPERATION CONTROL' : active ? 'ARMED' : 'LOCKED';
  $('driveBadge').className = 'pill ' + (active && canWalk() ? 'armed' : 'neutral');
  $('robotDot').className = state.connected ? 'connected' : '';
  const where = state.mode === 'sim' ? [`Simulator · ${state.address || '127.0.0.1'}`, `DDS domain ${state.sim_domain}`] : ['127.0.0.1 · G1 EDU', 'DDS domain 0'];
  $('railProfile').replaceChildren(document.createTextNode(where[0]), document.createElement('br'), document.createTextNode(where[1]));
  $('robotViewStatus').textContent = state.connected ? {sim:'Simulator · ' + (state.profile || 'DDS'), robot:'Motion service connected'}[state.mode] : 'Awaiting connection';
  $('armMessage').textContent = state.arm_message;
  const telemetry = state.telemetry || {};
  $('telemetryState').textContent = telemetry.age === undefined ? 'No samples' : telemetry.age < 2 ? 'Receiving' : `Stale (${telemetry.age.toFixed(1)} s)`;
  $('temperature').textContent = telemetry.max_temperature === undefined ? '—' : `${telemetry.max_temperature} °C`;
  $('orientation').textContent = telemetry.rpy ? telemetry.rpy.slice(0,2).map(v => `${(v*180/Math.PI).toFixed(1)}°`).join(' / ') : '—';
  const log = $('eventLog'); log.replaceChildren();
  for (const event of (state.events || []).slice(0,15)) {
    const li = document.createElement('li'), time = document.createElement('time'), message = document.createElement('span');
    time.textContent = event.time; message.textContent = event.message;
    li.className = event.level; li.append(time,message); log.append(li);
  }
  renderSteps();
  setButtonState();
}

// Start-up sequence (G1 manual: boot -> Damping Mode -> Lock Stand -> Main Operation Control) ----
const STEPS = [
  {action:'damp', title:'Damping Mode', text:'Motors resist motion. The robot hangs from the gantry (support band).'},
  {action:'lock_stand', title:'Lock Stand', text:'Ready mode: the legs move into the standing posture within about 5 s. No balance yet.'},
  {sim:'floor', title:'Feet on the ground', text:'Lower the gantry until both feet are flat on the floor.'},
  {action:'start', title:'Main Operation Control', text:'The robot starts balancing. It may take a few steps.'},
  {sim:'release', title:'Remove support', text:'Release the gantry once the robot stands on its own.'},
  {title:'Walk & gestures', text:'Hold a direction to walk. Gestures play once the robot stands still.'},
];
function startupStage() {
  if (!state?.connected || !hasFsm()) return -1;
  const fsm = state.fsm, sim = state.mode === 'sim' && simStatus?.running, band = simStatus?.band;
  const feet = simStatus?.service?.feet_load ?? 0;
  if (fsm === 0) return 0;
  if (fsm === 1) return 1;
  if (fsm === 4) return sim && band?.enabled && feet < 0.3 ? 2 : 3;
  if (config.motion_modes.includes(fsm)) return sim && band?.enabled ? 4 : 5;
  return -2;
}
const STEP_LISTS = [['startupSteps', 'startupNote'], ['fullSteps', 'fullNote']];
function buildSteps() {
  for (const [listId] of STEP_LISTS) if ($(listId)) buildStepList($(listId));
}
function buildStepList(list) {
  STEPS.forEach((step, index) => {
    const li = document.createElement('li'), marker = document.createElement('span'), body = document.createElement('div');
    const title = document.createElement('strong'), text = document.createElement('span');
    marker.className = 'step-marker'; marker.textContent = String(index + 1);
    title.textContent = step.title; text.className = 'step-text'; text.textContent = step.text;
    body.append(title);
    const action = step.action && config.actions.find(a => a.id === step.action);
    if (action?.remote) body.append(Object.assign(document.createElement('kbd'), {textContent: action.remote}));
    body.append(text);
    li.append(marker, body);
    if (action) {
      const button = document.createElement('button');
      button.type = 'button'; button.className = 'step-button'; button.textContent = action.label; button.disabled = true;
      button.addEventListener('click', () => sendAction(action));
      buttons.push({button, action}); li.append(button);
    } else if (step.sim) {
      const button = document.createElement('button');
      button.type = 'button'; button.className = 'step-button sim-only';
      button.textContent = step.sim === 'floor' ? 'Lower to floor' : 'Release band';
      button.addEventListener('click', () => simControl(step.sim === 'floor' ? {band:{floor:true}} : {band:{enable:false}}));
      li.append(button);
    }
    list.append(li);
  });
}
function renderSteps() {
  const stage = startupStage(), sim = state?.mode === 'sim' && Boolean(simStatus?.running);
  for (const [listId] of STEP_LISTS) if ($(listId)) [...$(listId).children].forEach((li, index) => {
    const step = STEPS[index];
    li.className = stage < 0 ? '' : index < stage ? 'done' : index === stage ? 'current' : '';
    const text = li.querySelector('.step-text');
    if (step.sim === 'floor') text.textContent = sim ? 'Lower the support band until both feet are flat on the floor.' : 'Lower the gantry until both feet are flat on the floor.';
    if (step.sim === 'release') text.textContent = sim ? 'Release the support band: the robot now balances on its own.' : 'Slacken the gantry once the robot stands on its own.';
    const simButton = li.querySelector('.sim-only');
    if (simButton) {
      simButton.hidden = !sim;
      simButton.disabled = !sim || !simStatus?.band?.enabled || (step.sim === 'release' && !inMotionMode());
      simButton.title = step.sim === 'release' && !inMotionMode() ? 'Release the band once the robot is in Main Operation Control.' : '';
    }
    li.querySelector('.step-marker').textContent = stage >= 0 && index < stage ? '✓' : String(index + 1);
  });
  const notes = {
    '-1': state?.connected ? 'This connection has no motion service, so there is no start-up sequence: velocity commands only.'
         : 'Connect, then arm this console. Each step unlocks the next, as on the remote.',
    '-2': {2:'Squat Mode (no balance). Lock Stand stands it back up; Damping Mode relaxes it.',
           3:'Seated Mode (no balance). Lock Stand stands it back up; Damping Mode relaxes it.',
           706:'Squat Switch: squatting. Press Squat Switch again to stand up into Main Operation Control.',
           702:'Lying And Standing in progress.'}[state?.fsm] || `${fsmName(state?.fsm)}. Damping Mode returns to the start of the sequence.`,
    0:'Powered on in Zero Torque Mode: start with Damping Mode.',
    1:'Next: Lock Stand.',
    2:sim ? 'Next: lower the robot until its feet carry weight.' : 'Next: lower the gantry, then Main Operation Control.',
    3:'Next: Main Operation Control (R1 + X on the remote).',
    4:'Balancing. Release the band when you are ready; it will stand on its own.',
    5:'Ready. Walk with the drive pad, change gait, or play gestures. Damping Mode or Esc when done.',
  };
  const note = (!ownControl() && state?.connected && stage !== -1 ? 'Arm this console to use the buttons. ' : '') + notes[stage];
  for (const [, noteId] of STEP_LISTS) if ($(noteId)) $(noteId).textContent = note;
}
function confirmText(title, text) {
  return new Promise(resolve => {
    const dialog = $('confirmDialog');
    $('confirmTitle').textContent = title;
    $('confirmText').textContent = text;
    dialog.returnValue = 'cancel';
    dialog.addEventListener('close', () => resolve(dialog.returnValue === 'confirm'), {once:true});
    dialog.showModal();
  });
}
function confirmAction(action) {
  if (!action.caution || action.no_confirm_from.includes(state?.fsm)) return Promise.resolve(true);
  return confirmText(action.remote ? `${action.label} · ${action.remote}` : action.label, action.caution);
}
async function sendAction(action) {
  if (!ownControl() || actionBusy) return;
  clearInput(); actionBusy = true; render();
  try {
    await releaseMovement();
    if (!await confirmAction(action)) return;
    if (!generation) throw new Error('Control was disarmed. Arm again before sending this action.');
    const result = await request('/api/action', {owner, generation, action:action.id, confirmed:true});
    const now = result.fsm !== undefined && result.fsm !== null ? ` Robot mode: ${fsmName(result.fsm)}.` : '';
    notice(`${action.label}: acknowledged.${now} Watch the robot to verify completion.`);
  } catch (error) { notice(error.message,true); }
  finally { actionBusy = false; await refreshStatus(); }
}
function buildCatalog() {
  const groups = new Set();
  const groupTitles = {Position:'POSITION MODES & RECOVERY', Gait:'MAIN OPERATION CONTROL'};
  for (const action of config.actions) {
    if (action.group === 'Start-up' && action.id !== 'damp') { addReference(action); continue; }
    const button = document.createElement('button');
    button.type = 'button'; button.className = 'action-button'; button.disabled = true;
    const name = document.createElement('span'); name.className = 'action-name'; name.textContent = action.label;
    button.append(name);
    if (action.remote) button.append(Object.assign(document.createElement('kbd'), {textContent: action.remote}));
    button.addEventListener('click', () => sendAction(action));
    buttons.push({button,action});
    if (['Protection','Start-up'].includes(action.group)) $('protectionActions').append(button);
    else if (['Gestures','Arm library'].includes(action.group)) $('gestureActions').append(button);
    else {
      if (!groups.has(action.group)) {
        const group = document.createElement('div'); group.className='group-label'; group.textContent=groupTitles[action.group] || action.group.toUpperCase();
        $('postureActions').append(group); groups.add(action.group);
      }
      $('postureActions').append(button);
    }
    addReference(action);
  }
  for (const item of config.unavailable) {
    const div = document.createElement('div'), name = document.createElement('strong'), reason = document.createElement('span');
    div.className='unavailable-item'; name.textContent=item.label; reason.textContent=item.reason;
    div.append(name,reason); $('unavailableList').append(div);
  }
  buildSteps();
}
function addReference(action) {
  const tr = document.createElement('tr');
  const from = action.allowed_from === null ? 'any mode' : [...new Set(action.allowed_from.map(fsmName))].join(', ');
  for (const text of [action.label + (action.remote ? ` (${action.remote})` : ''), `${action.method}(${action.args.join(', ')})`,
                      `From: ${from}. ` + (action.note || action.caution || 'Robot firmware and current state must permit the action.')]) {
    const td = document.createElement('td'); td.textContent = text; tr.append(td);
  }
  $('referenceRows').append(tr);
}
async function refreshStatus() {
  try {
    state = await request('/api/status');
    if (!state.armed || state.owner !== owner) { generation = null; clearInput(); }
    render();
  } catch (error) {
    generation = null; clearInput();
    if (state) { state.connected = false; state.armed = false; render(); }
    notice('Local service is unavailable. Robot stop cannot be confirmed; use the physical controller.', true);
  }
}
async function poll() { await refreshStatus(); setTimeout(poll,500); }
function modeChanged() {
  const mode = $('connectionMode').value;
  addresses[addressMode] = $('address').value.trim();
  addressMode = mode;
  $('address').value = addresses[addressMode];
  const sim = mode === 'sim';
  $('addressLabel').textContent = sim ? 'DDS bind address on this PC' : 'This PC’s robot Ethernet IPv4';
  $('addressHelp').textContent = sim
    ? `127.0.0.1 for a simulator on this PC. For one on another machine, use this PC’s address on that network (never 192.168.123.x). DDS domain ${state?.sim_domain ?? 1}.`
    : 'Use the PC address, not the robot’s .161 or .164 address.';
  $('connectButton').replaceChildren(document.createTextNode(sim ? 'Connect to simulator' : 'Connect to robot'), Object.assign(document.createElement('span'),{textContent:'↗'}));
  $('liveNote').textContent = sim ? 'Simulator mode needs a running simulator publishing rt/lowstate. With the MuJoCo launcher every button goes to its simulated motion service and shows in the view; Isaac Lab Wholebody tasks take velocity only.'
    : state?.allow_robot ? 'Live enabled. Connect performs read-only service checks; arming enables commands.' : 'Live disabled. Restart with .\\start-control.ps1 -Robot to enable robot connections.';
  setButtonState();
  if (typeof refreshSim === 'function') refreshSim();
}

document.querySelectorAll('.nav').forEach(button => button.addEventListener('click', () => {
  if (generation) backgroundStop();
  document.querySelectorAll('.tab-panel').forEach(panel => panel.hidden = panel.id !== button.dataset.tab);
  document.querySelectorAll('.nav').forEach(nav => nav.classList.toggle('active',nav === button));
  $('pageTitle').textContent = button.lastChild.textContent.trim();
  $('modeBadge').hidden = button.dataset.tab === 'hand';  // the badge is the G1's; the hand page has its own
  refreshSim();
}));
document.querySelectorAll('.motion').forEach(button => {
  button.addEventListener('pointerdown', event => {
    if (!ownControl() || actionBusy || !canWalk() || (event.pointerType === 'mouse' && event.button !== 0)) return;
    event.preventDefault(); (button.closest('[data-drive-area]') || $('driveFocus')).focus({preventScroll:true});
    clearInput(); pointerDirection = button.dataset.drive; button.classList.add('pressed');
    button.setPointerCapture(event.pointerId);
  });
  for (const type of ['pointerup','pointercancel','lostpointercapture']) button.addEventListener(type, () => {
    if (pointerDirection) releaseMovement();
  });
});
document.addEventListener('keydown', event => {
  if (event.key === 'Escape') {
    if ($('confirmDialog').open) $('confirmDialog').close('cancel');
    if (state?.connected) stopControl(); return;
  }
  if (!ownControl() || actionBusy || !canWalk() || !inDriveArea(document.activeElement)) return;
  if (event.code === 'Space') { event.preventDefault(); spaceHeld = true; }
  const key = event.key.toLowerCase();
  if (keyDirections[key]) { event.preventDefault(); keys.add(key); }
});
document.addEventListener('keyup', event => {
  if (event.code === 'Space' || keyDirections[event.key.toLowerCase()]) {
    if (event.code === 'Space') { spaceHeld = false; keys.clear(); }
    else keys.delete(event.key.toLowerCase());
    if (!spaceHeld || keys.size === 0) releaseMovement();
  }
});
driveAreas().forEach(area => area.addEventListener('focusout', event => { if (!area.contains(event.relatedTarget)) releaseMovement(); }));
window.addEventListener('blur', backgroundStop);
window.addEventListener('pagehide', backgroundStop);
document.addEventListener('visibilitychange', () => { if (document.hidden) backgroundStop(); });
$('stopButton').addEventListener('click', () => stopControl());
$('speed').addEventListener('input', () => $('speedLabel').textContent = Number($('speed').value).toFixed(2) + ' m/s');
$('turnSpeed').addEventListener('input', () => $('turnLabel').textContent = Number($('turnSpeed').value).toFixed(2) + ' rad/s');
$('connectionMode').addEventListener('change', modeChanged);
['checkClear','checkSupport','checkNormal'].forEach(id => $(id).addEventListener('change', () => {
  if (ownControl() && !$(id).checked) stopControl('Control disarmed because a setup check was cleared.');
  setButtonState();
}));
$('connectButton').addEventListener('click', async () => {
  busy = true; render();
  try {
    notice('Checking connection. No motion commands are sent during connection.');
    state = await request('/api/connect', {mode:$('connectionMode').value,address:$('address').value.trim()}, 20000);
    notice({sim: state.sim_backend === 'service'
              ? `Simulator connected with its simulated motion service; the robot is in ${fsmName(state.fsm)}. Arm this console, then follow the start-up sequence.`
              : state.telemetry?.command_readers === 0
              ? 'Simulator connected: rt/lowstate is arriving, but nothing reads velocity commands (unitree_mujoco is low-level only). Telemetry is live; driving needs an Isaac Lab Wholebody task.'
              : 'Simulator connected: rt/lowstate is arriving. Arm to send velocity commands to the simulator.',
            robot:`Motion service responded; the robot is in ${fsmName(state.fsm)}. Verify the physical setup, then arm.`}[state.mode]);
  } catch (error) { notice(error.message,true); }
  finally { busy=false; await refreshStatus(); }
});
$('disconnectButton').addEventListener('click', async () => {
  generation = null; clearInput(); busy=true; render();
  try { await request('/api/disconnect',{}); notice('Disconnected.'); }
  catch (error) { notice(error.message,true); }
  finally { busy=false; await refreshStatus(); }
});
$('armButton').addEventListener('click', async () => {
  if (ownControl()) { await stopControl('Control disarmed.'); return; }
  busy=true; render();
  try {
    if (!document.hasFocus()) throw new Error('Keep this browser focused to arm control.');
    const result = await request('/api/arm',{owner,checks:{clear:$('checkClear').checked,support:$('checkSupport').checked,normal:$('checkNormal').checked}});
    generation = result.generation; sequence=0; state.armed=true; state.owner=owner;
    if (!document.hasFocus() || document.hidden) { backgroundStop(); return; }
    clearInput();
    notice(noVelocityReader() ? 'Control armed, but no simulator reads velocity commands, so the drive pad stays disabled. Escape disarms.'
      : canWalk() ? 'Control armed. Hold a direction to move. Escape requests stop and disarms.'
      : `Control armed. The robot is in ${fsmName(state.fsm)}: follow the start-up sequence to Main Operation Control before walking.`);
  } catch (error) { notice(error.message,true); }
  finally { busy=false; await refreshStatus(); }
});
async function loadAdapters(chooseAddress=false) {
  $('refreshNetwork').disabled=true; $('networkList').textContent='Reading Windows network adapters…';
  try {
    const data = await request('/api/network',undefined,15000); $('networkList').replaceChildren();
    if (chooseAddress) {
      const found = data.interfaces.flatMap(adapter => adapter.addresses);
      const candidate = found.find(ip => /^192\.168\.123\./.test(ip.address) && !['161','164'].includes(ip.address.split('.').pop()));
      if (candidate && !state?.connected) {
        addresses.robot = candidate.address;
        if (addressMode === 'robot') $('address').value = candidate.address;
      }
    }
    for (const adapter of data.interfaces) {
      const div=document.createElement('div'), name=document.createElement('strong'), info=document.createElement('span'), status=document.createElement('span');
      div.className='network-adapter'; name.textContent=adapter.name + ' · ' + adapter.description;
      info.textContent=adapter.addresses.map(ip=>`${ip.address}/${ip.prefix}`).join(', ') || 'No IPv4 address';
      status.textContent=adapter.status; status.className=adapter.status === 'Up' ? 'up' : 'down';
      div.append(name,info,status); $('networkList').append(div);
    }
    if (!data.interfaces.length) $('networkList').textContent='No physical adapters returned.';
  } catch(error) { $('networkList').textContent=error.message; }
  finally { $('refreshNetwork').disabled=false; }
}
$('refreshNetwork').addEventListener('click', () => loadAdapters(true));

// Simulator view: MJPEG relayed by the console from g1_control.sim.mujoco_g1 ----------------
let simStatus = null, simPopped = false, simDrag = null, simTimer = null;
let simPending = {azimuth:0, elevation:0, zoom:1};
const simSelected = () => $('connectionMode').value === 'sim' || state?.mode === 'sim';
function simDock(popped) {
  simPopped = popped;
  const panel = $('simPanel'), view = document.querySelector('.robot-view');
  panel.classList.toggle('floating', popped);
  (popped ? document.body : view).append(panel);
  document.getElementById('simDockedNote')?.remove();
  if (popped) {
    const note = Object.assign(document.createElement('p'), {id:'simDockedNote', className:'sim-docked-note', textContent:'Simulator view popped out. Use Dock to bring it back here.'});
    view.append(note);
  }
  $('simPop').textContent = popped ? 'Dock' : 'Pop out';
}
function renderSim(status) {
  const show = simSelected();
  simStatus = show ? status : null;
  const running = Boolean(show && status?.running);
  if (!running && simPopped) simDock(false);
  document.querySelector('.robot-view').classList.toggle('sim', show);
  $('simPanel').hidden = !running;
  $('simMissing').hidden = !show || running;
  const img = $('simView'), visible = !$('operate').hidden || simPopped;
  if (running && visible && !img.getAttribute('src')) img.src = '/sim/stream.mjpg?t=' + Date.now();
  if ((!running || !visible) && img.getAttribute('src')) img.removeAttribute('src');
  if (state) { renderSteps(); setButtonState(); }
  if (!running) return;
  const s = status.service, parts = [`Real time ${status.realtime.toFixed(2)}×`];
  if (s) {
    parts.push(s.fsm_name);
    if (s.balance) parts.push(s.balance === 'stand' ? 'standing still' : 'stepping');
    if (s.gesture) parts.push(s.gesture);
    if (s.lowcmd_override) parts.push('rt/lowcmd has the motors');
    if (status.band.enabled && s.feet_load !== null) parts.push(`feet carry ${Math.round(s.feet_load * 100)}%`);
  } else parts.push('low-level only: no simulated motion service');
  parts.push(status.band.enabled ? `support band ${status.band.length.toFixed(2)} m` : 'support band released');
  $('simStatus').textContent = parts.join(' · ') + (s?.event ? ' — ' + s.event : '');
  $('simBand').textContent = status.band.enabled ? 'Release band' : 'Attach band';
  $('simFollow').setAttribute('aria-pressed', String(status.camera.track));
}
async function refreshSim() {
  if (!simSelected()) { renderSim(null); return; }
  try { renderSim(await request('/api/sim/status', undefined, 2500)); } catch (_) { renderSim(null); }
}
async function pollSim() { await refreshSim(); setTimeout(pollSim, 1000); }
async function simControl(body) {
  try { renderSim(await request('/api/sim/control', body, 3000)); }
  catch (error) { notice(error.message, true); }
}
function queueCamera() {
  if (simTimer) return;
  simTimer = setTimeout(() => {
    const camera = simPending; simPending = {azimuth:0, elevation:0, zoom:1}; simTimer = null;
    simControl({camera});
  }, 70);
}
$('simView').addEventListener('pointerdown', event => {
  simDrag = {x:event.clientX, y:event.clientY};
  $('simView').setPointerCapture(event.pointerId); event.preventDefault();
});
$('simView').addEventListener('pointermove', event => {
  if (!simDrag) return;
  simPending.azimuth -= (event.clientX - simDrag.x) * 0.4;
  simPending.elevation -= (event.clientY - simDrag.y) * 0.3;
  simDrag = {x:event.clientX, y:event.clientY}; queueCamera();
});
for (const type of ['pointerup','pointercancel','lostpointercapture']) $('simView').addEventListener(type, () => { simDrag = null; });
$('simView').addEventListener('wheel', event => {
  event.preventDefault(); simPending.zoom *= event.deltaY > 0 ? 1.1 : 1 / 1.1; queueCamera();
}, {passive:false});
$('simView').addEventListener('dblclick', () => simControl({camera:{reset:true}}));
$('simView').addEventListener('error', () => $('simView').removeAttribute('src'));  // next poll reconnects
$('simFollow').addEventListener('click', () => simControl({camera:{track: $('simFollow').getAttribute('aria-pressed') !== 'true'}}));
$('simReset').addEventListener('click', () => simControl({camera:{reset:true}}));
document.querySelectorAll('[data-band]').forEach(button => button.addEventListener('click', () => simControl({band:{delta:Number(button.dataset.band)}})));
$('simFloor').addEventListener('click', () => simControl({band:{floor:true}}));
$('simBand').addEventListener('click', () => simControl({band:{enable: !simStatus?.band?.enabled}}));
$('simRobotReset').addEventListener('click', async () => {
  if (await confirmText('Reset robot', 'Puts the simulated robot back in the support band, powered on in Zero Torque Mode. Start the sequence again from Damping Mode.'))
    simControl({robot:{reset:true}});
});
$('simPop').addEventListener('click', () => simDock(!simPopped));

async function boot() {
  try {
    config=await request('/api/config'); buildCatalog();
    await refreshStatus(); modeChanged(); heartbeat(); poll(); pollSim(); loadAdapters(true);
  } catch(error) { notice('Could not initialize the console: '+error.message,true); }
}
boot();
