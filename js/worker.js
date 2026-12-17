// Simulation worker: MuJoCo WASM + the policy (onnxruntime-web) + the demo controller, in real time.
// Posts the body poses every control step; receives user input from the page (js/main.js).
import { Sim } from './sim.js';
import { Policy } from './policy.js';
import { Controller, CFG } from './controller.js';
import { GOAL_X, GOAL_W, GOAL_H, NET_D, COURT_L, COURT_W, BOARD_T, BALL_R, ARENA, PENALTY_D } from './court.js';

const MUJOCO_URL = 'https://cdn.jsdelivr.net/npm/@mujoco/mujoco@3.12.0/mujoco.js';
const ORT_URL = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.19.2/dist/ort.wasm.min.mjs';
const ORT_WASM = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.19.2/dist/';

let mj, model, sim, policy, ctrl, spec, inits;
let running = false, speed = 1.0, adapterOn = true, eight = false;
// Modes (home screen, js/main.js): 'free' = the court as before; 'penalty' = native shoot from the futsal 6 m mark.
// paused: the menu is up, or a penalty is being aimed (the run-up start is held still until the user shoots).
let mode = 'free', paused = true, shootStarts = null, penFallAt = null;
let hold = false;   // the page's "rotate to landscape" overlay is up (phones): freeze the game, keep mode and aim
const pen = { foot: 0, technique: 0, placed: null, aiming: true };
const SPOT = [GOAL_X - PENALTY_D, 0];   // the regulation spot, 11 m
const input = { dir: null, sprint: false, lock: false };
let lockFace = null;   // Q held: the facing at the press, kept while moving off the ball (back-pedal / side-step)
// eight-skill policy: with no direction key held for IDLE_S while dribbling, the player leaves the ball and stands
// (dribble -> offball idle edge); a direction key (or Space) in offball runs back to the ball first.
const IDLE_S = 0.5;
let lastDirT = 0;
const post = (m, t) => self.postMessage(m, t || []);

// Loading progress for the page's bar: frac in [0, 1] at each milestone; the two large downloads (scene, policy) report
// their bytes in between (DL_SPAN of the bar). Without a Content-Length the expected size is used.
const DL = { lo: 0.26, hi: 0.80, got: {}, total: {} };
const progress = (label, frac) => post({ type: 'progress', label, frac });
async function fetchBytes(url, label, expect) {
  const r = await fetch(url); if (!r.ok) throw new Error(`${url}: ${r.status}`);
  // a compressed response (GitHub Pages gzips) gives the COMPRESSED Content-Length but streams decompressed bytes
  const total = (!r.headers.get('content-encoding') && Number(r.headers.get('content-length'))) || expect;
  DL.total[label] = total; DL.got[label] = 0;
  if (!r.body || !r.body.getReader) { const b = new Uint8Array(await r.arrayBuffer()); DL.got[label] = total; return b; }
  const reader = r.body.getReader(), parts = []; let n = 0, last = 0;
  for (;;) {
    const { done, value } = await reader.read(); if (done) break;
    parts.push(value); n += value.length; DL.got[label] = Math.min(n, total);
    if (performance.now() - last > 80) {
      last = performance.now();
      const got = Object.values(DL.got).reduce((a, b) => a + b, 0), tot = Object.values(DL.total).reduce((a, b) => a + b, 0);
      progress(`downloading ${(got / 1e6).toFixed(1)} / ${(tot / 1e6).toFixed(1)} MB`, DL.lo + (DL.hi - DL.lo) * Math.min(got / tot, 1));
    }
  }
  const out = new Uint8Array(n); let o = 0; for (const p of parts) { out.set(p, o); o += p.length; }
  return out;
}

function geomInfo() {
  const m = model, n = m.ngeom;
  const meshes = {};
  for (let g = 0; g < n; g++) {
    const id = m.geom_dataid[g];
    if (m.geom_type[g] === 7 && id >= 0 && !(id in meshes)) {
      const va = m.mesh_vertadr[id], vn = m.mesh_vertnum[id], fa = m.mesh_faceadr[id], fn = m.mesh_facenum[id];
      meshes[id] = { vert: Float32Array.from(m.mesh_vert.subarray(3 * va, 3 * (va + vn))), face: Int32Array.from(m.mesh_face.subarray(3 * fa, 3 * (fa + fn))) };
    }
  }
  return { ngeom: n, nbody: m.nbody, type: Int32Array.from(m.geom_type), size: Float64Array.from(m.geom_size),
    pos: Float64Array.from(m.geom_pos), quat: Float64Array.from(m.geom_quat), body: Int32Array.from(m.geom_bodyid),
    rgba: Float32Array.from(m.geom_rgba), dataid: Int32Array.from(m.geom_dataid), meshes,
    groundGeom: spec.ground_geom, ballBody: spec.ball.body_id, ballRadius: m.geom_size[3 * firstGeomOf(spec.ball.body_id)],
    charIds: spec.char.body_ids, charNames: spec.char.body_names };
}

function firstGeomOf(body) { for (let g = 0; g < model.ngeom; g++) if (model.geom_bodyid[g] === body) return g; return 0; }

// Futsal court (js/court.js). Every attempt starts from a recorded training reset at the centre spot (lateral offset up
// to 1.5 m), turned toward the goal centre (Controller.placeState).
// Ball-only arena rules (the training scene had neither): the ball bounces off the boards (restitution 0.5) and a ball
// that went in through the goal mouth stops in the net. Nothing touches the character.
let prevBallX = null;
function arenaBall() {
  const d = sim.data, qa = spec.ball.root_qadr, va = spec.ball.root_dadr, q = d.qpos, v = d.qvel;
  // goal: the ball crosses the goal line between the posts and under the bar (checked every control step)
  if (prevBallX !== null && prevBallX < GOAL_X && q[qa] >= GOAL_X && Math.abs(q[qa + 1]) < GOAL_W / 2 - BALL_R && q[qa + 2] < GOAL_H - BALL_R)
    ctrl.events.push({ t: ctrl.time, type: 'goal' });
  prevBallX = q[qa];
  let hit = false;
  const lim = (i, bound, sign) => {   // keep q[i] on the field side of `bound`; reflect the velocity component
    if (sign * (q[qa + i] - bound) > 0) { q[qa + i] = bound; if (sign * v[va + i] > 0) v[va + i] *= -0.5; hit = true; }
  };
  const inner = BOARD_T / 2 + BALL_R;
  if (Math.abs(q[qa + 1]) < GOAL_W / 2 && q[qa + 2] < GOAL_H && q[qa] > GOAL_X && q[qa] < GOAL_X + NET_D + 0.5) {
    // the net takes the ball dead (it kept 10% of a 27 m/s shot and rolled 3 m back out)
    if (q[qa] > GOAL_X + NET_D - BALL_R) { q[qa] = GOAL_X + NET_D - BALL_R; v[va] *= -0.02; v[va + 1] *= 0.15; v[va + 2] *= 0.3; for (let k = 3; k < 6; k++) v[va + k] *= 0.2; hit = true; }
  }
  lim(0, ARENA.x1 - inner, 1); lim(0, ARENA.x0 + inner, -1); lim(1, ARENA.y1 - inner, 1);
  if (hit) mj.mj_forward(model, d);
}
// Soft walls for the user's direction: within WALL_MARGIN of a board (or of the open near side, 1.5 m past the
// touchline) the component pointing into it is dropped, so the player runs along the boards instead of into them.
const WALL_MARGIN = 1.2, NEAR_Y = -(COURT_W / 2 + 1.5);
function wallSafe(dir) {
  if (!dir) return dir;
  const x = sim.data.xpos[3], y = sim.data.xpos[4];
  let [dx, dy] = dir;
  if ((x > ARENA.x1 - WALL_MARGIN && dx > 0) || (x < ARENA.x0 + WALL_MARGIN && dx < 0)) dx = 0;
  if ((y > ARENA.y1 - WALL_MARGIN && dy > 0) || (y < NEAR_Y && dy < 0)) dy = 0;
  const n = Math.hypot(dx, dy);
  return n < 1e-3 ? null : [dx / n, dy / n];
}
// Penalty: ONE fixed native shoot start per foot x technique (assets/shoot_starts.json: the clip's frame 0, its own
// static ball; instep = 224_AA_Soccer_Player_FreeKick01, inside = ronaldo_free_kick_01), turned about the ball so the
// clip's strike heading (the azimuth anchor of the shoot command) points at the goal centre, ball on the spot. Held still
// while aiming; shootPenalty runs the native episode.
function setupPenalty(reason = 'penalty') {
  const st = shootStarts.find((s) => s.technique === pen.technique && s.foot === pen.foot);
  pen.placed = ctrl.placeAboutBall(st, -st.strike_heading, SPOT);
  ctrl.startShot(pen.placed, { vel: [20, 0, 0], foot: pen.foot, technique: pen.technique });
  ctrl.adapter = adapterOn; ctrl.getupOn = eight; crossedAt = null; slowFor = 0; penFallAt = null;
  ctrl.onRespawn = () => setupPenalty('after the shot');
  pen.aiming = true; paused = true;
  post({ type: 'reset', reason }); sendState([]);
}
// speed m/s, azDeg: + = to the shooter's right (seen from behind, the goal at +x: right = -y), elDeg up
function shootPenalty({ speed: v, azDeg, elDeg }) {
  if (mode !== 'penalty' || !pen.aiming) return;
  const az = -azDeg * Math.PI / 180, el = elDeg * Math.PI / 180;
  ctrl.startShot(pen.placed, { vel: [v * Math.cos(el) * Math.cos(az), v * Math.cos(el) * Math.sin(az), v * Math.sin(el)],
    foot: pen.foot, technique: pen.technique });
  pen.aiming = false; paused = false;
}
function newAttempt(reason) { prevBallX = null; if (mode === 'penalty') setupPenalty(reason); else resetScene('dribble', reason); }
// Free play starts from the fixed offball stand (init_states 'stand') on the centre spot, facing the goal, with the ball
// static STAND_BALL m in front: a key towards the ball hands over to dribble, Space runs in and shoots (both 16/16 for
// 0.6-1.5 m, test/stand_start_eval.mjs). Exports without offball keep the old dribble-reset start.
const STAND_BALL = 0.7;
function resetScene(kind = 'dribble', reason = 'start') {
  const pos = [GOAL_X - COURT_L / 2, 0];
  if (eight && inits.stand && kind === 'dribble') {
    const st = ctrl.placeState(inits.stand[0], pos, 0), a = spec.ball.root_qadr, v = spec.ball.root_dadr, r = spec.char.root_qadr;
    st.qpos[a] = st.qpos[r] + STAND_BALL; st.qpos[a + 1] = st.qpos[r + 1]; st.qpos[a + 2] = BALL_R;
    st.qpos[a + 3] = 1; st.qpos[a + 4] = 0; st.qpos[a + 5] = 0; st.qpos[a + 6] = 0; for (let k = 0; k < 6; k++) st.qvel[v + k] = 0;
    ctrl.resetStand(st);
  } else {
    const list = inits[kind], k = Math.floor(Math.random() * list.length);
    pos[1] = (Math.random() * 2 - 1) * 1.5;
    ctrl.reset(ctrl.placeState(list[k], pos, Math.atan2(-pos[1], GOAL_X - pos[0])), kind);
  }
  ctrl.adapter = adapterOn; lastDirT = 0; crossedAt = null; slowFor = 0;
  ctrl.onRespawn = () => resetScene('dribble', 'after the shot');
  post({ type: 'reset', reason });
}

async function init(base, pol = 'policy') {
  if (!/^[A-Za-z0-9_\/.-]+$/.test(pol) || pol.includes('..')) pol = 'policy';   // ?policy=dev/policy8_smoke (assets-relative)
  progress('loading the policy runtime', 0.02);
  const ortMod = await import(ORT_URL);
  ortMod.env.wasm.wasmPaths = ORT_WASM; ortMod.env.wasm.numThreads = 1;
  progress('loading MuJoCo', 0.10);
  const loadMujoco = (await import(MUJOCO_URL)).default;
  mj = await loadMujoco();
  progress('downloading the scene and the policy', DL.lo);
  DL.total = { scene: 6.3e6, policy: 23.1e6 }; DL.got = { scene: 0, policy: 0 };   // both registered up front
  const [mjb, onnx] = await Promise.all([fetchBytes(base + 'assets/scene.mjb', 'scene', 6.3e6), fetchBytes(base + `assets/${pol}.onnx`, 'policy', 23.1e6)]);
  progress(`downloaded ${((mjb.length + onnx.length) / 1e6).toFixed(1)} MB`, DL.hi);
  spec = await (await fetch(base + 'assets/spec.json')).json();
  const meta = await (await fetch(base + `assets/${pol}.json`)).json();
  inits = await (await fetch(base + 'assets/init_states.json')).json();
  shootStarts = (await (await fetch(base + 'assets/shoot_starts.json')).json()).starts;
  const vfs = new mj.MjVFS(); vfs.addBuffer('scene.mjb', mjb);
  model = mj.MjModel.from_binary_path('scene.mjb', vfs);
  progress('preparing the policy', 0.84);
  policy = await Policy.create(ortMod, onnx, spec, meta);
  progress('building the scene', 0.95);
  sim = new Sim(mj, model, spec);
  eight = policy.hasEdge('dribble', 'offball');   // the eight-skill export (offball, getup); the 3-edge one has neither
  ctrl = new Controller(mj, sim, policy, spec, { adapter: adapterOn, getup: eight });
  resetScene('dribble');
  post({ type: 'init', geoms: geomInfo() }); sendState([]);   // paused behind the home screen until a mode is picked
  running = true; loop();
}

// After a shot the player jogs after the ball (Controller shot follow); the next attempt starts when the ball has been
// past the goal line for 1 s (time for the GOAL banner), has (nearly) stopped, or 5 s after the launch.
let crossedAt = null, slowFor = 0;
function flightOver() {
  const d = sim.data, b = spec.ball.body_id, bx = d.xpos[3 * b];
  const v = sim.bodies('ball').vel, sp = Math.hypot(v[0], v[1], v[2]);
  const since = ctrl.time - ctrl.lastShot.launchTime;
  if (bx > GOAL_X && crossedAt === null) crossedAt = ctrl.time;
  slowFor = sp < 0.3 ? slowFor + ctrl.dt : 0;
  const over = (crossedAt !== null && ctrl.time - crossedAt >= 1.0) || slowFor >= 0.5 || since >= 5.0;
  if (over) { crossedAt = null; slowFor = 0; }
  return over;
}

function sendState(events) {
  const d = sim.data;
  const xpos = Float64Array.from(d.xpos), xquat = Float64Array.from(d.xquat);
  post({ type: 'state', xpos, xquat, t: ctrl.time, skill: ctrl.skill, phase: ctrl.phase, gate: ctrl.gate, adapter: ctrl.adapter,
    request: ctrl.request ? ctrl.request.kind : null, fallen: ctrl.fallenAt !== null, events,
    dir: ctrl.skill === 'offball' && ctrl.off && ctrl.off.mode === 'manual' ? ctrl.off.dir : ctrl.dribble.target,
    offMode: ctrl.skill === 'offball' && ctrl.off ? ctrl.off.mode : null, faceLocked: ctrl.skill === 'offball' && lockFace !== null, eight,
    mode, aiming: mode === 'penalty' && pen.aiming },
  [xpos.buffer, xquat.buffer]);
}

async function loop() {
  let simT = 0, wall0 = performance.now(), lastPerf = 0, busy = 0, steps = 0;
  while (running) {
    const target = (performance.now() - wall0) / 1000 * speed;
    let n = 0;
    const t0 = performance.now();
    while (simT < target && n < 4) {
      if (paused || hold) { simT = target; break; }
      const dir = mode === 'free' ? wallSafe(input.dir) : null;   // penalty: the keys aim, they do not steer
      if (dir && ctrl.fallenAt === null) {
        lastDirT = ctrl.time;
        if (ctrl.skill === 'dribble') {
          ctrl.setDribbleDir(dir);
          if (ctrl.request && ctrl.request.kind === 'offball') ctrl.request = null;   // a key again: keep dribbling
        } else if (ctrl.skill === 'stop' && !ctrl.request) ctrl.requestSkill('dribble', { dir });
      } else if (mode === 'free' && eight && ctrl.skill === 'dribble' && !ctrl.request && ctrl.time - lastDirT >= IDLE_S) ctrl.requestSkill('offball');
      // 1.5 m/s as in training; Shift sprints (CFG.dribbleSprint) unless a request is queued (handovers need 1 s at 1.5).
      // A slower idle speed (0.7) cost shot success 92 -> 77% and tripled idle falls (test/idle_eval.mjs).
      ctrl.dribble.speed = input.sprint && !ctrl.request ? CFG.dribbleSprint : CFG.dribbleSpeed;
      // off the ball the keys steer the player (Controller.setOffballCmd); near the ball, facing it, dribble takes over
      if (!input.lock) lockFace = null;
      else if (lockFace === null && ctrl._heading !== undefined) lockFace = [Math.cos(ctrl._heading), Math.sin(ctrl._heading)];
      if (eight && ctrl.skill === 'offball' && ctrl.fallenAt === null)
        ctrl.setOffballCmd(dir, input.sprint ? CFG.offballSprint : CFG.offballSpeed, lockFace);
      const nEv = ctrl.events.length;
      await ctrl.tick();
      simT += ctrl.dt; n++; steps++;
      if (mode === 'penalty' && penFallAt === null && ctrl.events.slice(nEv).some((ev) => ev.type === 'fall')) penFallAt = ctrl.time;
      if ((ctrl.fallenAt !== null && ctrl.time - ctrl.fallenAt > 1.5) || ctrl.failed || (penFallAt !== null && ctrl.time - penFallAt > 1.5)) {
        newAttempt('fall'); simT = target; continue; }
      if (ctrl.skill === 'offball' && ctrl.off.mode === 'follow' && flightOver()) { newAttempt('after the shot'); simT = target; continue; }
      arenaBall();
      // pelvis at the boards or off the open near side, or the ball out over the open near side: new attempt
      const rp = sim.data.xpos, cx = rp[3], cy = rp[4], by = rp[3 * spec.ball.body_id + 1];
      const out = cx > ARENA.x1 - 0.5 || cx < ARENA.x0 + 0.5 || cy > ARENA.y1 - 0.5 ? 'player at the boards'
        : cy < -ARENA.y1 - 2 ? 'player off the pitch' : by < -ARENA.y1 - 2 ? 'ball out' : null;
      if (out) { newAttempt(out); simT = target; continue; }
      sendState(ctrl.events.slice(nEv));
    }
    if (simT < target - 0.25) simT = target - 0.25;     // fell behind: drop time rather than spiral
    busy += performance.now() - t0;
    if (performance.now() - lastPerf > 1000) {
      post({ type: 'perf', msPerStep: steps ? busy / steps : 0, realtime: (busy / 1000) / Math.max((performance.now() - lastPerf) / 1000, 1e-3) });
      lastPerf = performance.now(); busy = 0; steps = 0;
    }
    await new Promise((r) => setTimeout(r, 2));
  }
}

self.onmessage = async (e) => {
  const m = e.data;
  try {
    if (m.type === 'init') await init(m.base, m.policy || 'policy');
    else if (!ctrl) return;
    else if (m.type === 'input') { input.dir = m.dir; input.sprint = !!m.sprint; input.lock = !!m.lock; }
    else if (m.type === 'mode') {
      if (m.mode === 'menu') { paused = true; return; }
      mode = m.mode === 'penalty' ? 'penalty' : 'free';
      if (mode === 'penalty') { pen.foot = m.foot ?? pen.foot; pen.technique = m.technique ?? pen.technique; setupPenalty('penalty'); }
      else { ctrl.getupOn = eight; resetScene('dribble', 'free play'); paused = false; }
    }
    else if (m.type === 'penalty_setup') {   // foot / technique changed while aiming: a start of that kind
      pen.foot = m.foot; pen.technique = m.technique; if (mode === 'penalty' && pen.aiming) setupPenalty('penalty');
    }
    else if (m.type === 'penalty_shoot') shootPenalty(m);
    else if (m.type === 'hold') hold = !!m.on;
    else if (m.type === 'shoot') {
      const shot = { kind: 'shoot', technique: m.technique ?? 0, foot: m.foot ?? null };
      // from offball: run to the ball, dribble (1 s dwell, as every dribble -> shoot handover), then shoot
      if (ctrl.skill === 'offball' && ctrl.off.mode === 'follow') { /* the shot is in flight */ }
      else if (ctrl.skill === 'offball') ctrl.requestSkill('dribble', { dir: input.dir || [...ctrl.dribble.target], then: shot });
      else { ctrl.requestSkill('shoot', shot); lastDirT = ctrl.time; }
    }
    else if (m.type === 'stop') ctrl.requestSkill('stop');
    else if (m.type === 'reset') newAttempt('R key');
    else if (m.type === 'adapter') { adapterOn = !!m.on; ctrl.adapter = adapterOn; }
    else if (m.type === 'speed') speed = m.value;
  } catch (err) {
    post({ type: 'error', message: String(err && err.stack || err) });
  }
};
