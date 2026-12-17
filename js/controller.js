// Demo state machine around the student + transition adapter (one MuJoCo character, one ball).
//
// It keeps the training edge env's rules (mimickit/envs/edge_transition_env.py) wherever the policy depends on
// them, and replaces the scripted episode with user requests:
//   - a request (shoot / stop / dribble) is queued and handed over only when the source is "ready" as in
//     training: dribble -> after a 1 s dwell, standing and the ball within reach; stop -> ball trapped (slow, at
//     the foot) and standing 0.15 s.
//   - at the handover the adapter gate opens; the exit head (sampled, min 0.2 s) closes it, as in evaluation.
//     The gate is also closed 3 s after the handover (training episodes end at target success, ~2 s).
//   - shoot: the commanded velocity points along the current dribble direction (training: the dribble command
//     direction), instep 28.5 m/s at 10 deg or inside 21 m/s at 7.5 deg; launch = strike_candidate(3, 1.5, 0.5).
//   - after a shot the ball is put back at the player's feet and the student dribbles again (no adapter edge).
//   - a fall (non-foot ground contact and low or tilted torso for 0.1 s) resets the scene after 1.5 s, or, with the
//     getup option (eight-skill policy), starts getup: once recovered (standing 0.3 s, GetupSkillEnv) it hands over to
//     dribble towards the ball when the ball is reachable, else to offball running to the ball (edge env getup source).
//   - offball (eight-skill policy): 'offball' from dribble = the idle edge (speed 0, facing the heading at the
//     handover); 'dribble' from offball = run to the ball at 2 m/s (facing it), hand over within 1 m, standing, >= 0.3 s
//     (edges.yaml offball_source), dribble direction = heading (edge env), held while the adapter is on.
import { coreObs, unionObs, context, ballForce, SKILLS, calcHeading, quatRotate } from './obs.js';

export const CFG = {
  // Shift: 4.5 m/s command (training range 0.5-5.0). The student runs ~30% under the command (1.5 -> 1.16, 2.5 -> 1.77,
  // 4.5 -> 3.35 m/s achieved; 0 ball losses, 0/24 falls; test/dribble_speed_eval.mjs). Handovers still need 1 s at 1.5.
  dribbleSprint: 4.5,
  dribbleSpeed: 1.5, dwell: 1.0, exitMinTicks: 12, maxGateS: 3.0, recoveryS: 1.0, shotRespawnS: 0.25, respawnDist: 0.55,
  maxSteerOff: 0, fallHoldS: 0.1,   // guided turn off: with 6 s, direct commands turn as well (test/turn_eval.mjs)
  fallResetS: 1.5, lostDist: 4.0, lostHoldS: 0.25, kickTimeoutS: 3.0,
  // After a shot (eight-skill policy): shoot -> offball at the shoot source's completion (launch + 1 s, standing 0.15 s,
  // edge env), jogging after the ball along the shot direction (a trained offball target command: speed in [1, 3],
  // facing = travel). The worker starts the next attempt once the flight is over. The old 0.25 s respawn cut 22-31 of
  // 64 shots short of the goal line (test/goal_eval.mjs).
  shotFollowSpeed: 1.0,
  // User-steered offball (eight-skill policy): WASD = travel direction, facing = travel unless held (Q). Speed is capped
  // inside the offball teacher's steering envelope (steering_envelope_caps at 0/45/90/135/180 deg between travel and
  // facing: forward 5.0, side-step 2.5, back-pedal 3.5 m/s; commands drawn in [0.5, cap]). Moving near the ball while
  // facing it hands over to dribble (edges.yaml offball_source: within 1 m, standing, >= 0.3 s; the trained approach
  // faces the ball, so a back-pedal or side-step into the ball does not hand over).
  offballSpeed: 2.0, offballSprint: 3.0, offballCapMargin: 0.3, offballMinSpeed: 0.5, offballFaceBallDeg: 60,
  offballTowardBallDeg: 90,   // ... and travelling at it: stepping away from a ball in front must not hand over
  // side-steps (travel 45-135 deg off the held facing, the teacher's face_gate_ramp_cos 0.707) only keep the facing up to
  // reward_steering_face_gate_speed_full = 1.0 m/s; faster lateral commands were trained with the facing relaxed, and the
  // student turns into the run (2 m/s: 64-72 deg off; 1.0 m/s: 12-24 deg; test/offball_control_eval.mjs)
  offballLateralSpeed: 1.0,
  steerCaps: [5.0, 3.5, 2.5, 2.3, 3.5],
  shots: [{ name: 'instep', speed: 28.5, elevDeg: 10 }, { name: 'inside', speed: 21.0, elevDeg: 7.5 }],
  offballRunSpeed: 2.0, offballReach: 1.0, offballMinS: 0.3,                 // edges.yaml offball_source
  // idle stop: optionally hand over only while the ball is slow and at the feet (a subset of the trained handover
  // states). Off: with 1.0 m/s / 0.9 m the ball still ended 3.2 m away (4.1 m without), since the stopping steps
  // knock it on, and 7/32 stops waited > 3 s (dev policy, test/offball_eval.mjs). Infinity = the training rule.
  idleBallSpeed: Infinity, idleBallDist: Infinity,
  getupRecoverH: 0.75, getupRecoverUp: 0.85, getupHoldS: 0.3, getupMaxS: 8.0,  // getup teacher env_config
  getupViaOffball: true,    // after a getup always run to the ball first (getup -> offball -> dribble): 28/31 vs 21/31 with a reachable-ball shortcut to dribble (dev policy, test/getup_eval.mjs)
};

const sigmoid = (x) => 1 / (1 + Math.exp(-x));

export class Controller {
  constructor(mj, sim, policy, spec, { rng = Math.random, adapter = true, getup = false } = {}) {
    this.mj = mj; this.sim = sim; this.policy = policy; this.spec = spec; this.rng = rng; this.adapter = adapter;
    this.getupOn = getup;
    this.dt = 1 / spec.control_freq;
    const names = spec.char.body_names, ids = spec.char.body_ids;
    this.feet = ['right_foot', 'left_foot'].map((n) => ids[names.indexOf(n)]);
    this.footSet = new Set(this.feet);
    this.charBodies = new Set(ids);
    this.torso = ids[names.indexOf('torso')];
    this.geomBody = sim.model.geom_bodyid;
  }

  // A recorded reset state moved rigidly on the flat ground: rotated about z so the character's heading is `yaw` and
  // translated so its root is at `pos` (xy). The policy inputs are heading- and planar-translation invariant and the
  // ball forces isotropic, so the moved state is the same training state. Free joints: positions and world linear
  // velocities rotate, local angular velocities do not; joint angles do not change.
  placeState(state, pos, yaw) {
    const qpos = Float64Array.from(state.qpos), qvel = Float64Array.from(state.qvel);
    const c = this.spec.char, b = this.spec.ball, ra = c.root_qadr;
    const q0 = [qpos[ra + 4], qpos[ra + 5], qpos[ra + 6], qpos[ra + 3]];   // xyzw
    const dy = yaw - calcHeading(q0), cs = Math.cos(dy), sn = Math.sin(dy);
    const r0 = [qpos[ra], qpos[ra + 1]];
    for (const [qa, da] of [[c.root_qadr, c.root_dadr], [b.root_qadr, b.root_dadr]]) {
      const x = qpos[qa] - r0[0], y = qpos[qa + 1] - r0[1];
      qpos[qa] = pos[0] + cs * x - sn * y; qpos[qa + 1] = pos[1] + sn * x + cs * y;
      const w = qpos[qa + 3], qx = qpos[qa + 4], qy = qpos[qa + 5], qz = qpos[qa + 6];   // q' = qz(dy) * q (wxyz)
      const hw = Math.cos(dy / 2), hz = Math.sin(dy / 2);
      qpos[qa + 3] = hw * w - hz * qz; qpos[qa + 4] = hw * qx - hz * qy; qpos[qa + 5] = hw * qy + hz * qx; qpos[qa + 6] = hw * qz + hz * w;
      const vx = qvel[da], vy = qvel[da + 1];
      qvel[da] = cs * vx - sn * vy; qvel[da + 1] = sn * vx + cs * vy;
    }
    const d = state.src_dir || [1, 0, 0];
    return { qpos, qvel, src_dir: [cs * d[0] - sn * d[1], sn * d[0] + cs * d[1], 0] };
  }

  // Rigid move about the BALL: turn the whole state by dyaw about the ball, then put the ball at `ballXY` (penalty mode:
  // the ball on the spot, the clip's strike heading at the goal). Same invariances as placeState.
  placeAboutBall(state, dyaw, ballXY) {
    const qpos = Float64Array.from(state.qpos), qvel = Float64Array.from(state.qvel);
    const c = this.spec.char, b = this.spec.ball, cs = Math.cos(dyaw), sn = Math.sin(dyaw);
    const p0 = [qpos[b.root_qadr], qpos[b.root_qadr + 1]];
    for (const [qa, da] of [[c.root_qadr, c.root_dadr], [b.root_qadr, b.root_dadr]]) {
      const x = qpos[qa] - p0[0], y = qpos[qa + 1] - p0[1];
      qpos[qa] = ballXY[0] + cs * x - sn * y; qpos[qa + 1] = ballXY[1] + sn * x + cs * y;
      const w = qpos[qa + 3], qx = qpos[qa + 4], qy = qpos[qa + 5], qz = qpos[qa + 6], hw = Math.cos(dyaw / 2), hz = Math.sin(dyaw / 2);
      qpos[qa + 3] = hw * w - hz * qz; qpos[qa + 4] = hw * qx - hz * qy; qpos[qa + 5] = hw * qy + hz * qx; qpos[qa + 6] = hw * qz + hz * w;
      const vx = qvel[da], vy = qvel[da + 1];
      qvel[da] = cs * vx - sn * vy; qvel[da + 1] = sn * vx + cs * vy;
    }
    return { qpos, qvel };
  }

  // Free-play start: the offball idle stand (assets/init_states.json 'stand'), student only, holding its heading
  resetStand(state) {
    this.reset(state, 'offball');
    const h = this.sensors().heading;
    this.off = { mode: 'idle', dir: [Math.cos(h), Math.sin(h)], speed: 0, face: [Math.cos(h), Math.sin(h)] };
  }

  // Native shoot episode (penalty mode): the shoot source phase from a shoot-host reset with a launch command
  // {vel: world m/s, foot 0 right | 1 left, technique 0 instep | 1 inside}, exactly as ShootSkillEnv runs it.
  startShot(state, cmd) {
    this.reset(state, 'shoot');
    this.shoot = { vel: [...cmd.vel], foot: cmd.foot, technique: cmd.technique, launched: 0, launchTime: 0, strikeFoot: -1, doneAt: null };
  }

  // state: {qpos, qvel, src_dir}; skill 'dribble' (dribble host reset) or 'stop' (stop host reset: ball rolling in)
  reset(state, skill = 'dribble') {
    this.sim.setState(state.qpos, state.qvel);
    this.skill = skill; this.src = skill; this.phase = 'source'; this.exited = false;
    this.ticks = 0; this.time = 0; this.elapsed = 0;
    this.standHold = 0; this.fallHold = 0; this.lostHold = 0; this.fallenAt = null; this.atSpeed = 0;
    this.request = null; this.events = []; this.failed = false;
    this.off = null; this.getup = skill === 'getup' ? { t: 0, timer: 0, recovered: false } : null; this.lockDir = null;
    const s = this.sensors();
    const h = s.heading;
    const d0 = state.src_dir ? [...state.src_dir] : [Math.cos(h), Math.sin(h), 0];
    this.dribble = { dir: d0, target: [...d0], speed: CFG.dribbleSpeed };
    this._turnSide = 0;
    this.entryDir = [Math.cos(h), Math.sin(h), 0];     // StopSkillAmpEnv._ep_entry_dir: heading of the reset pose
    this.shoot = null; this.respawnAt = null; this.lastExit = null;
    this.stopLatch = { checked: false, trapped: false, entryDir: this.entryDir };
  }

  // The adapter acts only on edges the exported policy maps (policy.json edge_index); other handovers run the student.
  get gate() {
    return this.adapter && this.phase === 'target' && !this.exited && this.fallenAt === null && this.policy.hasEdge(this.src, this.skill);
  }

  // The user's direction is a TARGET. The student turns a 45-90 deg command in ~2 s (85%) but completes only half of
  // the >= 135 deg ones within 3.5 s (test/turn_eval.mjs), so the command sent to the policy stays within
  // CFG.maxSteerOff of the body heading and walks towards the target (guided turn). With the adapter on (just after
  // a handover) the full target is commanded, as the adapter was trained (stop -> dribble reverses in one go).
  setDribbleDir(dir) { const n = Math.hypot(dir[0], dir[1]); if (n > 1e-6) this.dribble.target = [dir[0] / n, dir[1] / n, 0]; }

  _steer(s) {
    if (this.lockDir && this.gate) { this.dribble.dir = [...this.lockDir]; return; }   // trained command while the adapter acts
    this.lockDir = null;
    const t = this.dribble.target;
    if (this.gate || !CFG.maxSteerOff) { this.dribble.dir = [...t]; this._turnSide = 0; return; }
    const ta = Math.atan2(t[1], t[0]);
    let d = Math.atan2(Math.sin(ta - s.heading), Math.cos(ta - s.heading));
    if (Math.abs(d) > 2.4) {   // nearly behind: keep turning the way we started, gait sway must not flip the side
      if (!this._turnSide) this._turnSide = d >= 0 ? 1 : -1;
      d = this._turnSide * Math.abs(d);
    } else this._turnSide = 0;
    const c = s.heading + Math.min(Math.max(d, -CFG.maxSteerOff), CFG.maxSteerOff);
    this.dribble.dir = [Math.cos(c), Math.sin(c), 0];
  }

  // kind: 'shoot' {technique 0|1, foot 0 right|1 left|null auto}, 'stop', 'dribble' {dir, then: a request queued
  // after the handover}, 'offball' (idle, from dribble)
  requestSkill(kind, args = {}) { this.request = { kind, ...args, at: this.time }; }

  // offball command (world): idle = stand facing `face`; run = to the ball at offballRunSpeed, facing it
  _offCmd(s) {
    const o = this.off;
    if (o.mode === 'run') {
      const dx = s.ballPos[0] - s.rootPos[0], dy = s.ballPos[1] - s.rootPos[1], n = Math.max(Math.hypot(dx, dy), 0.01);
      o.dir = [dx / n, dy / n]; o.face = [dx / n, dy / n]; o.speed = CFG.offballRunSpeed;
    }
    return { dir: o.dir, speed: o.speed, face: o.face };
  }

  // speed limit for travel `dir` with facing `face` (offball teacher _steer_envelope_cap: linear in the angle)
  static offballCap(dir, face) {
    const a = Math.abs(Math.atan2(dir[0] * face[1] - dir[1] * face[0], dir[0] * face[0] + dir[1] * face[1])) * 180 / Math.PI;
    const i = Math.min(Math.floor(a / 45), 3), f = (a - 45 * i) / 45;
    return CFG.steerCaps[i] * (1 - f) + CFG.steerCaps[i + 1] * f;
  }

  // User control while off the ball. dir: unit travel direction or null (no key); face: held facing or null (= travel).
  // Starting to move opens the offball SOURCE phase of a later offball -> dribble (student only, as in training; it
  // also ends a dribble -> offball idle adapter, which was trained on the idle command only). No key = stand (idle
  // command: speed 0, facing held). The automatic run (Space, after a getup) keeps control while its adapter acts or a
  // request is queued; 'follow' (after a shot) is not steerable.
  setOffballCmd(dir, speed, face = null) {
    const o = this.off;
    if (this.skill !== 'offball' || !o || o.mode === 'follow') return;
    if (o.mode === 'run' && (this.gate || this.request)) return;
    if (dir) {
      const n = Math.hypot(dir[0], dir[1]), u = [dir[0] / n, dir[1] / n];
      const f = face ? (() => { const m = Math.hypot(face[0], face[1]); return [face[0] / m, face[1] / m]; })() : u;
      if (o.mode !== 'manual') {
        this.src = 'offball'; this.phase = 'source'; this.exited = false; this.elapsed = 0;
        o.mode = 'manual'; this.events.push({ t: this.time, type: 'offball_control' });
      }
      o.dir = u; o.face = f; o.userDir = [u[0], u[1], 0];
      let v = Math.min(speed, Controller.offballCap(u, f) - CFG.offballCapMargin);
      if (face && Math.abs(u[0] * f[0] + u[1] * f[1]) <= Math.SQRT1_2) v = Math.min(v, CFG.offballLateralSpeed);
      o.speed = Math.max(CFG.offballMinSpeed, v);
    } else if (o.mode === 'manual' || (o.mode === 'idle' && face)) {
      const h = this._heading ?? 0, f = face || (o.mode === 'idle' ? o.face : [Math.cos(h), Math.sin(h)]);
      o.mode = 'idle'; o.dir = [...f]; o.face = [...f]; o.speed = 0;
    }
  }

  // offball -> dribble starts with the offball SOURCE phase: run to the ball, student only (edge env offball source)
  _startRun() {
    this.src = 'offball'; this.skill = 'offball'; this.phase = 'source'; this.exited = false; this.elapsed = 0;
    this.off = { mode: 'run' }; this.standHold = 0;
    this.events.push({ t: this.time, type: 'run_to_ball' });
  }

  _startGetup() {
    this.src = 'getup'; this.skill = 'getup'; this.phase = 'source'; this.exited = false; this.elapsed = 0;
    this.getup = { t: 0, timer: 0, recovered: false }; this.request = null; this.shoot = null; this.respawnAt = null;
    this.off = null; this.lockDir = null; this.fallHold = 0; this.standHold = 0;
    this.events.push({ t: this.time, type: 'getup' });
  }

  sensors() {
    const sim = this.sim, d = sim.data, b = sim.bodies('char'), ball = sim.bodies('ball');
    const rp = [b.pos[0], b.pos[1], b.pos[2]];
    const ti = this.spec.char.body_ids.indexOf(this.torso);
    const up = quatRotate([b.rot[4 * ti], b.rot[4 * ti + 1], b.rot[4 * ti + 2], b.rot[4 * ti + 3]], [0, 0, 1])[2];
    let nonfoot = false;
    const g0 = this.spec.ground_geom, con = d.contact;
    for (let k = 0; k < d.ncon; k++) {
      const c = con.get(k);
      if (c.geom1 === g0 || c.geom2 === g0) {
        const body = this.geomBody[c.geom1 === g0 ? c.geom2 : c.geom1];
        if (this.charBodies.has(body) && !this.footSet.has(body)) nonfoot = true;
      }
      c.delete?.();
    }
    con.delete?.();
    const bp = ball.pos, bv = ball.vel;
    const dist = Math.hypot(bp[0] - rp[0], bp[1] - rp[1]);
    const xpos = d.xpos;
    const footDist = this.feet.map((f) => Math.hypot(xpos[3 * f] - bp[0], xpos[3 * f + 1] - bp[1], xpos[3 * f + 2] - bp[2]));
    return {
      b, ball, rootPos: rp, up, nonfoot, heading: calcHeading([b.rot[0], b.rot[1], b.rot[2], b.rot[3]]),
      fallen: nonfoot && (rp[2] < 0.6 || up < 0.55), standing: rp[2] > 0.75 && up > 0.85 && !nonfoot,
      distance: dist, reachable: dist < 2.5 && bp[2] < 1.5, ballPos: [bp[0], bp[1], bp[2]], ballVel: [bv[0], bv[1], bv[2]],
      ballSpeedXY: Math.hypot(bv[0], bv[1]), footDist, minFootDist: Math.min(...footDist),
    };
  }

  _handover(target, s, off = null) {
    this.src = this.skill; this.skill = target; this.phase = 'target'; this.exited = false; this.elapsed = 0;
    this.standHold = 0; this.lostHold = 0;
    if (target === 'shoot') {
      const r = this.request, shot = CFG.shots[r.technique ?? 0], e = shot.elevDeg * Math.PI / 180;
      const dir = this.dribble.dir;
      let foot = r.foot;
      if (foot === null || foot === undefined) {   // auto: the foot on the ball's side of the body
        const inv = [0, 0, Math.sin(-s.heading / 2), Math.cos(-s.heading / 2)];
        const l = quatRotate(inv, [s.ballPos[0] - s.rootPos[0], s.ballPos[1] - s.rootPos[1], 0]);
        foot = l[1] > 0 ? 1 : 0;
      }
      this.shoot = { vel: [dir[0] * shot.speed * Math.cos(e), dir[1] * shot.speed * Math.cos(e), shot.speed * Math.sin(e)],
        foot, technique: r.technique ?? 0, launched: 0, launchTime: 0, strikeFoot: -1, doneAt: null };
    }
    if (target === 'dribble') {
      const from = this.src;
      if (from === 'offball' || from === 'getup') {
        // edge env dribble targets: offball -> heading, getup -> towards the ball; held while the adapter acts
        let d = [Math.cos(s.heading), Math.sin(s.heading), 0];
        if (from === 'getup') {
          const dx = s.ballPos[0] - s.rootPos[0], dy = s.ballPos[1] - s.rootPos[1], n = Math.max(Math.hypot(dx, dy), 0.01);
          d = [dx / n, dy / n, 0];
        }
        this.dribble.dir = [...d]; this.lockDir = d; this._turnSide = 0;
        if (!this.request || !this.request.dir) this.dribble.target = [...d];
        this.atSpeed = 0;
      }
      if (this.request && this.request.dir) this.setDribbleDir(this.request.dir);
    }
    if (target === 'offball') {   // dribble -> offball (idle edge) or getup -> offball (run to the ball)
      const h = s.heading;
      this.off = off || (this.src === 'dribble' ? { mode: 'idle', dir: [Math.cos(h), Math.sin(h)], speed: 0, face: [Math.cos(h), Math.sin(h)] }
        : { mode: 'run' });
    }
    // stop target: the training proxy's latches restart at the handover with entry_dir = the dribble command
    if (target === 'stop') this.stopLatch = { checked: false, trapped: false, entryDir: [...this.dribble.dir] };
    this.events.push({ t: this.time, type: 'handover', from: this.src, to: target, adapter: this.adapter && this.policy.hasEdge(this.src, target) });
    this.request = (this.request && this.request.then) || null;
  }

  _ready(s) {
    // training sources dribble at 1.5 m/s for the 1 s dwell; the demo's idle speed differs, so also require 1 s at 1.5
    if (this.skill === 'dribble') {
      const idleOk = !this.request || this.request.kind !== 'offball' || (s.ballSpeedXY < CFG.idleBallSpeed && s.distance < CFG.idleBallDist);
      return this.elapsed + 1e-7 >= CFG.dwell && this.atSpeed + 1e-7 >= CFG.dwell && s.reachable && s.standing && idleOk;
    }
    if (this.skill === 'offball') {
      const o = this.off;
      if (o.mode !== 'run' && o.mode !== 'manual') return false;
      if (!(s.distance < CFG.offballReach && s.standing && this.elapsed + 1e-7 >= CFG.offballMinS)) return false;
      if (o.mode === 'run') return true;   // the automatic run already faces the ball
      const ba = Math.atan2(s.ballPos[1] - s.rootPos[1], s.ballPos[0] - s.rootPos[0]), ta = Math.atan2(o.dir[1], o.dir[0]);
      const off = (a) => Math.abs(Math.atan2(Math.sin(ba - a), Math.cos(ba - a))) * 180 / Math.PI;
      return off(s.heading) < CFG.offballFaceBallDeg && off(ta) < CFG.offballTowardBallDeg;
    }
    if (this.skill === 'stop') {
      // Training hands over on the trap latch (a check at the foot first). A slow dribble that is then stopped may never
      // produce a check, so the demo also accepts a dead ball at the foot after 1 s of stop.
      const settled = this.elapsed >= 1.0 && s.ballSpeedXY < 0.5 && s.minFootDist < 0.6;
      return (this.trapped() || settled) && this.standHold + 1e-7 >= 0.15 && s.reachable;
    }
    return false;
  }

  // StopSkillAmpEnv._reward_terms trap latch (stop host) / SkillTaskReward stop proxy (stop target)
  trapped() { return this.stopLatch.trapped; }

  _updateStopLatch(s, prevSpeed) {
    const L = this.stopLatch, a = this.spec.aero;
    const excess = Math.max((prevSpeed - s.ballSpeedXY) / this.dt - a.rolling_resistance * 9.81, 0);
    if (s.minFootDist < 0.35 && excess > 5.0) L.checked = true;
    const along = (s.ballPos[0] - s.rootPos[0]) * L.entryDir[0] + (s.ballPos[1] - s.rootPos[1]) * L.entryDir[1];
    if (!L.trapped && L.checked && s.ballSpeedXY < 1.0 && s.minFootDist < 0.45 && along < 0.15) L.trapped = true;
  }

  _placeBallAhead(s, dist = 0.55) {
    const d = this.sim.data, a = this.spec.ball.root_qadr, v = this.spec.ball.root_dadr, r = 0.1127;
    const h = s.heading;
    d.qpos[a] = s.rootPos[0] + dist * Math.cos(h); d.qpos[a + 1] = s.rootPos[1] + dist * Math.sin(h); d.qpos[a + 2] = r;
    d.qpos[a + 3] = 1; d.qpos[a + 4] = 0; d.qpos[a + 5] = 0; d.qpos[a + 6] = 0;
    for (let k = 0; k < 6; k++) d.qvel[v + k] = 0;
    this.mj.mj_forward(this.sim.model, d);
  }

  _backToDribble(s) {
    this.skill = 'dribble'; this.src = 'dribble'; this.phase = 'source'; this.exited = false; this.elapsed = 0;
    this.shoot = null; this.standHold = 0; this.lostHold = 0;
    this.dribble.dir = [Math.cos(s.heading), Math.sin(s.heading), 0]; this.dribble.target = [...this.dribble.dir];
  }

  // One 60 Hz control step. Returns a small info record for the UI / tests.
  async tick() {
    let s = this.sensors();
    if (this.skill === 'getup' && this.getup.recovered) {
      // edge env getup source: recovered (and reachable for a dribble target); a far ball -> offball runs to it
      this._handover(s.reachable && !CFG.getupViaOffball ? 'dribble' : 'offball', s);
    } else if (this.request && this.fallenAt === null) {
      const k = this.request.kind;
      const legal = (this.skill === 'dribble' && (k === 'shoot' || k === 'stop' || k === 'offball')) ||
        (this.skill === 'stop' && k === 'dribble') || (this.skill === 'offball' && k === 'dribble');
      if (!legal) this.request = null;
      else {
        if (this.skill === 'offball' && this.off.mode !== 'run') this._startRun();
        if (this._ready(s)) this._handover(k, s);
      }
    }
    if (this.skill === 'offball' && !this.request && (this.off.mode === 'manual' || (this.off.mode === 'run' && this.phase === 'target'))) {
      // user-steered offball near the ball and facing it, or the getup -> offball run reaching it: dribble takes over
      // (dribble command = the heading while the adapter acts, then the user's direction)
      if (this._ready(s)) { this.request = { kind: 'dribble', dir: this.off.mode === 'manual' ? this.off.userDir : undefined, at: this.time }; this._handover('dribble', s); }
    }
    if (this.skill === 'dribble') this._steer(s);
    this._heading = s.heading;
    const st = { ...s.b, dofPos: this.sim.dofPos(), dofVel: this.sim.dofVel(), ballPos: s.ball.pos, ballVel: s.ball.vel };
    const noBall = this.skill === 'offball' || this.skill === 'getup';   // every chain feeds these no ball block
    const { core, inv } = coreObs(this.spec, st, noBall ? 0 : 1);
    let cmd = null;
    if (this.skill === 'dribble') cmd = this.dribble;
    else if (this.skill === 'offball') cmd = this._offCmd(s);
    else if (this.skill === 'getup') cmd = { recovered: this.getup.recovered, t: this.getup.t };
    else if (this.skill === 'shoot') {
      const sh = this.shoot;
      cmd = { vel: sh.vel, foot: sh.foot, technique: sh.technique, launched: sh.launched,
        phase: Math.min(Math.max(this.time - sh.launchTime, 0) / 1.0, 1) * sh.launched };
    }
    const gate = this.gate;
    const obs = unionObs(core, inv, this.skill, cmd);
    const ctx = context(obs, this.src, this.skill, this.elapsed, this.phase === 'target', gate);
    const out = await this.policy.run(obs, ctx, gate, gate ? this.policy.adapterFor(this.src, this.skill) : 0);
    // exit head: decided on this observation, effective from the next frame (edge env); hard cap maxGateS
    let exitNow = false;
    if (gate) {
      const ok = this.elapsed >= CFG.exitMinTicks * this.dt - 1e-6;
      if ((ok && this.rng() < sigmoid(out.exitLogit)) || this.elapsed + 1e-7 >= CFG.maxGateS) exitNow = true;
    }
    const pd = this.policy.pdTargets(out.mean);
    const force = ballForce(this.spec.aero, s.ball.pos, s.ball.vel, s.ball.ang);
    const oldBv = s.ballVel, oldFd = s.footDist;
    this.sim.step(pd, force);
    if (exitNow) { this.exited = true; this.lastExit = this.time + this.dt; this.events.push({ t: this.time + this.dt, type: 'exit', skill: this.skill }); }
    if (this.skill === 'getup') {   // GetupSkillEnv: standing (root h, torso up, no non-foot contact) for recover_hold_s
      const g = this.getup; g.t += this.dt;
    }
    this.ticks += 1; this.time = this.ticks * this.dt; this.elapsed += this.dt;
    const prevSpeed = Math.hypot(oldBv[0], oldBv[1]);
    s = this.sensors();
    if (this.skill === 'stop') this._updateStopLatch(s, prevSpeed);
    this.standHold = s.standing ? this.standHold + this.dt : 0;
    this.atSpeed = this.skill === 'dribble' && Math.abs(this.dribble.speed - CFG.dribbleSpeed) < 1e-6 ? this.atSpeed + this.dt : 0;
    this.fallHold = s.fallen && this.skill !== 'getup' ? this.fallHold + this.dt : 0;   // no fall clock while getting up
    if (this.skill === 'getup' && !this.getup.recovered) {
      const g = this.getup, up = s.rootPos[2] > CFG.getupRecoverH && s.up > CFG.getupRecoverUp && !s.nonfoot;
      g.timer = up ? g.timer + this.dt : 0;
      if (g.timer + 1e-7 >= CFG.getupHoldS) { g.recovered = true; this.events.push({ t: this.time, type: 'recovered' }); }
      else if (g.t >= CFG.getupMaxS && !this.failed) { this.failed = true; this.events.push({ t: this.time, type: 'getup_failed' }); }
    }
    this.lostHold = s.distance > CFG.lostDist ? this.lostHold + this.dt : 0;
    if (this.skill === 'shoot' && !this.shoot.launched) {   // sti_state.strike_candidate(3, 1.5, 0.5)
      const dv = Math.hypot(s.ballVel[0] - oldBv[0], s.ballVel[1] - oldBv[1]);
      const sp = Math.hypot(...s.ballVel);
      const md = Math.min(s.minFootDist, Math.min(...oldFd));
      if (sp > 3 && dv > 1.5 && md < 0.5) {
        const both = s.footDist.map((x, i) => Math.min(x, oldFd[i]));
        Object.assign(this.shoot, { launched: 1, launchTime: this.time, strikeFoot: both[0] <= both[1] ? 0 : 1, launchVel: s.ballVel });
        this.events.push({ t: this.time, type: 'launch', foot: this.shoot.strikeFoot, speed: sp });
      }
    }
    if (this.fallenAt === null && this.fallHold + 1e-7 >= CFG.fallHoldS) {
      this.events.push({ t: this.time, type: 'fall', skill: this.skill, getup: this.getupOn });
      if (this.getupOn) this._startGetup(); else this.fallenAt = this.time;
    }
    if (this.skill === 'shoot' && this.shoot.launched && this.shoot.doneAt === null &&
        this.time - this.shoot.launchTime + 1e-7 >= CFG.recoveryS && this.standHold + 1e-7 >= 0.15) {
      this.shoot.doneAt = this.time;
      this.events.push({ t: this.time, type: 'shot_done' });
      if (this.getupOn && this.policy.hasEdge('shoot', 'offball')) {
        const d = this.dribble.dir, n = Math.max(Math.hypot(d[0], d[1]), 1e-6), u = [d[0] / n, d[1] / n];
        this.lastShot = { launchTime: this.shoot.launchTime };
        this._handover('offball', s, { mode: 'follow', dir: u, speed: CFG.shotFollowSpeed, face: u });
      } else this.respawnAt = this.time + CFG.shotRespawnS;
    }
    if (this.respawnAt !== null && this.time + 1e-7 >= this.respawnAt && this.fallenAt === null) {
      // shoot -> dribble is no trained edge: the student falls in 35-55% of in-place restarts (test/respawn_eval.mjs),
      // so by default the next attempt starts from a fresh training reset (onRespawn); in-place restart is the fallback
      this.respawnAt = null; this.events.push({ t: this.time, type: 'respawn' });
      if (this.onRespawn) { this.onRespawn(); return { gate, exitLogit: out.exitLogit, skill: this.skill, phase: this.phase, s: this.sensors() }; }
      this._placeBallAhead(s, CFG.respawnDist); this._backToDribble(s);
    } else if (this.skill === 'dribble' && this.lostHold + 1e-7 >= CFG.lostHoldS && this.fallenAt === null) {
      this._placeBallAhead(s); this.lostHold = 0; this.events.push({ t: this.time, type: 'ball_lost' });
    }
    return { gate, exitLogit: out.exitLogit, skill: this.skill, phase: this.phase, s };
  }
}
