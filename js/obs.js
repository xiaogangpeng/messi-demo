// Policy inputs from MuJoCo state: a function-by-function port of tools/webdemo/refobs.py (which is checked
// against the training env). Quaternions are xyzw, as mimickit/util/torch_util.py. Computed in double; the
// env computes in float32, so values agree to ~1e-6 (see webdemo/test/obs_golden.mjs).

export const SKILLS = ['dribble', 'shoot', 'stop', 'pass', 'getup', 'offball', 'header', 'trap'];

function cross(a, b) {
  return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
}

export function quatMul(a, b) {
  const [x1, y1, z1, w1] = a, [x2, y2, z2, w2] = b;
  const ww = (z1 + x1) * (x2 + y2), yy = (w1 - y1) * (w2 + z2), zz = (w1 + y1) * (w2 - z2);
  const xx = ww + yy + zz, qq = 0.5 * (xx + (z1 - x1) * (x2 - y2));
  return [qq - xx + (x1 + w1) * (x2 + w2), qq - yy + (w1 - x1) * (y2 + z2), qq - zz + (z1 + y1) * (w2 - x2),
    qq - ww + (z1 - y1) * (y2 - z2)];
}

export function quatRotate(q, v) {
  const qv = [q[0], q[1], q[2]], w = q[3];
  const t = cross(qv, v).map((x) => 2 * x);
  const c = cross(qv, t);
  return [v[0] + w * t[0] + c[0], v[1] + w * t[1] + c[1], v[2] + w * t[2] + c[2]];
}

function normalize(x, eps = 1e-9) {
  let n = 0; for (const v of x) n += v * v; n = Math.max(Math.sqrt(n), eps);
  return x.map((v) => v / n);
}

function axisAngleToQuat(axis, angle) {
  const th = angle / 2, a = normalize(axis), s = Math.sin(th);
  return normalize([a[0] * s, a[1] * s, a[2] * s, Math.cos(th)]);
}

function expMapToQuat(e) {
  let angle = Math.hypot(e[0], e[1], e[2]);
  let axis = [e[0] / angle, e[1] / angle, e[2] / angle];
  angle = Math.atan2(Math.sin(angle), Math.cos(angle));
  if (!(Math.abs(angle) > 1e-5)) { angle = 0; axis = [0, 0, 1]; }
  return axisAngleToQuat(axis, angle);
}

function tanNorm(q) { return [...quatRotate(q, [1, 0, 0]), ...quatRotate(q, [0, 0, 1])]; }

export function calcHeading(q) { const d = quatRotate(q, [1, 0, 0]); return Math.atan2(d[1], d[0]); }

export function headingQuatInv(q) { return axisAngleToQuat([0, 0, 1], -calcHeading(q)); }

// st: { body_pos, body_rot (xyzw), body_vel, body_ang_vel } as flat Float64Arrays (Sim.bodies('char')),
//     dof_pos, dof_vel (Sim.dofPos/dofVel), ball_pos, ball_vel (3 each)
export function coreObs(spec, st, ballValid = 1) {
  const out = new Float64Array(147);
  const rp = [st.pos[0], st.pos[1], st.pos[2]], rr = [st.rot[0], st.rot[1], st.rot[2], st.rot[3]];
  const inv = headingQuatInv(rr);
  let k = 0;
  out[k++] = rp[2];
  for (const v of tanNorm(quatMul(inv, rr))) out[k++] = v;
  for (const v of quatRotate(inv, [st.vel[0], st.vel[1], st.vel[2]])) out[k++] = v;
  for (const v of quatRotate(inv, [st.ang[0], st.ang[1], st.ang[2]])) out[k++] = v;
  for (const j of spec.joints) {
    const i = j.dof_idx; let q;
    if (j.type === 'SPHERICAL') q = expMapToQuat([st.dofPos[i], st.dofPos[i + 1], st.dofPos[i + 2]]);
    else if (j.type === 'HINGE') q = axisAngleToQuat(j.axis, st.dofPos[i]);
    else q = [0, 0, 0, 1];
    for (const v of tanNorm(q)) out[k++] = v;
  }
  for (let i = 0; i < st.dofVel.length; i++) out[k++] = st.dofVel[i];
  for (const b of spec.key_body_ids) {
    for (const v of quatRotate(inv, [st.pos[3 * b] - rp[0], st.pos[3 * b + 1] - rp[1], st.pos[3 * b + 2] - rp[2]])) out[k++] = v;
  }
  out[k++] = ballValid;
  const bl = quatRotate(inv, [st.ballPos[0] - rp[0], st.ballPos[1] - rp[1], st.ballPos[2] - rp[2]]);
  const bv = quatRotate(inv, [st.ballVel[0], st.ballVel[1], st.ballVel[2]]);
  for (const v of bl) out[k++] = ballValid * v;
  for (const v of bv) out[k++] = ballValid * v;
  if (k !== 147) throw new Error('core obs size ' + k);
  return { core: out, inv };
}

// Native command blocks in the union observation: [width, start] (tools/distillation/distill_eight_layout.py COMMANDS)
export const COMMANDS = { dribble: [3, 147], shoot: [9, 152], stop: [0, 147], pass: [7, 161], getup: [2, 168],
  offball: [5, 147], header: [4, 170], trap: [3, 174] };
export const GETUP_GRACE_S = 3.0;   // getup teacher env_config getup_grace_s

// cmd: dribble {dir:[x,y,z] world, speed}; shoot {vel:[x,y,z] world, foot, technique, launched, phase}; stop null;
//      offball {dir, speed, face} (world; core must be built with ballValid 0: every chain feeds offball no ball block);
//      getup {recovered 0|1, t: seconds since the getup started} (ballValid 0 as well)
export function unionObs(core, inv, skill, cmd) {
  const out = new Float32Array(185);
  out.set(core, 0);
  if (skill === 'dribble') {
    const l = quatRotate(inv, cmd.dir);
    out[147] = l[0]; out[148] = l[1]; out[149] = cmd.speed; out[150] = l[0]; out[151] = l[1];
  } else if (skill === 'shoot') {
    const l = quatRotate(inv, cmd.vel);
    out[152] = l[0]; out[153] = l[1]; out[154] = l[2];
    out[155 + cmd.foot] = 1; out[157 + cmd.technique] = 1; out[159] = cmd.launched; out[160] = cmd.phase;
  } else if (skill === 'offball') {   // OffballTeacherEnv._compute_obs: [travel dir 2, speed, facing dir 2], heading frame
    const l = quatRotate(inv, [cmd.dir[0], cmd.dir[1], 0]), f = quatRotate(inv, [cmd.face[0], cmd.face[1], 0]);
    out[147] = l[0]; out[148] = l[1]; out[149] = cmd.speed; out[150] = f[0]; out[151] = f[1];
  } else if (skill === 'getup') {     // GetupSkillEnv._obs_goal: [recovered, clamp(t / grace, 0, 1)]
    out[168] = cmd.recovered ? 1 : 0; out[169] = Math.min(Math.max(cmd.t / GETUP_GRACE_S, 0), 1);
  }
  out[177 + SKILLS.indexOf(skill)] = 1;
  return out;
}

// eight_skill_shared_env.context (enabled) + the edge env's phase flags 16-18
export function context(obs, src, skill, elapsed, targetPhase, gate) {
  const ctx = new Float32Array(80);
  ctx[SKILLS.indexOf(src)] = 1; ctx[8 + SKILLS.indexOf(skill)] = 1;
  ctx[19] = Math.min(Math.max(elapsed / 5, 0), 1);
  const g = obs.slice(147, 177);
  for (const i of [2, 5, 6, 7, 14, 15, 16, 23, 24, 25]) g[i] = g[i] / 10;
  const [width, lo] = COMMANDS[skill];
  const hi = skill === 'dribble' ? 152 : lo + width;
  for (let i = lo; i < hi; i++) { ctx[20 + i - 147] = g[i - 147]; ctx[50 + i - 147] = 1; }
  ctx[16] = targetPhase ? 0 : 1; ctx[17] = gate ? 1 : 0; ctx[18] = targetPhase ? 1 : 0;
  return ctx;
}

// SoccerSkillEnv._apply_ball_aero: drag, Magnus in flight, rolling resistance on the ground (world force, N)
export function ballForce(aero, pos, vel, w) {
  const r = aero.ball_radius, speed = Math.hypot(vel[0], vel[1], vel[2]), safe = Math.max(speed, 1e-6);
  const moving = speed > aero.min_speed, inAir = pos[2] > r + aero.min_height;
  const q = 0.5 * aero.air_density * Math.PI * r * r * speed * speed;
  const f = [0, 0, 0];
  if (moving) for (let k = 0; k < 3; k++) f[k] -= aero.drag_coef * q * vel[k] / safe;
  if (moving && inAir) {
    const c = cross(w, vel), cn = Math.max(Math.hypot(c[0], c[1], c[2]), 1e-6);
    const cl = Math.min(aero.lift_slope * (r * Math.hypot(w[0], w[1], w[2]) / safe), aero.lift_coef_max);
    for (let k = 0; k < 3; k++) f[k] += cl * q * c[k] / cn;
  }
  if (aero.rolling_resistance > 0 && !inAir && speed > 1e-3) {
    const mag = aero.ball_mass * Math.min(aero.rolling_resistance * 9.81, speed / Math.max(aero.control_dt, 1e-6));
    f[0] -= mag * vel[0] / safe; f[1] -= mag * vel[1] / safe;
  }
  return f;
}
