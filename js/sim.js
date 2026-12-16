// One control step of the MuJoCo-fine-tuned policies' physics, in the browser.
//
// A line-by-line port of mimickit/engines/mujoco_batch.cpp (the C stepper the policies were fine-tuned
// with) for a single MjData: per substep the explicit PD (relative-rotation error for ball joints,
// clamp on the drive torque, exp-map limit penalty), mj_step, rigid velocity damping; then the
// kinematics refresh. Golden test: webdemo/test/sim_golden.mjs against tools/webdemo/refsim.py.

function quatMul(a, b, r) {
  r[0] = a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3];
  r[1] = a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2];
  r[2] = a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1];
  r[3] = a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0];
}

// torch_util.quat_to_exp_map convention (wxyz in): w >= 0, angle in [0, pi]
export function quatToExpMap(qi, o, e, eo = 0) {
  const s = qi[o] < 0 ? -1 : 1;
  const w = s * qi[o], x = s * qi[o + 1], y = s * qi[o + 2], z = s * qi[o + 3];
  const len = Math.sqrt(x * x + y * y + z * z);
  const angle = 2 * Math.atan2(len, w);
  if (len > 1e-5) {
    const f = angle / (len > 1e-9 ? len : 1e-9);
    e[eo] = x * f; e[eo + 1] = y * f; e[eo + 2] = z * f;
  } else {
    e[eo] = 2 * x; e[eo + 1] = 2 * y; e[eo + 2] = 2 * z;
  }
}

function expMapToQuat(e, o, q) {
  const angle = Math.sqrt(e[o] * e[o] + e[o + 1] * e[o + 1] + e[o + 2] * e[o + 2]);
  const half = 0.5 * angle;
  const s = angle > 1e-9 ? Math.sin(half) / angle : 0.5;
  q[0] = Math.cos(half); q[1] = e[o] * s; q[2] = e[o + 1] * s; q[3] = e[o + 2] * s;
  const n = Math.sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
  for (let k = 0; k < 4; k++) q[k] /= n;
}

function so3RightJacInv(e, J) {
  const th = Math.sqrt(e[0] * e[0] + e[1] * e[1] + e[2] * e[2]);
  const K = [0, -e[2], e[1], e[2], 0, -e[0], -e[1], e[0], 0];
  const safe = th > 1e-6 ? th : 1e-6;
  const c2 = th > 1e-4 ? 1 / (safe * safe) - (1 + Math.cos(safe)) / (2 * safe * Math.sin(safe)) : 1 / 12;
  for (let r = 0; r < 3; r++)
    for (let c = 0; c < 3; c++) {
      let kk = 0;
      for (let j = 0; j < 3; j++) kk += K[r * 3 + j] * K[j * 3 + c];
      J[r * 3 + c] = (r === c ? 1 : 0) + 0.5 * K[r * 3 + c] + c2 * kk;
    }
}

const clip = (x, lim) => (x > lim ? lim : x < -lim ? -lim : x);

export class Sim {
  constructor(mj, model, spec) {
    this.mj = mj; this.model = model; this.spec = spec;
    this.data = new mj.MjData(model);
    this.cmd = new Float64Array(spec.num_dofs);
    const B = spec.ball_drives, H = spec.hinge_drives, R = spec.rigid_damping;
    this.B = B; this.H = H; this.R = R;
    this.nB = B.qadr.length; this.nH = H.qadr.length; this.nR = R.dadr.length;
    this._tq = new Float64Array(4); this._cinv = new Float64Array(4); this._rel = new Float64Array(4);
    this._err = new Float64Array(3); this._extra = new Float64Array(3); this._e = new Float64Array(3);
    this._J = new Float64Array(9); this._edot = new Float64Array(3); this._f = new Float64Array(3);
  }

  setState(qpos, qvel) {
    const d = this.data;
    d.qpos.set(qpos); d.qvel.set(qvel);
    d.qacc_warmstart.fill(0);
    this.mj.mj_forward(this.model, d);
  }

  // action: the clipped float32 PD targets (one per common dof), as env._cmd
  // ballForce: world force on the ball held over the whole control step (obs.js ballForce), or null
  step(action, ballForce = null) {
    const { mj, model: m, data: d, spec, B, H, R } = this;
    const tgt = this.cmd;
    for (let i = 0; i < tgt.length; i++) tgt[i] = action[i];
    const xfrc = d.xfrc_applied, bb = 6 * spec.ball.body_id;
    if (ballForce) { xfrc[bb] = ballForce[0]; xfrc[bb + 1] = ballForce[1]; xfrc[bb + 2] = ballForce[2]; }
    const qpos = d.qpos, qvel = d.qvel, qfrc = d.qfrc_applied;
    const tq = this._tq, cinv = this._cinv, rel = this._rel, err = this._err, extra = this._extra;
    const e = this._e, J = this._J, edot = this._edot, f = this._f;
    const dt = spec.sim_dt;
    for (let s = 0; s < spec.sim_substeps; s++) {
      qfrc.fill(0);
      for (let b = 0; b < this.nB; b++) {
        const qa = B.qadr[b], da = B.dadr[b];
        cinv[0] = qpos[qa]; cinv[1] = -qpos[qa + 1]; cinv[2] = -qpos[qa + 2]; cinv[3] = -qpos[qa + 3];
        expMapToQuat(tgt, B.cidx[b], tq);
        quatMul(cinv, tq, rel);
        quatToExpMap(rel, 0, err);
        for (let k = 0; k < 3; k++) {
          extra[k] = clip(B.kp[3 * b + k] * err[k] - B.kd[3 * b + k] * qvel[da + k], B.lim[3 * b + k]);
        }
        if (B.k_lim > 0) {
          quatToExpMap(qpos, qa, e);
          so3RightJacInv(e, J);
          for (let r = 0; r < 3; r++) edot[r] = J[r * 3] * qvel[da] + J[r * 3 + 1] * qvel[da + 1] + J[r * 3 + 2] * qvel[da + 2];
          for (let k = 0; k < 3; k++) {
            const hi = B.hi[3 * b + k], lo = B.lo[3 * b + k];
            const over = (e[k] - hi > 0 ? e[k] - hi : 0) - (lo - e[k] > 0 ? lo - e[k] : 0);
            f[k] = over !== 0 ? -B.k_lim * over - B.d_lim * edot[k] : 0;
          }
          for (let k = 0; k < 3; k++) extra[k] += J[k] * f[0] + J[3 + k] * f[1] + J[6 + k] * f[2];
        }
        for (let k = 0; k < 3; k++) qfrc[da + k] += extra[k];
      }
      for (let h = 0; h < this.nH; h++) {
        const q = qpos[H.qadr[h]], w = qvel[H.dadr[h]];
        qfrc[H.dadr[h]] += clip(H.kp[h] * (tgt[H.cidx[h]] - q) - H.kd[h] * w, H.lim[h]);
      }
      mj.mj_step(m, d);
      for (let r = 0; r < this.nR; r++) {
        const a = R.dadr[r];
        if (R.lin[r] > 0) { const g = 1 / (1 + R.lin[r] * dt); for (let k = 0; k < 3; k++) qvel[a + k] *= g; }
        if (R.ang[r] > 0) { const g = 1 / (1 + R.ang[r] * dt); for (let k = 3; k < 6; k++) qvel[a + k] *= g; }
      }
    }
    mj.mj_kinematics(m, d);
    mj.mj_comPos(m, d);
    mj.mj_comVel(m, d);
    if (ballForce) xfrc.fill(0);
  }

  // MujocoEngine._pull_states conventions: rot xyzw, linear velocity at the body origin
  bodies(which = 'char') {
    const d = this.data, o = this.spec[which];
    const ids = which === 'char' ? o.body_ids : [o.body_id];
    const n = ids.length, xpos = d.xpos, xquat = d.xquat, cvel = d.cvel, scom = d.subtree_com;
    const pos = new Float64Array(3 * n), rot = new Float64Array(4 * n), vel = new Float64Array(3 * n), ang = new Float64Array(3 * n);
    for (let i = 0; i < n; i++) {
      const b = ids[i], sr = o.subtree_root[i];
      for (let k = 0; k < 3; k++) pos[3 * i + k] = xpos[3 * b + k];
      rot[4 * i] = xquat[4 * b + 1]; rot[4 * i + 1] = xquat[4 * b + 2]; rot[4 * i + 2] = xquat[4 * b + 3]; rot[4 * i + 3] = xquat[4 * b];
      const wx = cvel[6 * b], wy = cvel[6 * b + 1], wz = cvel[6 * b + 2];
      const rx = xpos[3 * b] - scom[3 * sr], ry = xpos[3 * b + 1] - scom[3 * sr + 1], rz = xpos[3 * b + 2] - scom[3 * sr + 2];
      vel[3 * i] = cvel[6 * b + 3] + (wy * rz - wz * ry);
      vel[3 * i + 1] = cvel[6 * b + 4] + (wz * rx - wx * rz);
      vel[3 * i + 2] = cvel[6 * b + 5] + (wx * ry - wy * rx);
      ang[3 * i] = wx; ang[3 * i + 1] = wy; ang[3 * i + 2] = wz;
    }
    return { pos, rot, vel, ang };
  }

  dofPos() {
    const c = this.spec.char, out = new Float64Array(this.spec.num_dofs), qpos = this.data.qpos;
    for (let j = 0; j < c.ball_qidx.length; j++) quatToExpMap(qpos, c.ball_qidx[j][0], out, c.ball_cidx[j][0]);
    for (let j = 0; j < c.hinge_cidx.length; j++) out[c.hinge_cidx[j]] = qpos[c.hinge_qidx[j]];
    return out;
  }

  dofVel() {
    const c = this.spec.char, out = new Float64Array(this.spec.num_dofs), qvel = this.data.qvel;
    for (let j = 0; j < c.dof_didx.length; j++) out[j] = qvel[c.dof_didx[j]];
    return out;
  }
}
