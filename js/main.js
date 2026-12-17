// Page side: three.js rendering of the MuJoCo bodies, keyboard input, HUD. Physics + policy run in js/worker.js.
import * as THREE from 'three';
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js';
import { RoundedBoxGeometry } from 'three/addons/geometries/RoundedBoxGeometry.js';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { GOAL_X, GOAL_W, GOAL_H, NET_D, COURT_L, COURT_W, X_FAR, X_MID, ARENA, PENALTY_D } from './court.js';

const $ = (id) => document.getElementById(id);
const BUILD = 'v8';   // shown in the HUD: tells which version the browser runs
document.getElementById('build').textContent = BUILD;
const fade = (() => { const d = document.createElement('div'); Object.assign(d.style, { position: 'fixed', inset: 0, background: '#F5F5F7', opacity: 0, pointerEvents: 'none', zIndex: 5 }); document.body.appendChild(d); return d; })();
const canvas = $('view');
const renderer = new THREE.WebGLRenderer({ canvas, antialias: true });
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.VSMShadowMap;   // blurred: the renders' soft sun (--sun_angle 12)
renderer.toneMapping = THREE.NeutralToneMapping; renderer.toneMappingExposure = 1.0;

// ---------------------------------------------------------------- studio look (tools/render_studio/teaser_render.py, v9 teaser)
// #F5F5F7 backdrop, white floor with a faint 1 m grid, dark-grey futsal markings, muted boards with the institutions'
// wordmarks (output/studio/board_art_unis), glossy white character with dark head / hands / shoes, soft light.
const BACKDROP = 0xF5F5F7;
const scene = new THREE.Scene();
scene.background = new THREE.Color(BACKDROP);
scene.fog = new THREE.Fog(BACKDROP, 38, 80);
THREE.Object3D.DEFAULT_UP.set(0, 0, 1);
const camera = new THREE.PerspectiveCamera(30, 1, 1.0, 400);   // near 1 m: the broadcast camera is >= 10 m away
camera.up.set(0, 0, 1);
camera.position.set(-5.5, -15, 6);
const pmrem = new THREE.PMREMGenerator(renderer);
scene.environment = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;   // soft studio reflections on the glossy body
scene.environmentIntensity = 0.45;
scene.add(new THREE.HemisphereLight(0xffffff, 0xe6e6ea, 0.8));
const sun = new THREE.DirectionalLight(0xffffff, 2.3);   // nearly overhead: soft contact shadows under the feet
sun.position.set(-1.5, -2.5, 12); sun.castShadow = true;
sun.shadow.mapSize.set(1024, 1024); sun.shadow.radius = 7; sun.shadow.blurSamples = 16; sun.shadow.bias = -0.0005;
Object.assign(sun.shadow.camera, { left: -5, right: 5, top: 5, bottom: -5, near: 2, far: 30 });
scene.add(sun, sun.target);

// ---------------------------------------------------------------- futsal court (render only; the physics has no walls)
// 40 x 20 m court, 3 x 2 m goals; we attack the goal at +x (GOAL_X). Boards 2 m behind the far touchline and the goal
// lines (teaser_render --wall_off 2 --end_wall_off 2); the camera side stays open, as in the renders.
// (dimensions: js/court.js)
const floor = new THREE.Mesh(new THREE.PlaneGeometry(400, 400), new THREE.MeshStandardMaterial({ color: 0xffffff, roughness: 0.95, metalness: 0 }));
floor.position.set(X_MID, 0, 0); floor.receiveShadow = true; scene.add(floor);
function gridTexture() {   // one 1 m tile; the line straddles the tile edge, so lines land on integer metres
  const n = 512, lw = 6, c = document.createElement('canvas'); c.width = c.height = n;   // 6 px = 1.2 cm (--floor_w 0.012)
  const g = c.getContext('2d'); g.fillStyle = 'rgba(26, 26, 28, 0.25)';               // --floor_color 0.10 at --floor_alpha 0.25
  g.fillRect(0, 0, lw / 2, n); g.fillRect(n - lw / 2, 0, lw / 2, n); g.fillRect(0, 0, n, lw / 2); g.fillRect(0, n - lw / 2, n, lw / 2);
  const t = new THREE.CanvasTexture(c); t.wrapS = t.wrapT = THREE.RepeatWrapping; t.anisotropy = 16; t.colorSpace = THREE.SRGBColorSpace;
  return t;
}
{   // grid inside the arena, and towards the camera beyond the near touchline (no boards there)
  const gx0 = ARENA.x0, gx1 = ARENA.x1, gy0 = -40, gy1 = ARENA.y1, t = gridTexture();
  t.repeat.set(gx1 - gx0, gy1 - gy0);
  const m = new THREE.Mesh(new THREE.PlaneGeometry(gx1 - gx0, gy1 - gy0), new THREE.MeshBasicMaterial({ map: t, transparent: true,
    depthWrite: false, toneMapped: false, polygonOffset: true, polygonOffsetFactor: -1, polygonOffsetUnits: -1 }));
  m.position.set((gx0 + gx1) / 2, (gy0 + gy1) / 2, 0.001); scene.add(m);
}
{   // markings: --line_w 0.08, --line_color 0.35,0.35,0.37 (sRGB), as one flat mesh of quads
  const W = 0.08, pos = [];
  const quad = (p0, p1) => {
    const dx = p1[0] - p0[0], dy = p1[1] - p0[1], L = Math.hypot(dx, dy), qx = -dy / L * W / 2, qy = dx / L * W / 2;
    const v = [[p0[0] - qx, p0[1] - qy], [p1[0] - qx, p1[1] - qy], [p1[0] + qx, p1[1] + qy], [p0[0] + qx, p0[1] + qy]];
    for (const k of [0, 1, 2, 0, 2, 3]) pos.push(v[k][0], v[k][1], 0);
  };
  const arc = (c, R, t0, t1, n = 64) => { for (let i = 0; i < n; i++) { const a0 = t0 + (t1 - t0) * i / n, a1 = t0 + (t1 - t0) * (i + 1) / n;
    quad([c[0] + R * Math.cos(a0), c[1] + R * Math.sin(a0)], [c[0] + R * Math.cos(a1), c[1] + R * Math.sin(a1)]); } };
  const spot = (c, r) => { for (let i = 0; i < 24; i++) { const a0 = i * Math.PI / 12, a1 = (i + 1) * Math.PI / 12;
    pos.push(c[0], c[1], 0, c[0] + r * Math.cos(a0), c[1] + r * Math.sin(a0), 0, c[0] + r * Math.cos(a1), c[1] + r * Math.sin(a1), 0); } };
  const hw = COURT_W / 2;
  quad([X_FAR, -hw], [GOAL_X, -hw]); quad([X_FAR, hw], [GOAL_X, hw]);          // touchlines
  quad([GOAL_X, -hw], [GOAL_X, hw]); quad([X_FAR, -hw], [X_FAR, hw]);          // goal lines
  quad([X_MID, -hw], [X_MID, hw]); arc([X_MID, 0], 3.0, 0, 2 * Math.PI, 120); spot([X_MID, 0], 0.1);   // halfway, centre circle
  for (const [gx, s] of [[GOAL_X, -1], [X_FAR, 1]]) {   // 6 m areas: quarter circles round each post joined by a straight
    const g = GOAL_W / 2;
    arc([gx, g], 6, s < 0 ? Math.PI / 2 : 0, s < 0 ? Math.PI : Math.PI / 2); arc([gx, -g], 6, s < 0 ? Math.PI : 1.5 * Math.PI, s < 0 ? 1.5 * Math.PI : 2 * Math.PI);
    quad([gx + 6 * s, -g], [gx + 6 * s, g]); spot([gx + 6 * s, 0], 0.07); spot([gx + PENALTY_D * s, 0], 0.1);   // 11 m spot (regulation)
  }
  const geo = new THREE.BufferGeometry(); geo.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
  const m = new THREE.Mesh(geo, new THREE.MeshBasicMaterial({ color: new THREE.Color().setRGB(0.35, 0.35, 0.37, THREE.SRGBColorSpace),
    toneMapped: false, side: THREE.DoubleSide, polygonOffset: true, polygonOffsetFactor: -2, polygonOffsetUnits: -2 }));
  m.position.z = 0.0015; scene.add(m);
}
{   // boards: muted institution colours (linear RGB, scripts/rerender_boards_unis.sh) + white wordmarks
  const ART = ['northeastern', 'edinburgh', 'duke', 'illinois'];
  const COL = [[0.578, 0.093, 0.144], [0.087, 0.136, 0.235], [0.072, 0.212, 0.423], [0.098, 0.130, 0.202]];
  const H = 1.0, T = 0.12, SEG = 6.0, GAP = 0.06, PAD = 0.06, loader = new THREE.TextureLoader();
  const boardMats = COL.map((c) => new THREE.MeshStandardMaterial({ color: new THREE.Color().setRGB(...c.map((v) => 0.62 * v)), roughness: 0.55,
    metalness: 0, envMapIntensity: 0.5 }));   // albedo x0.62: under this light the linear colours read brighter than the renders
  const art = ART.map((n) => { const t = loader.load(new URL(`../assets/boards/${n}.png`, import.meta.url).href, (tt) => { tt.userData.ready = true; });
    t.colorSpace = THREE.SRGBColorSpace; t.anisotropy = 8; return t; });
  const aspect = { northeastern: 1699 / 400, edinburgh: 1215 / 400, duke: 829 / 400, illinois: 943 / 400 };
  let k = 0;
  const row = (a, b) => {   // panels along a -> b, facing the field (left of the walking direction)
    const dx = b[0] - a[0], dy = b[1] - a[1], L = Math.hypot(dx, dy), ux = dx / L, uy = dy / L, nx = -uy, ny = ux;
    const npan = Math.max(1, Math.round(L / (SEG + GAP))), pl = L / npan, yaw = Math.atan2(uy, ux);
    for (let i = 0; i < npan; i++, k++) {
      const cx = a[0] + ux * pl * (i + 0.5), cy = a[1] + uy * pl * (i + 0.5);
      const box = new THREE.Mesh(new RoundedBoxGeometry(pl - GAP, T, H, 3, 0.03), boardMats[k % 4]);
      box.position.set(cx, cy, H / 2); box.rotation.z = yaw; box.castShadow = true; box.receiveShadow = true; scene.add(box);
      const fw = pl - GAP - 2 * PAD, fh = H - 2 * PAD, asp = aspect[ART[k % 4]], [w, h] = fw / asp <= fh ? [fw, fw / asp] : [fh * asp, fh];
      const img = new THREE.Mesh(new THREE.PlaneGeometry(w, h), new THREE.MeshStandardMaterial({ map: art[k % 4], transparent: true,
        roughness: 0.4, depthWrite: false }));
      img.position.set(cx + nx * (T / 2 + 0.004), cy + ny * (T / 2 + 0.004), H / 2);
      img.lookAt(cx + nx * 10, cy + ny * 10, H / 2); scene.add(img);   // the plane's +z (its front) faces the field, up = +z
    }
  };
  row([ARENA.x1, ARENA.y1], [ARENA.x0, ARENA.y1]);              // far side, right to left (faces -y, the field)
  row([ARENA.x1, -ARENA.y1 - 6], [ARENA.x1, ARENA.y1]);         // end wall behind our goal (faces -x)
  row([ARENA.x0, ARENA.y1], [ARENA.x0, -ARENA.y1 - 6]);         // far end wall (faces +x)
}
function netTexture(cells) {   // white strands every --cell 0.11 m, transparent between
  const n = 64, c = document.createElement('canvas'); c.width = c.height = n;
  const g = c.getContext('2d'); g.fillStyle = 'rgba(150, 150, 156, 0.9)'; g.fillRect(0, 0, n, 4); g.fillRect(0, 0, 4, n);
  const t = new THREE.CanvasTexture(c); t.wrapS = t.wrapT = THREE.RepeatWrapping; t.repeat.set(...cells); t.anisotropy = 8;
  t.colorSpace = THREE.SRGBColorSpace; return t;
}
function addGoal(gx, dir) {   // dir +1: net behind +x (our goal); posts r 0.04 m, net 1.0 m deep
  const post = new THREE.MeshPhysicalMaterial({ color: 0xffffff, roughness: 0.35, clearcoat: 0.5 }), R = 0.04, D = NET_D, CELL = 0.11;
  for (const y of [-GOAL_W / 2, GOAL_W / 2]) {
    const p = new THREE.Mesh(new THREE.CylinderGeometry(R, R, GOAL_H, 16), post);
    p.rotation.x = Math.PI / 2; p.position.set(gx, y, GOAL_H / 2); p.castShadow = true; scene.add(p);
  }
  const bar = new THREE.Mesh(new THREE.CylinderGeometry(R, R, GOAL_W + 2 * R, 16), post);
  bar.position.set(gx, 0, GOAL_H); bar.castShadow = true; scene.add(bar);
  const nm = (w, h) => new THREE.MeshBasicMaterial({ map: netTexture([w / CELL, h / CELL]), transparent: true, side: THREE.DoubleSide,
    depthWrite: false, toneMapped: false });
  const back = new THREE.Mesh(new THREE.PlaneGeometry(GOAL_W, GOAL_H), nm(GOAL_W, GOAL_H));
  back.position.set(gx + dir * D, 0, GOAL_H / 2); back.lookAt(gx, 0, GOAL_H / 2); scene.add(back);
  const roof = new THREE.Mesh(new THREE.PlaneGeometry(D, GOAL_W), nm(D, GOAL_W)); roof.position.set(gx + dir * D / 2, 0, GOAL_H); scene.add(roof);
  for (const y of [-GOAL_W / 2, GOAL_W / 2]) {
    const side = new THREE.Mesh(new THREE.PlaneGeometry(D, GOAL_H), nm(D, GOAL_H));
    side.rotation.x = Math.PI / 2; side.position.set(gx + dir * D / 2, y, GOAL_H / 2); scene.add(side);
  }
  const frame = new THREE.MeshStandardMaterial({ color: 0xbdbdc2, roughness: 0.5 }), r = 0.012;
  for (const y of [-GOAL_W / 2, GOAL_W / 2]) {   // thin back frame
    const b1 = new THREE.Mesh(new THREE.CylinderGeometry(r, r, GOAL_H, 8), frame); b1.rotation.x = Math.PI / 2; b1.position.set(gx + dir * D, y, GOAL_H / 2); scene.add(b1);
    const b2 = new THREE.Mesh(new THREE.CylinderGeometry(r, r, D, 8), frame); b2.rotation.z = Math.PI / 2; b2.position.set(gx + dir * D / 2, y, GOAL_H); scene.add(b2);
  }
}
// The studio renders' goal (goal.blend -> assets/goal.glb, tools/webdemo/export_goal_glb.py), near-white materials as
// the renders (post 0.97 coat, net 0.92, dark 0.90). Scaled on its MEASURED woodwork, not its bounding box: the mesh is
// metric, its posts' inner edges are at x = +-3.526 m and the crossbar's underside at z = 2.306 m (0.13 m woodwork, post
// centres at y = -0.633), while a wider top-back bar makes the box 9.2 m wide. Box scaling (add_goal's) drew a ~5.8 m
// mouth against the 7.32 m goal check, so wide shots counted as goals. Now the inner mouth is exactly GOAL_W x GOAL_H
// (the check's numbers) with the posts on the goal line. Falls back to addGoal.
const GOAL_MESH = { innerHalfW: 3.526, innerH: 2.306, postY: -0.633 };
new GLTFLoader().load(new URL('../assets/goal.glb', import.meta.url).href, (gl) => {
  const src = gl.scene, M = GOAL_MESH;
  const sx = (GOAL_W / 2) / M.innerHalfW, sz = GOAL_H / M.innerH, sy = 0.5 * (sx + sz);
  const mats = {
    GoalPostWhite: new THREE.MeshPhysicalMaterial({ color: new THREE.Color().setRGB(0.97, 0.97, 0.975), roughness: 0.25, clearcoat: 0.5 }),
    GoalPostGrey: new THREE.MeshStandardMaterial({ color: new THREE.Color().setRGB(0.92, 0.92, 0.93), roughness: 0.5, side: THREE.DoubleSide }),
    GoalPostBlack: new THREE.MeshStandardMaterial({ color: new THREE.Color().setRGB(0.90, 0.90, 0.91), roughness: 0.4 }),
  };
  src.traverse((o) => { if (o.isMesh) { o.castShadow = true; o.receiveShadow = true;
    const m = Array.isArray(o.material) ? o.material : [o.material];
    const r = m.map((mm) => mats[mm.name] || mats.GoalPostWhite); o.material = Array.isArray(o.material) ? r : r[0]; } });
  for (const [gx, dir] of [[GOAL_X, 1], [X_FAR, -1]]) {   // local +y (into the net) -> +x * dir
    const g = new THREE.Group(), inner = src.clone(true);
    inner.scale.set(sx, sy, sz); inner.position.set(0, -M.postY * sy, 0); g.add(inner);   // post centres on the goal line
    g.rotation.z = -dir * Math.PI / 2; g.position.set(gx, 0, 0); scene.add(g);
  }
}, undefined, (e) => { console.warn('goal.glb', e); addGoal(GOAL_X, 1); addGoal(X_FAR, -1); });

// ---------------------------------------------------------------- soft contact shadows (the renders' area-light pools)
// The overhead sun casts only a small footprint; these blobs give the renders' soft pool under the feet and the ball.
const blobMat = (alpha) => {
  const n = 128, c = document.createElement('canvas'); c.width = c.height = n;
  const g = c.getContext('2d'), gr = g.createRadialGradient(n / 2, n / 2, 0, n / 2, n / 2, n / 2);
  gr.addColorStop(0, 'rgba(0,0,0,1)'); gr.addColorStop(0.45, 'rgba(0,0,0,0.55)'); gr.addColorStop(1, 'rgba(0,0,0,0)');
  g.fillStyle = gr; g.fillRect(0, 0, n, n);
  return new THREE.MeshBasicMaterial({ map: new THREE.CanvasTexture(c), transparent: true, opacity: alpha, depthWrite: false, toneMapped: false,
    polygonOffset: true, polygonOffsetFactor: -3, polygonOffsetUnits: -3 });
};
const footBlob = new THREE.Mesh(new THREE.PlaneGeometry(1, 1), blobMat(0.22)); footBlob.position.z = 0.002; scene.add(footBlob);
const ballBlob = new THREE.Mesh(new THREE.PlaneGeometry(1, 1), blobMat(0.35)); ballBlob.position.z = 0.002; scene.add(ballBlob);
let footBodies = [];

// ---------------------------------------------------------------- MuJoCo bodies
const bodyGroups = [];
let ballBody = -1, pelvisBody = 1;
const DARK_PARTS = new Set(['head', 'right_hand', 'left_hand', 'right_foot', 'left_foot']);   // the renders' dark head box, hands, shoes
function buildBodies(G) {
  for (let b = 0; b < G.nbody; b++) { const grp = new THREE.Group(); scene.add(grp); bodyGroups.push(grp); }
  ballBody = G.ballBody;
  const nameOf = {}; G.charIds.forEach((id, i) => { nameOf[id] = G.charNames[i]; });
  footBodies = G.charIds.filter((id) => nameOf[id] === 'right_foot' || nameOf[id] === 'left_foot');
  const white = new THREE.MeshPhysicalMaterial({ color: 0xf4f4f5, roughness: 0.3, clearcoat: 0.8, clearcoatRoughness: 0.15, metalness: 0 });
  const dark = new THREE.MeshPhysicalMaterial({ color: 0x2c2c2f, roughness: 0.45, clearcoat: 0.4, clearcoatRoughness: 0.3, metalness: 0 });
  for (let g = 0; g < G.ngeom; g++) {
    const type = G.type[g], s = [G.size[3 * g], G.size[3 * g + 1], G.size[3 * g + 2]], body = G.body[g];
    if (g === G.groundGeom || type === 0 || body === 0) continue;
    if (body !== ballBody && G.rgba[4 * g + 3] === 0) continue;
    let geo;
    if (type === 2) geo = new THREE.SphereGeometry(s[0], 40, 20);
    else if (type === 3) { geo = new THREE.CapsuleGeometry(s[0], 2 * s[1], 10, 20); geo.rotateX(Math.PI / 2); }
    else if (type === 5) { geo = new THREE.CylinderGeometry(s[0], s[0], 2 * s[1], 24); geo.rotateX(Math.PI / 2); }
    else if (type === 6) geo = new RoundedBoxGeometry(2 * s[0], 2 * s[1], 2 * s[2], 3, Math.min(0.012, 0.3 * Math.min(s[0], s[1], s[2])));
    else if (type === 4) { geo = new THREE.SphereGeometry(1, 24, 12); geo.scale(s[0], s[1], s[2]); }
    else if (type === 7 && G.meshes[G.dataid[g]]) {
      const m = G.meshes[G.dataid[g]]; geo = new THREE.BufferGeometry();
      geo.setAttribute('position', new THREE.BufferAttribute(m.vert, 3)); geo.setIndex(Array.from(m.face)); geo.computeVertexNormals();
    } else continue;
    let mat;
    if (body === ballBody) mat = new THREE.MeshStandardMaterial({ color: 0xffffff, roughness: 0.45 });   // until ball.glb is in
    else mat = DARK_PARTS.has(nameOf[body]) || type === 7 ? dark : white;
    const mesh = new THREE.Mesh(geo, mat);
    mesh.position.set(G.pos[3 * g], G.pos[3 * g + 1], G.pos[3 * g + 2]);
    mesh.quaternion.set(G.quat[4 * g + 1], G.quat[4 * g + 2], G.quat[4 * g + 3], G.quat[4 * g]);
    mesh.castShadow = true; mesh.receiveShadow = body !== ballBody; bodyGroups[body].add(mesh);
    if (body === ballBody) {   // the studio renders' FIFA ball (tools/webdemo/make_web_ball.py: metres, r ~0.113)
      new GLTFLoader().load(new URL('../assets/ball.glb', import.meta.url).href, (gl) => {
        gl.scene.traverse((o) => { if (o.isMesh) { o.castShadow = true; if (o.material.map) o.material.map.anisotropy = 8; } });
        const r = new THREE.Box3().setFromObject(gl.scene).getSize(new THREE.Vector3()).x / 2;
        gl.scene.scale.setScalar(s[0] / r);
        mesh.visible = false; bodyGroups[body].add(gl.scene);
      }, undefined, (e) => console.warn('ball.glb', e));
    }
  }
  // direction arrow on the floor (dribble command / steered offball)
  arrow = new THREE.Mesh(new THREE.ConeGeometry(0.12, 0.35, 3), new THREE.MeshBasicMaterial({ color: 0x1d1d1f, transparent: true, opacity: 0.7, toneMapped: false }));
  arrow.rotation.order = 'ZXY'; scene.add(arrow);
}
let arrow = null;

// ---------------------------------------------------------------- worker
const worker = new Worker(new URL('./worker.js', import.meta.url), { type: 'module' });
// Loading bar: the worker reports milestones and download bytes (loadTarget); the shown value creeps on between reports
// (virtual progress, at most 6 points past the last report and never past 99% before 'ready'), so it never looks stuck.
let loadTarget = 0, loadShown = 0, loadLabel = 'starting', loadDone = false;
const loadTimer = setInterval(() => {
  const cap = loadTarget >= 1 ? 1 : Math.min(loadTarget + 0.06, 0.99);
  loadShown = loadTarget >= 1 ? Math.min(loadShown + 0.08, 1) : loadShown + (cap - loadShown) * (loadShown < loadTarget ? 0.25 : 0.03);
  $('homeBar').firstElementChild.style.width = `${(100 * loadShown).toFixed(1)}%`;
  $('homeStatus').textContent = loadShown >= 0.999 ? 'ready' : `${loadLabel} · ${Math.floor(100 * loadShown)}%`;
  if (loadShown >= 0.999 && !loadDone) { loadDone = true; $('homeBar').classList.add('done'); clearInterval(loadTimer); }
}, 60);
let latest = null, ready = false, adapterOn = true, goalShown = 0, lastBallX = 0, shotArmed = false, netCaught = false;
const logLines = [];
function log(msg) { logLines.unshift(msg); logLines.length = Math.min(logLines.length, 6); $('log').innerHTML = logLines.join('<br>'); }
worker.onmessage = (e) => {
  const m = e.data;
  if (m.type === 'progress') { $('progress').textContent = m.label + '…'; loadLabel = m.label; if (m.frac !== undefined) loadTarget = Math.max(loadTarget, m.frac); }
  else if (m.type === 'error') { $('err').textContent = m.message; console.error(m.message); }
  else if (m.type === 'init') {
    buildBodies(m.geoms); ready = true; $('loading').style.display = 'none';
    $('modeFree').disabled = false; $('modePenalty').disabled = false; loadTarget = 1; loadLabel = 'ready';
    const h = location.hash.slice(1); if (h === 'free' || h === 'penalty') startMode(h);   // direct links: #free, #penalty
  }
  else if (m.type === 'perf') {   // one control step is 16.7 ms of game time; slower devices run the game in slow motion
    $('progress').textContent = `${m.msPerStep.toFixed(1)} ms/step`;
    $('slow').textContent = m.msPerStep > 18 && mode !== 'menu' ? `${Math.round(1000 / 60 / m.msPerStep * 100)}% speed` : '';
  }
  else if (m.type === 'reset') { if (m.reason && m.reason !== 'start') log(`new attempt (${m.reason})`); fade.style.transition = 'none'; fade.style.opacity = 1; requestAnimationFrame(() => { fade.style.transition = 'opacity .45s'; fade.style.opacity = 0; }); shotArmed = false; netCaught = false; lastBallX = 0; }
  else if (m.type === 'state') {
    latest = m;
    for (const ev of m.events) {
      if (ev.type === 'handover') log(`${ev.t.toFixed(1)} s  ${ev.from} → ${ev.to}${ev.adapter ? ', adapter on' : ''}`);
      else if (ev.type === 'exit') log(`${ev.t.toFixed(1)} s  adapter off (exit head)`);
      else if (ev.type === 'launch') {
        log(`${ev.t.toFixed(1)} s  shot ${ev.speed.toFixed(1)} m/s, ${ev.foot ? 'left' : 'right'} foot`); shotArmed = true;
        if (mode === 'penalty') { penShots++; updateScore(); }
      }
      else if (ev.type === 'fall') log(`${ev.t.toFixed(1)} s  fell during ${ev.skill}; ${ev.getup ? 'getting up' : 'resetting'}`);
      else if (ev.type === 'recovered') log(`${ev.t.toFixed(1)} s  back on its feet`);
      else if (ev.type === 'run_to_ball') log(`${ev.t.toFixed(1)} s  running to the ball`);
      else if (ev.type === 'offball_control') log(`${ev.t.toFixed(1)} s  moving off the ball`);
      else if (ev.type === 'getup_failed') log(`${ev.t.toFixed(1)} s  could not get up; resetting`);
      else if (ev.type === 'ball_lost') log(`${ev.t.toFixed(1)} s  ball lost; new ball`);
      else if (ev.type === 'goal' && shotArmed) {
        goalShown = performance.now(); shotArmed = false; log('GOAL!');
        if (mode === 'penalty') { penGoals++; updateScore(); }
      }
    }
  }
};
worker.postMessage({ type: 'init', base: new URL('../', import.meta.url).href, policy: new URLSearchParams(location.search).get('policy') });
window.__demo = { worker, get latest() { return latest; }, get log() { return logLines.slice(); } };   // for automated checks

// ---------------------------------------------------------------- input
const keys = new Set();
const send = (m) => ready && worker.postMessage(m);
addEventListener('keydown', (e) => {
  if (e.target.tagName === 'SELECT') return;
  const k = e.key.toLowerCase();
  if (mode === 'penalty') { if (penaltyKey(e)) e.preventDefault(); return; }
  if (mode !== 'free') return;
  if (k === ' ') { send({ type: 'shoot', technique: Number($('tech').value) }); e.preventDefault(); }
  else if (k === 'c') send({ type: 'stop' });
  else if (k === 'r') send({ type: 'reset' });
  else if (k === 't') toggleAdapter();
  else if (k === '1' || k === '2') $('tech').value = String(Number(k) - 1);
  // track physical keys (e.code): e.key changes case with Shift, so Shift+W down / w up left 'W' stuck and the
  // opposite direction cancelled out for good (user: "one direction it can never turn to")
  keys.add(e.code); if (e.code.startsWith('Arrow')) e.preventDefault();
});
addEventListener('keyup', (e) => keys.delete(e.code));
addEventListener('blur', () => keys.clear());   // key-ups are lost while the page is not focused
function toggleAdapter() { adapterOn = !adapterOn; $('adapterBtn').textContent = adapterOn ? 'on' : 'off'; send({ type: 'adapter', on: adapterOn }); log(`adapter ${adapterOn ? 'enabled' : 'disabled'} (student only)`); }
$('adapterBtn').onclick = toggleAdapter;
// Broadcast camera (FIFA "tele" view): on the near touchline side, high, looking straight across the pitch (+y); it
// never rotates, it only pans with the play (mostly the player, partly the ball). WASD / arrows are screen directions:
// D = right (towards the goal, +x), A = left, W = away from the camera (+y), S = towards it; diagonals combine.
// After a stop, any direction resumes dribbling that way. The wheel zooms.
const CAM = { back: 15.5, height: 6.0, lookAhead: 0.6, lookZ: 1.0, fov: 30 };
const CAM_PORTRAIT = { back: 8.5, height: 10.5 };   // ~51 deg down, 13.5 m away
const PEN = { spot: [GOAL_X - PENALTY_D, 0], back: 3.4, height: 2.2, lookZ: 1.0, fov: 40 };   // penalty: third person behind the shooter
let penCam = null, penAnchor = null;   // ~18 deg down, as the teaser renders (--elev 18 --look_z 1)
let zoom = 1, focus = null;
canvas.tabIndex = 0;
canvas.addEventListener('pointerdown', () => canvas.focus());
canvas.addEventListener('wheel', (e) => { zoom = Math.min(Math.max(zoom * Math.exp(e.deltaY * 0.001), 0.45), 2.2); e.preventDefault(); }, { passive: false });
let lastDir = null, lastLock = false;
// touch: joystick direction (screen: right = +x, up = +y, as WASD), sprint when pushed to the rim, Hold-facing button
const touchIn = { dir: null, sprint: false, lock: false };
setInterval(() => {
  const down = (...ks) => ks.some((x) => keys.has(x));
  const f = (down('KeyW', 'ArrowUp') ? 1 : 0) - (down('KeyS', 'ArrowDown') ? 1 : 0);
  const r = (down('KeyD', 'ArrowRight') ? 1 : 0) - (down('KeyA', 'ArrowLeft') ? 1 : 0);
  const n = Math.hypot(f, r), dir = touchIn.dir || (n ? [r / n, f / n] : null);
  const key = dir ? dir.join() : 'none';
  const lock = keys.has('KeyQ') || touchIn.lock;   // hold Q off the ball: keep the facing (back-pedal / side-step)
  const sprint = keys.has('ShiftLeft') || keys.has('ShiftRight') || (!!touchIn.dir && touchIn.sprint);
  if (key !== lastDir || dir || lock !== lastLock) send({ type: 'input', dir, sprint, lock });
  lastDir = key; lastLock = lock;
}, 50);

// ---------------------------------------------------------------- touch controls (phones, tablets; ?touch=1 forces them)
const TOUCH = matchMedia('(pointer: coarse)').matches || new URLSearchParams(location.search).has('touch');
if (TOUCH) document.body.classList.add('touch');
{
  const stick = $('stick'), knob = $('knob');
  let pid = null;
  const move = (e) => {
    const r = stick.getBoundingClientRect(), R = r.width / 2;
    let dx = (e.clientX - (r.left + R)) / R, dy = (e.clientY - (r.top + R)) / R;
    const m = Math.hypot(dx, dy); if (m > 1) { dx /= m; dy /= m; }
    knob.style.transform = `translate(${dx * R * 0.62}px, ${dy * R * 0.62}px)`;
    const mm = Math.min(m, 1);
    touchIn.dir = mm < 0.18 ? null : [dx / Math.hypot(dx, dy), -dy / Math.hypot(dx, dy)];   // dead zone 18%
    touchIn.sprint = mm > 0.9; knob.classList.toggle('sprint', touchIn.sprint);
  };
  const end = () => { pid = null; touchIn.dir = null; touchIn.sprint = false; knob.style.transform = ''; knob.classList.remove('sprint'); };
  stick.addEventListener('pointerdown', (e) => { pid = e.pointerId; stick.setPointerCapture(pid); move(e); e.preventDefault(); });
  stick.addEventListener('pointermove', (e) => { if (e.pointerId === pid) move(e); });
  stick.addEventListener('pointerup', end); stick.addEventListener('pointercancel', end);
  const press = (id, down, up) => {
    const b = $(id);
    b.addEventListener('pointerdown', (e) => { b.classList.add('down'); down && down(); e.preventDefault(); });
    const off = () => { b.classList.remove('down'); up && up(); };
    b.addEventListener('pointerup', off); b.addEventListener('pointercancel', off); b.addEventListener('pointerleave', off);
  };
  press('tShoot', () => send({ type: 'shoot', technique: Number($('tech').value) }));
  press('tStop', () => send({ type: 'stop' }));
  press('tFace', () => { touchIn.lock = true; $('tFace').classList.add('on'); }, () => { touchIn.lock = false; $('tFace').classList.remove('on'); });
  press('tTech', () => { $('tech').value = String(1 - Number($('tech').value)); $('tTech').textContent = Number($('tech').value) ? 'Inside' : 'Instep'; });
  for (const ev of ['gesturestart', 'dblclick']) document.addEventListener(ev, (e) => e.preventDefault(), { passive: false });   // no page zoom
}

// ---------------------------------------------------------------- modes: home screen, free play, penalty
let mode = 'menu', penShots = 0, penGoals = 0;
function setModeClass(m) { document.body.classList.remove('mode-free', 'mode-penalty', 'mode-menu'); document.body.classList.add('mode-' + m); }
setModeClass('menu');
function lockLandscape() {   // Android Chrome: fullscreen + orientation lock; iOS Safari has neither, the overlay covers it
  if (!TOUCH) return;
  const el = document.documentElement, req = el.requestFullscreen || el.webkitRequestFullscreen;
  const lock = () => screen.orientation && screen.orientation.lock && screen.orientation.lock('landscape').catch(() => {});
  try { const p = req && !document.fullscreenElement ? req.call(el, { navigationUI: 'hide' }) : null; p && p.then ? p.then(lock, lock) : lock(); } catch (e) { lock(); }
}
let held = false;
function checkLandscape() {   // phones in portrait during play: cover the game and hold the sim until rotated
  const block = TOUCH && mode !== 'menu' && innerHeight > innerWidth;
  $('landscape').classList.toggle('on', block);
  if (block !== held) { held = block; send({ type: 'hold', on: block }); }
}
addEventListener('resize', checkLandscape); addEventListener('orientationchange', () => setTimeout(checkLandscape, 200));
function startMode(m) {
  mode = m; $('home').style.display = 'none'; setModeClass(m); lockLandscape(); setTimeout(checkLandscape, 0);
  $('keys').style.display = m === 'free' ? '' : 'none'; $('penalty').style.display = m === 'penalty' ? 'block' : 'none';
  $('note').style.display = m === 'free' ? '' : 'none';
  if (m === 'penalty') { penShots = 0; penGoals = 0; updateScore(); penCam = null; applyTechnique(); }
  send({ type: 'mode', mode: m, foot: penFoot, technique: penTech });
  history.replaceState(null, '', '#' + m);
  logLines.length = 0; $('log').innerHTML = '';
}
$('modeFree').onclick = () => startMode('free');
$('modePenalty').onclick = () => startMode('penalty');
$('menuBtn').onclick = () => { mode = 'menu'; setModeClass('menu'); checkLandscape(); send({ type: 'mode', mode: 'menu' }); $('home').style.display = 'grid'; history.replaceState(null, '', location.pathname + location.search); };

// Penalty command: the shoot skill's trained envelope per technique (shoot teacher launch_technique_ranges):
// instep 22-35 m/s, 0-20 deg up, +-15 deg; inside 16-26 m/s, 0-15 deg, +-20 deg. Direction is the offset from the goal
// centre (the start's strike heading is turned onto it), + = to the shooter's right.
const ENVELOPE = { 0: { speed: [22, 35], elev: [0, 20], az: 15 }, 1: { speed: [16, 26], elev: [0, 15], az: 20 } };
let penFoot = 0, penTech = 0;
const sl = { power: $('penPower'), dir: $('penDir'), elev: $('penElev') };
sl.power.value = 28; sl.dir.value = 0; sl.elev.value = 6;
function applyTechnique() {
  const E = ENVELOPE[penTech];
  const set = (el, lo, hi) => { el.min = lo; el.max = hi; el.value = Math.min(Math.max(Number(el.value), lo), hi); };
  set(sl.power, E.speed[0], E.speed[1]); set(sl.dir, -E.az, E.az); set(sl.elev, E.elev[0], E.elev[1]);
  showValues();
}
function showValues() {
  const d = Number(sl.dir.value);
  $('penPowerV').textContent = `${Number(sl.power.value).toFixed(1)} m/s`;
  $('penDirV').textContent = d === 0 ? 'centre' : `${Math.abs(d).toFixed(1)}° ${d > 0 ? 'right' : 'left'}`;
  $('penElevV').textContent = `${Number(sl.elev.value).toFixed(1)}°`;
  updateAim();
}
for (const el of Object.values(sl)) el.addEventListener('input', showValues);
function seg(id, onPick) {
  const box = $(id);
  box.addEventListener('click', (e) => { const b = e.target.closest('button'); if (!b) return; onPick(Number(b.dataset.v)); });
  return (v) => { for (const b of box.querySelectorAll('button')) b.classList.toggle('on', Number(b.dataset.v) === v); };
}
const showFoot = seg('penFoot', (v) => setFoot(v)), showTech = seg('penTech', (v) => setTech(v));
function setFoot(v) { penFoot = v; showFoot(v); send({ type: 'penalty_setup', foot: penFoot, technique: penTech }); }
function setTech(v) { penTech = v; showTech(v); applyTechnique(); send({ type: 'penalty_setup', foot: penFoot, technique: penTech }); }
function penaltyShoot() {
  if (!latest || !latest.aiming) return;
  send({ type: 'penalty_shoot', speed: Number(sl.power.value), azDeg: Number(sl.dir.value), elDeg: Number(sl.elev.value) });
}
$('penShoot').onclick = penaltyShoot;
function updateScore() { $('penScore').textContent = `${penGoals} / ${penShots}`; }
function penaltyKey(e) {
  const nudge = (el, d) => { el.value = Math.min(Math.max(Number(el.value) + d, Number(el.min)), Number(el.max)); showValues(); };
  if (e.key === ' ') penaltyShoot();
  else if (e.key === 'ArrowLeft') nudge(sl.dir, -0.5);
  else if (e.key === 'ArrowRight') nudge(sl.dir, 0.5);
  else if (e.key === 'ArrowUp') nudge(sl.elev, 0.5);
  else if (e.key === 'ArrowDown') nudge(sl.elev, -0.5);
  else if (e.key === ']') nudge(sl.power, 0.5);
  else if (e.key === '[') nudge(sl.power, -0.5);
  else if (e.key === 'f' || e.key === 'F') setFoot(1 - penFoot);
  else if (e.key === '1' || e.key === '2') setTech(Number(e.key) - 1);
  else if (e.key === 'r' || e.key === 'R') send({ type: 'reset' });
  else if (e.key === 't' || e.key === 'T') toggleAdapter();
  else return false;
  return true;
}
// Aim preview: the commanded launch flown with gravity and the sim's drag (no spin: the command has none), from the
// ball on the spot to the goal plane; beads along the arc, a ring where it crosses the goal line (black: on target).
const aimGroup = new THREE.Group(); scene.add(aimGroup);
const beadMat = new THREE.MeshBasicMaterial({ color: 0x1d1d1f, transparent: true, opacity: 0.75, toneMapped: false });
const beads = Array.from({ length: 40 }, () => { const b = new THREE.Mesh(new THREE.SphereGeometry(0.03, 10, 6), beadMat); aimGroup.add(b); return b; });
const ringMat = new THREE.MeshBasicMaterial({ color: 0x1d1d1f, toneMapped: false, side: THREE.DoubleSide });
const ring = new THREE.Mesh(new THREE.RingGeometry(0.13, 0.19, 40), ringMat); ring.rotation.y = Math.PI / 2; aimGroup.add(ring);
function updateAim() {
  const v0 = Number(sl.power.value), az = -Number(sl.dir.value) * Math.PI / 180, el = Number(sl.elev.value) * Math.PI / 180;
  const k = 0.5 * 1.2 * Math.PI * 0.11 * 0.11 * 0.25 / 0.45;   // spec.aero: air density 1.2, r 0.11, drag 0.25, mass 0.45
  let p = [PEN.spot[0], PEN.spot[1], 0.1127], v = [v0 * Math.cos(el) * Math.cos(az), v0 * Math.cos(el) * Math.sin(az), v0 * Math.sin(el)];
  const dt = 1 / 240, pts = [p.slice()];
  for (let i = 0; i < 480 && p[0] < GOAL_X; i++) {
    const sp = Math.hypot(...v);
    v = [v[0] - k * sp * v[0] * dt, v[1] - k * sp * v[1] * dt, v[2] - (9.81 + k * sp * v[2]) * dt];
    p = [p[0] + v[0] * dt, p[1] + v[1] * dt, Math.max(p[2] + v[2] * dt, 0.1127)];
    pts.push(p.slice());
  }
  const L = pts.length - 1;
  beads.forEach((b, i) => { const q = pts[Math.round(L * (i + 1) / (beads.length + 1))]; b.position.set(q[0], q[1], q[2]); });
  const end = pts[L], on = Math.abs(end[1]) < GOAL_W / 2 - 0.11 && end[2] < GOAL_H - 0.11;
  ring.position.set(GOAL_X, end[1], end[2]); ringMat.color.set(on ? 0x1d1d1f : 0x9a9aa0); beadMat.color.set(on ? 0x1d1d1f : 0x9a9aa0);
}
applyTechnique();
// Tap (or click) the goal to aim: the ray from the camera meets the goal plane x = GOAL_X at (y, z); direction = the
// azimuth to y from the spot, height = the elevation whose drag + gravity flight (updateAim's integrator) crosses at z
// (bisection), both clamped to the technique's envelope.
function flightZAt(v0, az, el) {
  const k = 0.5 * 1.2 * Math.PI * 0.11 * 0.11 * 0.25 / 0.45;
  let p = [PEN.spot[0], PEN.spot[1], 0.1127], v = [v0 * Math.cos(el) * Math.cos(az), v0 * Math.cos(el) * Math.sin(az), v0 * Math.sin(el)];
  for (let i = 0; i < 480 && p[0] < GOAL_X; i++) {
    const sp = Math.hypot(...v), dt = 1 / 240;
    v = [v[0] - k * sp * v[0] * dt, v[1] - k * sp * v[1] * dt, v[2] - (9.81 + k * sp * v[2]) * dt];
    p = [p[0] + v[0] * dt, p[1] + v[1] * dt, p[2] + v[2] * dt];
  }
  return p[2];
}
canvas.addEventListener('pointerdown', (e) => {
  if (mode !== 'penalty' || !latest || !latest.aiming) return;
  const r = canvas.getBoundingClientRect(), ndc = new THREE.Vector2((e.clientX - r.left) / r.width * 2 - 1, -((e.clientY - r.top) / r.height * 2 - 1));
  const ray = new THREE.Raycaster(); ray.setFromCamera(ndc, camera);
  const d = ray.ray.direction, o = ray.ray.origin; if (d.x <= 1e-6) return;
  const t = (GOAL_X - o.x) / d.x, y = o.y + t * d.y, z = o.z + t * d.z;
  if (Math.abs(y) > GOAL_W / 2 + 1.5 || z < -0.3 || z > GOAL_H + 1.2) return;   // not near the goal
  const E = ENVELOPE[penTech], dist = GOAL_X - PEN.spot[0];
  const azDeg = Math.min(Math.max(-Math.atan2(y - PEN.spot[1], dist) * 180 / Math.PI, -E.az), E.az);
  const v0 = Number(sl.power.value), az = -azDeg * Math.PI / 180;
  let lo = E.elev[0], hi = E.elev[1];
  const zt = Math.max(z, 0.12);
  if (flightZAt(v0, az, hi * Math.PI / 180) < zt) lo = hi; else if (flightZAt(v0, az, lo * Math.PI / 180) > zt) hi = lo;
  for (let i = 0; i < 24 && hi - lo > 0.05; i++) { const m = 0.5 * (lo + hi); if (flightZAt(v0, az, m * Math.PI / 180) < zt) lo = m; else hi = m; }
  sl.dir.value = Math.round(azDeg * 2) / 2; sl.elev.value = Math.round(0.5 * (lo + hi) * 2) / 2; showValues();
});

// ---------------------------------------------------------------- render loop
const goalEl = $('goal');
let lastFrame = performance.now(), lastSheet = -1;
function frame() {
  requestAnimationFrame(frame);
  // clamp 0.5 s (was 0.1): at low frame rates (headless SwiftShader: ~1 fps) the camera fell metres behind the player
  const now = performance.now(), fdt = Math.min((now - lastFrame) / 1000, 0.5); lastFrame = now;
  const ease = (rate) => 1 - Math.exp(-rate * fdt);   // frame-rate independent smoothing
  const w = innerWidth, h = innerHeight;
  if (canvas.width !== Math.floor(w * renderer.getPixelRatio()) || canvas.height !== Math.floor(h * renderer.getPixelRatio())) {
    renderer.setSize(w, h, false); camera.aspect = w / h; camera.updateProjectionMatrix(); lastSheet = -1;
  }
  {   // touch penalty: the control sheet covers the bottom; render the scene into the area above it (view offset)
    const S = TOUCH && mode === 'penalty' ? Math.round($('penalty').getBoundingClientRect().height + 8) : 0;
    if (S !== lastSheet) {
      lastSheet = S;
      if (S > 0 && S < h * 0.8) { camera.aspect = w / (h + S); camera.setViewOffset(w, h + S, 0, S, w, h); }
      else { camera.aspect = w / h; camera.clearViewOffset(); }
      camera.updateProjectionMatrix();
    }
  }
  if (latest && bodyGroups.length) {
    const { xpos, xquat } = latest;
    for (let b = 1; b < bodyGroups.length; b++) {
      bodyGroups[b].position.set(xpos[3 * b], xpos[3 * b + 1], xpos[3 * b + 2]);
      bodyGroups[b].quaternion.set(xquat[4 * b + 1], xquat[4 * b + 2], xquat[4 * b + 3], xquat[4 * b]);
    }
    {   // render only (the physics has no goal or walls): a ball that went in stays in the net; nothing passes the boards
      const bp = bodyGroups[ballBody].position, R = 0.113, IN = 0.06 + R;
      if (!netCaught && lastBallX < GOAL_X && bp.x >= GOAL_X && Math.abs(bp.y) < GOAL_W / 2 - R && bp.z < GOAL_H - R) netCaught = true;
      if (netCaught) { bp.x = Math.min(bp.x, GOAL_X + NET_D - 0.15); bp.y = Math.max(Math.min(bp.y, GOAL_W / 2 - R), -GOAL_W / 2 + R); bp.z = Math.min(bp.z, GOAL_H - R); }
      bp.x = Math.min(Math.max(bp.x, ARENA.x0 + IN), ARENA.x1 - IN); bp.y = Math.min(bp.y, ARENA.y1 - IN);
    }
    const p = new THREE.Vector3(xpos[3 * pelvisBody], xpos[3 * pelvisBody + 1], 0.9);
    if (footBodies.length === 2) {   // pool between the feet, stretched with their spread; fades as they lift
      const [a, b] = footBodies, fx = (xpos[3 * a] + xpos[3 * b]) / 2, fy = (xpos[3 * a + 1] + xpos[3 * b + 1]) / 2;
      const dx = xpos[3 * a] - xpos[3 * b], dy = xpos[3 * a + 1] - xpos[3 * b + 1], spread = Math.hypot(dx, dy);
      const lift = Math.min(xpos[3 * a + 2], xpos[3 * b + 2]);
      footBlob.position.set(fx, fy, 0.002); footBlob.rotation.z = Math.atan2(dy, dx);
      footBlob.scale.set(0.75 + spread, 0.6, 1); footBlob.material.opacity = 0.24 * Math.exp(-Math.max(lift - 0.05, 0) / 0.25);
    }
    {
      const bz = Math.max(bodyGroups[ballBody].position.z - 0.113, 0), bp = bodyGroups[ballBody].position;
      ballBlob.position.set(bp.x, bp.y, 0.002); ballBlob.scale.setScalar(0.34 * (1 + 0.8 * bz));
      ballBlob.material.opacity = 0.38 * Math.exp(-bz / 0.6);
    }
    const bx0 = xpos[3 * ballBody], by0 = xpos[3 * ballBody + 1];
    let ox = bx0 - p.x, oy = by0 - p.y; const od = Math.hypot(ox, oy), cap = 8;
    if (od > cap) { ox *= cap / od; oy *= cap / od; }
    const want = window.__camFocus ? new THREE.Vector3(window.__camFocus[0], window.__camFocus[1], 0)   // look-dev / screenshots only
      : new THREE.Vector3(p.x + 0.35 * ox, p.y + 0.35 * oy, 0);
    if (!focus || focus.distanceTo(want) > 6) focus = want.clone(); else focus.lerp(want, ease(3));   // > 6 m only on a reset: snap
    if (mode === 'penalty') {   // third person behind the shooter's run-up start, looking at the goal; held during the kick
      // touch: a bit further back and pitched down, so ball and shooter sit above the control sheet
      const back = TOUCH ? PEN.back + 0.8 : PEN.back, lookZ = TOUCH ? PEN.lookZ - 0.6 : PEN.lookZ;
      if (latest.aiming || !penAnchor) penAnchor = [Math.min(p.x, PEN.spot[0]) - back * zoom, 0.55 * p.y];
      const cp = new THREE.Vector3(penAnchor[0], penAnchor[1], PEN.height * zoom);
      penCam = penCam && penCam.distanceTo(cp) < 3 ? penCam.lerp(cp, ease(4)) : cp.clone();
      camera.position.copy(penCam); camera.lookAt(GOAL_X + 0.3, 0.15 * penAnchor[1], lookZ);
    } else {
      // portrait screens: a higher, steeper view (~45 deg) so the court fills the tall frame instead of the sky
      const pt = Math.min(Math.max((1.1 - w / h) / 0.6, 0), 1);   // 0 landscape .. 1 portrait (aspect <= 0.5)
      const back = CAM.back + pt * (CAM_PORTRAIT.back - CAM.back), height = CAM.height + pt * (CAM_PORTRAIT.height - CAM.height);
      camera.position.set(focus.x, focus.y - back * zoom, height * zoom);
      camera.lookAt(focus.x, focus.y + CAM.lookAhead + pt * 1.5, CAM.lookZ);
    }
    {   // vertical fov from the mode, widened so the HORIZONTAL fov never drops below hMin (portrait phones)
      const portrait = camera.aspect < 0.8, base = mode === 'penalty' ? PEN.fov : CAM.fov, hMin = mode === 'penalty' ? 52 : portrait ? 34 : 40;
      const need = 2 * Math.atan(Math.tan(hMin * Math.PI / 360) / camera.aspect) * 180 / Math.PI;
      const fov = Math.min(Math.max(base, need), 80);
      if (Math.abs(camera.fov - fov) > 0.01) { camera.fov = fov; camera.updateProjectionMatrix(); }
    }
    aimGroup.visible = mode === 'penalty' && !!latest.aiming;
    sun.position.set(p.x - 1.5, p.y - 2.5, 12); sun.target.position.set(p.x, p.y, 0);   // nearly overhead: contact shadows
    if (arrow) {
      const d = latest.dir; arrow.position.set(p.x + 0.9 * d[0], p.y + 0.9 * d[1], 0.02);
      arrow.rotation.set(0, 0, Math.atan2(d[1], d[0]) - Math.PI / 2);
      arrow.visible = latest.skill === 'dribble' || latest.offMode === 'manual';
    }
    const sub = latest.skill === 'offball' ? ({ run: ' (to the ball)', follow: ' (after the shot)', manual: ' (moving)' }[latest.offMode] || ' (idle)') +
      (latest.faceLocked ? ' · facing held' : '') : '';
    $('skill').textContent = latest.skill + sub + (latest.fallen ? ' (fell)' : '');
    $('idleHint').style.display = latest.eight ? '' : 'none';
    $('pending').textContent = latest.request ? `→ ${latest.request} queued` : '';
    $('gate').classList.toggle('on', latest.gate);
    $('gateText').textContent = latest.gate ? 'active (LoRA on)' : (latest.adapter ? 'idle' : 'disabled');
    // goal: the ball crosses the goal line between the posts, under the bar
    const bx = xpos[3 * ballBody], by = xpos[3 * ballBody + 1], bz = xpos[3 * ballBody + 2];
    // goal: detected in the worker at the sim rate ('goal' event); the frames can skip the crossing at low frame rates
    lastBallX = bx;
    goalEl.style.opacity = performance.now() - goalShown < 1800 ? 1 : 0;
  }
  renderer.render(scene, camera);
}
frame();
