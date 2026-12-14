import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';

const ACTION_NAMES = ['E','NE','N','NW','W','SW','S','SE','SCAN','ALT+','ALT-','REPORT'];
const ALT_NAMES = ['LOW', 'MID', 'HIGH'];
const ALT_Y = [2.6, 5.8, 10.5];
const SCALE = 0.1; // 1000m -> 100 world units

// ---- Scene / Renderer / Camera ----
const container = document.getElementById('viewport');
const renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: 'high-performance' });
renderer.setSize(window.innerWidth, window.innerHeight);
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 1.15;
container.appendChild(renderer.domElement);

const scene = new THREE.Scene();
scene.background = new THREE.Color(0x071120);
scene.fog = new THREE.FogExp2(0x071120, 0.0045);

const camera = new THREE.PerspectiveCamera(50, window.innerWidth / window.innerHeight, 0.5, 500);
camera.position.set(50, 72, 132);

const controls = new OrbitControls(camera, renderer.domElement);
controls.target.set(50, 0, 50);
controls.enableDamping = true;
controls.maxPolarAngle = Math.PI * 0.48;
controls.minDistance = 14;
controls.maxDistance = 220;

// Lights
const hemi = new THREE.HemisphereLight(0xbbe6ff, 0x1e293b, 0.9);
scene.add(hemi);
const sun = new THREE.DirectionalLight(0xfff4d6, 1.4);
sun.position.set(80, 120, 40);
scene.add(sun);

// World groups
const worldGroup = new THREE.Group();
scene.add(worldGroup);

// Explored coverage CanvasTexture (100x100)
const covCanvas = document.createElement('canvas');
covCanvas.width = 100; covCanvas.height = 100;
const covCtx = covCanvas.getContext('2d');
const covTex = new THREE.CanvasTexture(covCanvas);
covTex.magFilter = THREE.NearestFilter;
covTex.minFilter = THREE.LinearFilter;

let oceanMesh = null;
let oceanBasePos = null;
let covOverlay = null;
let windParticles = null;
let windVec = [0, 0];

// ---- Quadcopter Drone Mesh ----
const droneGroup = new THREE.Group();
const bodyMat = new THREE.MeshStandardMaterial({ color: 0xf8fafc, metalness: 0.4, roughness: 0.3 });
const armMat = new THREE.MeshStandardMaterial({ color: 0x334155, metalness: 0.6, roughness: 0.4 });
const body = new THREE.Mesh(new THREE.BoxGeometry(1.4, 0.45, 1.8), bodyMat);
droneGroup.add(body);
const led = new THREE.Mesh(
  new THREE.SphereGeometry(0.24, 10, 10),
  new THREE.MeshBasicMaterial({ color: 0x38bdf8 })
);
led.position.set(0, 0.25, -0.8);
droneGroup.add(led);

const rotors = [];
const armOffsets = [[-1.3, 0.2, -1.3], [1.3, 0.2, -1.3], [-1.3, 0.2, 1.3], [1.3, 0.2, 1.3]];
for (const [ax, ay, az] of armOffsets) {
  const arm = new THREE.Mesh(new THREE.BoxGeometry(0.18, 0.12, 2.0), armMat);
  arm.position.set(ax * 0.5, 0.05, az * 0.5);
  arm.rotation.y = Math.atan2(ax, az);
  droneGroup.add(arm);
  const rotor = new THREE.Mesh(
    new THREE.CylinderGeometry(0.75, 0.75, 0.05, 14),
    new THREE.MeshBasicMaterial({ color: 0x38bdf8, transparent: true, opacity: 0.55 })
  );
  rotor.position.set(ax, ay + 0.15, az);
  droneGroup.add(rotor);
  rotors.push(rotor);
}
scene.add(droneGroup);

// Sensor scan cone + ground ring
const coneMat = new THREE.MeshBasicMaterial({ color: 0x38bdf8, transparent: true, opacity: 0.15, side: THREE.DoubleSide, depthWrite: false });
const scanCone = new THREE.Mesh(new THREE.ConeGeometry(1, 1, 28, 1, true), coneMat);
scene.add(scanCone);

const ringMat = new THREE.MeshBasicMaterial({ color: 0x38bdf8, transparent: true, opacity: 0.7, side: THREE.DoubleSide });
const scanRing = new THREE.Mesh(new THREE.RingGeometry(0.92, 1.0, 36), ringMat);
scanRing.rotation.x = -Math.PI / 2;
scanRing.position.y = 0.25;
scene.add(scanRing);

// Survivor / Person Marker + drift wake
const personGroup = new THREE.Group();
const personMesh = new THREE.Mesh(
  new THREE.CylinderGeometry(0.65, 0.65, 1.6, 14),
  new THREE.MeshStandardMaterial({ color: 0xff5a1f, emissive: 0xff3b00, emissiveIntensity: 0.65 })
);
personMesh.position.y = 0.8;
personGroup.add(personMesh);
const beaconRing = new THREE.Mesh(
  new THREE.RingGeometry(1.1, 1.6, 24),
  new THREE.MeshBasicMaterial({ color: 0xff6b2b, transparent: true, opacity: 0.85, side: THREE.DoubleSide })
);
beaconRing.rotation.x = -Math.PI / 2;
beaconRing.position.y = 0.3;
personGroup.add(beaconRing);
scene.add(personGroup);

// Candidate Lock Reticle
const candReticle = new THREE.Mesh(
  new THREE.RingGeometry(2.0, 2.7, 28),
  new THREE.MeshBasicMaterial({ color: 0xfacc15, transparent: true, opacity: 0.9, side: THREE.DoubleSide })
);
candReticle.rotation.x = -Math.PI / 2;
candReticle.position.y = 0.35;
candReticle.visible = false;
scene.add(candReticle);

// Distractors (birds / sun-glint sparkles)
const distractorMeshes = [];
function ensureDistractors(n, isOffshore) {
  while (distractorMeshes.length > 0) scene.remove(distractorMeshes.pop());
  for (let i = 0; i < n; i++) {
    const geom = isOffshore ? new THREE.OctahedronGeometry(0.85) : new THREE.ConeGeometry(0.6, 1.6, 4);
    const mat = new THREE.MeshBasicMaterial({ color: isOffshore ? 0xfef08a : 0xef4444 });
    const m = new THREE.Mesh(geom, mat);
    scene.add(m);
    distractorMeshes.push(m);
  }
}

// Flight trails (AI path, person drift wake, baseline ghost path)
let aiTrailLine = null, personTrailLine = null, ghostTrailLine = null;
let aiPoints = [], personPoints = [];

function updateLine(ref, pts, color, opacity = 0.9) {
  if (ref) scene.remove(ref);
  if (pts.length < 2) return null;
  const geom = new THREE.BufferGeometry().setFromPoints(pts);
  const mat = new THREE.LineBasicMaterial({ color, transparent: true, opacity });
  const line = new THREE.Line(geom, mat);
  scene.add(line);
  return line;
}

// ---- Build Biome World ----
function buildWorld(initData) {
  while (worldGroup.children.length > 0) worldGroup.remove(worldGroup.children[0]);
  oceanMesh = null; oceanBasePos = null;
  const isOffshore = initData.mode === 'offshore';
  const H = initData.grid_h;
  const size = initData.world_m * SCALE; // 100

  scene.background = new THREE.Color(isOffshore ? 0x051428 : 0x0a1410);
  scene.fog = new THREE.FogExp2(isOffshore ? 0x051428 : 0x0a1410, 0.0038);

  // Terrain / Ocean base plane
  if (isOffshore) {
    const geom = new THREE.PlaneGeometry(size, size, 48, 48);
    geom.rotateX(-Math.PI / 2);
    const mat = new THREE.MeshStandardMaterial({
      color: 0x0b4f7c, roughness: 0.25, metalness: 0.35, flatShading: true
    });
    oceanMesh = new THREE.Mesh(geom, mat);
    oceanMesh.position.set(size / 2, 0, size / 2);
    oceanBasePos = geom.attributes.position.array.slice();
    worldGroup.add(oceanMesh);
  } else {
    const geom = new THREE.PlaneGeometry(size, size, 1, 1);
    geom.rotateX(-Math.PI / 2);
    const mat = new THREE.MeshStandardMaterial({ color: 0x1b3320, roughness: 0.95 });
    const ground = new THREE.Mesh(geom, mat);
    ground.position.set(size / 2, 0, size / 2);
    worldGroup.add(ground);
  }

  // Border grid + Home base pad (0, 0)
  const grid = new THREE.GridHelper(size, 10, 0x38bdf8, 0x1e293b);
  grid.position.set(size / 2, 0.08, size / 2);
  grid.material.opacity = 0.28; grid.material.transparent = true;
  worldGroup.add(grid);

  const homePad = new THREE.Mesh(
    new THREE.CylinderGeometry(1.8, 1.8, 0.25, 16),
    new THREE.MeshBasicMaterial({ color: 0x22c55e })
  );
  homePad.position.set(1.5, 0.15, 1.5);
  worldGroup.add(homePad);

  // Static Canopy / Glint + Swamp / Rough-Wave CanvasTexture
  const envCanvas = document.createElement('canvas');
  envCanvas.width = H; envCanvas.height = H;
  const ectx = envCanvas.getContext('2d');
  const canopy = initData.canopy;
  const swamp = initData.swamp;
  const treeCoords = [];

  for (let y = 0; y < H; y++) {
    for (let x = 0; x < H; x++) {
      const c = canopy[y][x];
      const sw = swamp[y][x];
      if (isOffshore) {
        if (sw) {
          ectx.fillStyle = 'rgba(226, 232, 240, 0.42)'; // rough whitecap spray
          ectx.fillRect(x, y, 1, 1);
        } else if (c > 0.45) {
          const a = Math.min(0.6, (c - 0.4) * 0.9);
          ectx.fillStyle = `rgba(253, 224, 71, ${a.toFixed(2)})`; // sun glint
          ectx.fillRect(x, y, 1, 1);
        }
      } else {
        if (sw) {
          ectx.fillStyle = 'rgba(71, 85, 36, 0.78)'; // swamp
          ectx.fillRect(x, y, 1, 1);
        } else if (c > 0.3) {
          const a = Math.min(0.65, c * 0.7);
          ectx.fillStyle = `rgba(22, 101, 52, ${a.toFixed(2)})`;
          ectx.fillRect(x, y, 1, 1);
          if (c > 0.55 && ((x * 7 + y * 13) % 4 === 0)) treeCoords.push([x + 0.5, y + 0.5, c]);
        }
      }
    }
  }
  const envTex = new THREE.CanvasTexture(envCanvas);
  const envPlane = new THREE.Mesh(
    new THREE.PlaneGeometry(size, size),
    new THREE.MeshBasicMaterial({ map: envTex, transparent: true, depthWrite: false })
  );
  envPlane.rotation.x = -Math.PI / 2;
  envPlane.position.set(size / 2, 0.14, size / 2);
  worldGroup.add(envPlane);

  // Instanced 3D trees for Terra mode
  if (!isOffshore && treeCoords.length > 0) {
    const tGeom = new THREE.ConeGeometry(0.65, 2.2, 6);
    const tMat = new THREE.MeshStandardMaterial({ color: 0x15803d, roughness: 0.9 });
    const inst = new THREE.InstancedMesh(tGeom, tMat, treeCoords.length);
    const dummy = new THREE.Object3D();
    treeCoords.forEach(([tx, ty, c], idx) => {
      const hScale = 0.7 + c * 0.9;
      dummy.position.set(tx, 1.1 * hScale, ty);
      dummy.scale.set(1, hScale, 1);
      dummy.updateMatrix();
      inst.setMatrixAt(idx, dummy.matrix);
    });
    worldGroup.add(inst);
  }

  // Explored overlay reset
  covCanvas.width = H; covCanvas.height = H;
  covCtx.clearRect(0, 0, H, H);
  covTex.needsUpdate = true;
  covOverlay = new THREE.Mesh(
    new THREE.PlaneGeometry(size, size),
    new THREE.MeshBasicMaterial({ map: covTex, transparent: true, opacity: 0.55, depthWrite: false })
  );
  covOverlay.rotation.x = -Math.PI / 2;
  covOverlay.position.set(size / 2, 0.19, size / 2);
  worldGroup.add(covOverlay);

  // Wind particles
  windVec = initData.wind;
  const pCount = 260;
  const pPos = new Float32Array(pCount * 3);
  for (let i = 0; i < pCount; i++) {
    pPos[i * 3] = Math.random() * size;
    pPos[i * 3 + 1] = 2 + Math.random() * 14;
    pPos[i * 3 + 2] = Math.random() * size;
  }
  const pGeom = new THREE.BufferGeometry();
  pGeom.setAttribute('position', new THREE.BufferAttribute(pPos, 3));
  windParticles = new THREE.Points(
    pGeom,
    new THREE.PointsMaterial({ color: 0xbae6fd, size: 0.45, transparent: true, opacity: 0.55 })
  );
  worldGroup.add(windParticles);
}

// ---- Simulation State & Smooth Interpolation ----
let currentMode = 'offshore';
let isPlaying = false;
let stepTimer = null;
let camMode = 'orbit';
let targetDrone = new THREE.Vector3(0, ALT_Y[1], 0);
let curDrone = new THREE.Vector3(0, ALT_Y[1], 0);
let targetRadius = 4.5;
let curRadius = 4.5;
let pulseTimer = 0;

// Build logit cells once
const logitsBox = document.getElementById('logits-box');
ACTION_NAMES.forEach((name, idx) => {
  const div = document.createElement('div');
  div.className = 'l-cell';
  div.id = `lc-${idx}`;
  div.innerHTML = `<div>${name}</div><div class="l-bar"><div id="lb-${idx}" style="width:0%"></div></div>`;
  logitsBox.appendChild(div);
});

function applyState(st, isReset = false) {
  const d = st.drone;
  const nx = d.x * SCALE, ny = ALT_Y[d.alt], nz = d.y * SCALE;
  targetDrone.set(nx, ny, nz);
  targetRadius = d.radius * SCALE;
  if (isReset) {
    curDrone.copy(targetDrone);
    curRadius = targetRadius;
    aiPoints = [curDrone.clone()];
    personPoints = [new THREE.Vector3(st.person.x * SCALE, 0.45, st.person.y * SCALE)];
    if (aiTrailLine) { scene.remove(aiTrailLine); aiTrailLine = null; }
    if (personTrailLine) { scene.remove(personTrailLine); personTrailLine = null; }
  } else {
    aiPoints.push(targetDrone.clone());
    aiTrailLine = updateLine(aiTrailLine, aiPoints, 0x38bdf8, 0.95);
    personPoints.push(new THREE.Vector3(st.person.x * SCALE, 0.45, st.person.y * SCALE));
    if (currentMode === 'offshore') {
      personTrailLine = updateLine(personTrailLine, personPoints, 0xff6b2b, 0.75);
    }
  }

  // Paint newly explored cells
  if (st.explored_patch && st.explored_patch.length > 0) {
    covCtx.fillStyle = currentMode === 'offshore' ? 'rgba(56, 189, 248, 0.52)' : 'rgba(56, 189, 248, 0.48)';
    for (const [gx, gy] of st.explored_patch) covCtx.fillRect(gx, gy, 1, 1);
    covTex.needsUpdate = true;
  }

  // Survivor
  personGroup.position.set(st.person.x * SCALE, 0, st.person.y * SCALE);
  personGroup.visible = document.getElementById('chk-reveal').checked || st.metrics.done;

  // Candidate lock
  candReticle.visible = st.candidate.has;
  if (st.candidate.has) candReticle.position.set(st.candidate.x * SCALE, 0.35, st.candidate.y * SCALE);

  // Distractors
  if (distractorMeshes.length !== st.distractors.length) ensureDistractors(st.distractors.length, currentMode === 'offshore');
  st.distractors.forEach(([bx, by], i) => {
    distractorMeshes[i].position.set(bx * SCALE, currentMode === 'offshore' ? 0.6 : 4.2, by * SCALE);
  });

  // Action pulse
  if (st.action === 8) { coneMat.color.setHex(0x22d3ee); pulseTimer = 1.0; }
  else if (st.action === 11) { coneMat.color.setHex(st.metrics.succ ? 0x22c55e : 0xef4444); pulseTimer = 1.2; }
  else { coneMat.color.setHex(0x38bdf8); }

  // HUD
  document.getElementById('st-step').textContent = st.step;
  document.getElementById('st-act').textContent = st.action_name;
  document.getElementById('st-alt').textContent = `${ALT_NAMES[d.alt]} / ${d.radius}m`;
  document.getElementById('st-cov').textContent = `${(st.metrics.cover_pct * 100).toFixed(1)}%`;
  document.getElementById('st-ms').textContent = `${st.infer_ms.toFixed(2)} ms`;

  const bp = Math.max(0, Math.min(100, st.metrics.battery_pct * 100));
  document.getElementById('st-bat').textContent = `${bp.toFixed(0)}% (${st.metrics.battery}s)`;
  document.getElementById('bar-bat').style.width = `${bp}%`;
  const rthPct = Math.min(95, (st.metrics.rth_needed_s / 1400.0) * 100);
  document.getElementById('bar-rth').style.left = `${rthPct}%`;

  // Logit bars
  const logits = st.logits || [];
  const minL = Math.min(...logits, 0), maxL = Math.max(...logits, 1e-4);
  const span = Math.max(1e-4, maxL - minL);
  logits.forEach((v, idx) => {
    const cell = document.getElementById(`lc-${idx}`);
    const bar = document.getElementById(`lb-${idx}`);
    cell.classList.toggle('top', idx === st.action);
    bar.style.width = `${Math.round(((v - minL) / span) * 100)}%`;
  });

  // Status banner
  const ban = document.getElementById('status-banner');
  ban.classList.remove('ok', 'bad');
  if (st.metrics.done) {
    stopPlay();
    if (st.metrics.succ) {
      ban.textContent = `KURTARILDI! (${st.step} adım, %${bp.toFixed(0)} pil)`;
      ban.classList.add('ok');
    } else {
      ban.textContent = `BAŞARISIZ (${st.step} adım, yanlış: ${st.metrics.wrong})`;
      ban.classList.add('bad');
    }
  } else if (st.candidate.has) {
    ban.textContent = `HEDEF KİLİDİ AKTİF! (Yanlış: ${st.metrics.wrong})`;
  } else {
    ban.textContent = `ARAMA SÜRÜYOR · Yanlış: ${st.metrics.wrong} · Tehlike: ${st.metrics.hazard}`;
  }
}

// ---- API Calls ----
async function doReset() {
  stopPlay();
  if (ghostTrailLine) { scene.remove(ghostTrailLine); ghostTrailLine = null; }
  document.getElementById('compare-card').style.display = 'none';
  const mode = document.getElementById('sel-mode').value;
  const policy = document.getElementById('sel-policy').value;
  const seed = parseInt(document.getElementById('inp-seed').value || '42', 10);
  currentMode = mode;
  const r = await fetch('/api/reset', {
    method: 'POST', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ mode, policy, seed, cells: 100 })
  });
  const data = await r.json();
  buildWorld(data);
  const wSpd = Math.hypot(data.wind[0], data.wind[1]);
  document.getElementById('st-wind').textContent = `${wSpd.toFixed(1)} m/s`;
  document.getElementById('badge-chip').textContent = policy.startsWith('tflite') ? 'LIVE INT8' : policy.toUpperCase();
  applyState(data.state, true);
}

async function doStep(manualAction = null) {
  const r = await fetch('/api/step', {
    method: 'POST', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ action: manualAction })
  });
  const st = await r.json();
  applyState(st, false);
}

async function doCompare() {
  const mode = document.getElementById('sel-mode').value;
  const policy = document.getElementById('sel-policy').value;
  const seed = parseInt(document.getElementById('inp-seed').value || '42', 10);
  const r = await fetch('/api/compare', {
    method: 'POST', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ mode, policy, seed, cells: 100 })
  });
  const c = await r.json();
  const card = document.getElementById('compare-card');
  card.style.display = 'block';
  card.innerHTML =
    `<b>Tohum #${c.seed} (${c.mode.toUpperCase()}) Kıyaslama:</b><br>` +
    `🧠 <b>Flâneur Int8:</b> ${c.ai.succ ? '✅ BULDU' : '❌ KAÇIRDI'} · <b>${c.ai.steps} adım</b> · Pil %${(c.ai.battery_pct*100).toFixed(0)} · Yanlış ${c.ai.wrong}<br>` +
    `📏 <b>LawnMowerHigh (turuncu iz):</b> ${c.baseline.succ ? '✅ BULDU' : '❌ KAÇIRDI'} · <b>${c.baseline.steps} adım</b> · Pil %${(c.baseline.battery_pct*100).toFixed(0)} · Yanlış ${c.baseline.wrong}`;
  const gPts = c.baseline.path.map(([x, y, a]) => new THREE.Vector3(x * SCALE, ALT_Y[a] + 0.3, y * SCALE));
  ghostTrailLine = updateLine(ghostTrailLine, gPts, 0xf59e0b, 0.55);
}

function startPlay() {
  if (isPlaying) return;
  isPlaying = true;
  document.getElementById('btn-play').textContent = '⏸ Duraklat';
  const tick = async () => {
    if (!isPlaying) return;
    await doStep();
    if (isPlaying) stepTimer = setTimeout(tick, parseInt(document.getElementById('sel-speed').value, 10));
  };
  tick();
}
function stopPlay() {
  isPlaying = false;
  clearTimeout(stepTimer);
  document.getElementById('btn-play').textContent = '▶ Başlat';
}

// ---- UI Events ----
document.getElementById('btn-reset').onclick = doReset;
document.getElementById('btn-compare').onclick = doCompare;
document.getElementById('btn-play').onclick = () => (isPlaying ? stopPlay() : startPlay());
document.getElementById('btn-step').onclick = () => doStep();
document.getElementById('chk-reveal').onchange = () => {
  personGroup.visible = document.getElementById('chk-reveal').checked;
};
document.getElementById('sel-mode').onchange = () => {
  const m = document.getElementById('sel-mode').value;
  document.getElementById('sel-policy').value = m === 'offshore' ? 'tflite_offshore' : 'tflite_land';
  doReset();
};

for (const id of ['cam-orbit', 'cam-chase', 'cam-top']) {
  document.getElementById(id).onclick = () => {
    camMode = id.replace('cam-', '');
    for (const o of ['cam-orbit', 'cam-chase', 'cam-top']) document.getElementById(o).classList.remove('active');
    document.getElementById(id).classList.add('active');
    if (camMode === 'top') { camera.position.set(50, 145, 50.1); controls.target.set(50, 0, 50); }
    else if (camMode === 'orbit') { camera.position.set(50, 72, 132); controls.target.set(50, 0, 50); }
  };
}

// Keyboard manual flight controls
window.addEventListener('keydown', (e) => {
  if (e.target.tagName === 'INPUT' || e.target.tagName === 'SELECT') return;
  const k = e.key.toLowerCase();
  const map = { d: 0, w: 6, a: 4, s: 2, ' ': 8, e: 9, q: 10, r: 11 };
  if (k in map) { e.preventDefault(); doStep(map[k]); }
});

window.addEventListener('resize', () => {
  camera.aspect = window.innerWidth / window.innerHeight;
  camera.updateProjectionMatrix();
  renderer.setSize(window.innerWidth, window.innerHeight);
});

// ---- 60 FPS Render Loop ----
const clock = new THREE.Clock();
function animate() {
  requestAnimationFrame(animate);
  const dt = Math.min(0.05, clock.getDelta());
  const t = clock.elapsedTime;

  // Smooth drone interpolation + pitch/roll banking
  const prev = curDrone.clone();
  curDrone.lerp(targetDrone, Math.min(1, dt * 10));
  const vel = curDrone.clone().sub(prev);
  droneGroup.position.copy(curDrone);
  droneGroup.rotation.z = THREE.MathUtils.clamp(-vel.x * 1.4, -0.35, 0.35);
  droneGroup.rotation.x = THREE.MathUtils.clamp(vel.z * 1.4, -0.35, 0.35);
  rotors.forEach((r, i) => { r.rotation.y += dt * (i % 2 ? 28 : -28); });

  // Scan cone + ring
  curRadius += (targetRadius - curRadius) * Math.min(1, dt * 10);
  scanCone.position.set(curDrone.x, curDrone.y / 2, curDrone.z);
  scanCone.scale.set(curRadius, curDrone.y, curRadius);
  scanRing.position.set(curDrone.x, 0.25, curDrone.z);
  scanRing.scale.set(curRadius, curRadius, 1);
  if (pulseTimer > 0) {
    pulseTimer = Math.max(0, pulseTimer - dt * 2.5);
    coneMat.opacity = 0.15 + pulseTimer * 0.25;
  } else {
    coneMat.opacity = 0.15;
  }

  // Animated ocean waves
  if (oceanMesh && oceanBasePos) {
    const pos = oceanMesh.geometry.attributes.position.array;
    for (let i = 0; i < pos.length; i += 3) {
      const bx = oceanBasePos[i], bz = oceanBasePos[i + 2];
      pos[i + 1] = Math.sin(bx * 0.25 + t * 2.1) * 0.22 + Math.cos(bz * 0.22 + t * 1.7) * 0.18;
    }
    oceanMesh.geometry.attributes.position.needsUpdate = true;
  }

  // Wind particles drift
  if (windParticles) {
    const p = windParticles.geometry.attributes.position.array;
    const wx = windVec[0] * 1.8, wz = windVec[1] * 1.8;
    for (let i = 0; i < p.length; i += 3) {
      p[i] = (p[i] + wx * dt + 100) % 100;
      p[i + 2] = (p[i + 2] + wz * dt + 100) % 100;
    }
    windParticles.geometry.attributes.position.needsUpdate = true;
  }

  // Survivor beacon pulse
  const bScale = 1.0 + Math.sin(t * 5) * 0.22;
  beaconRing.scale.set(bScale, bScale, 1);
  if (candReticle.visible) candReticle.rotation.z = t * 1.8;

  // Camera follow
  if (camMode === 'chase') {
    const desired = new THREE.Vector3(curDrone.x - 16, curDrone.y + 16, curDrone.z + 22);
    camera.position.lerp(desired, Math.min(1, dt * 4));
    controls.target.lerp(curDrone, Math.min(1, dt * 6));
  }
  controls.update();
  renderer.render(scene, camera);
}

doReset();
animate();
