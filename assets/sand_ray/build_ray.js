// ---- helpers -------------------------------------------------------------
const clamp = (x,a,b)=>Math.max(a,Math.min(b,x));
const lerp = (a,b,t)=>a+(b-a)*t;
const smooth = (a,b,x)=>{const t=clamp((x-a)/(b-a),0,1);return t*t*(3-2*t);};
const V3 = (x,y,z)=>new Vector([x,y,z]);
const OUT = '/home/human/ai/games/dune-1/assets/sand_ray';

// ---- clean start ---------------------------------------------------------
for (const ob of Array.from(D.objects)) D.objects.remove(ob, {do_unlink:true});
for (const me of Array.from(D.meshes)) if (me.users === 0) D.meshes.remove(me);

// ---- materials -----------------------------------------------------------
function principled(name, col, rough=0.72, spec=0.25) {
  const m = D.materials.new(name);
  m.use_nodes = true;
  const nt = m.node_tree;
  const b = nt.nodes.get('Principled BSDF');
  b.inputs.get('Base Color').default_value = [col[0], col[1], col[2], 1];
  b.inputs.get('Roughness').default_value = rough;
  b.inputs.get('Specular IOR Level').default_value = spec;
  return m;
}
function noiseMat(name, cDark, cMid, cLight, scale=0.9, rough=0.74, bump=0.22) {
  const m = principled(name, cMid, rough, 0.28);
  const nt = m.node_tree, b = nt.nodes.get('Principled BSDF');
  const tc = nt.nodes.new('ShaderNodeTexCoord');
  const mp = nt.nodes.new('ShaderNodeMapping');
  mp.inputs.get('Scale').default_value = [0.85, 0.38, 0.85];
  nt.links.new(tc.outputs.get('Object'), mp.inputs.get('Vector'));
  const n = nt.nodes.new('ShaderNodeTexNoise');
  n.inputs.get('Scale').default_value = scale;
  n.inputs.get('Detail').default_value = 5.0;
  n.inputs.get('Roughness').default_value = 0.62;
  nt.links.new(mp.outputs.get('Vector'), n.inputs.get('Vector'));
  const r = nt.nodes.new('ShaderNodeValToRGB');
  r.color_ramp.elements[0].position = 0.34;
  r.color_ramp.elements[0].color = [cDark[0], cDark[1], cDark[2], 1];
  r.color_ramp.elements[1].position = 0.72;
  r.color_ramp.elements[1].color = [cLight[0], cLight[1], cLight[2], 1];
  const mid = r.color_ramp.elements.new(0.52);
  mid.color = [cMid[0], cMid[1], cMid[2], 1];
  nt.links.new(n.outputs.get('Fac'), r.inputs.get('Fac'));
  nt.links.new(r.outputs.get('Color'), b.inputs.get('Base Color'));
  const bp = nt.nodes.new('ShaderNodeBump');
  bp.inputs.get('Strength').default_value = bump;
  bp.inputs.get('Distance').default_value = 0.09;
  nt.links.new(n.outputs.get('Fac'), bp.inputs.get('Height'));
  nt.links.new(bp.outputs.get('Normal'), b.inputs.get('Normal'));
  return m;
}

const MAT_TOP = noiseMat('Ray_SkinTop', [0.065,0.038,0.020], [0.33,0.215,0.10], [0.63,0.46,0.245], 0.95, 0.72, 0.30);
{ const mp = MAT_TOP.node_tree.nodes.get('Mapping'); if (mp) mp.inputs.get('Scale').default_value = [0.55, 1.35, 0.55]; }
const MAT_BELLY = noiseMat('Ray_Belly', [0.42,0.31,0.17], [0.70,0.57,0.35], [0.90,0.78,0.54], 0.75, 0.82, 0.14);
const MAT_MEMB = noiseMat('Ray_Membrane', [0.44,0.30,0.15], [0.68,0.50,0.27], [0.86,0.72,0.47], 1.1, 0.8, 0.18);
const MAT_SPINE = noiseMat('Ray_BoneSpines', [0.075,0.052,0.032], [0.27,0.21,0.135], [0.62,0.53,0.37], 1.7, 0.78, 0.34);
const MAT_MOUTH = principled('Ray_Mouth', [0.055,0.025,0.018], 0.8, 0.2);
const MATS = [MAT_TOP, MAT_BELLY, MAT_MEMB, MAT_SPINE, MAT_MOUTH];
const MI = { TOP:0, BELLY:1, MEMB:2, SPINE:3, MOUTH:4 };

// ---- mesh accumulators ---------------------------------------------------
const verts = [], vweights = [], faces = [], fmat = [];
function addVert(p, w) {
  let s = 0; for (const k in w) s += w[k];
  const ww = {};
  if (s <= 1e-8) ww.body = 1;
  else for (const k in w) { const x = w[k] / s; if (x > 1e-4) ww[k] = x; }
  verts.push(p); vweights.push(ww);
  return verts.length - 1;
}
function addFace(idx, mat) { faces.push(idx); fmat.push(mat); }
function addFaceZ(idx, mat, sign) {
  const p0 = verts[idx[0]], p1 = verts[idx[1]], p2 = verts[idx[2]];
  const nx = (p1[1]-p0[1])*(p2[2]-p0[2]) - (p1[2]-p0[2])*(p2[1]-p0[1]);
  const ny = (p1[2]-p0[2])*(p2[0]-p0[0]) - (p1[0]-p0[0])*(p2[2]-p0[2]);
  const nz = (p1[0]-p0[0])*(p2[1]-p0[1]) - (p1[1]-p0[1])*(p2[0]-p0[0]);
  if (nz * sign < 0) idx = idx.slice().reverse();
  addFace(idx, mat);
}

// ---- unified streamlined skin: body + wings + tail (one polar grid) -------
const CEN = [0, -0.15];
const BST = [
  { y: 2.30, w: 0.18, top: 0.045, bot: -0.045 },
  { y: 2.06, w: 0.44, top: 0.14, bot: -0.12 },
  { y: 1.56, w: 0.72, top: 0.23, bot: -0.18 },
  { y: 0.75, w: 0.86, top: 0.28, bot: -0.21 },
  { y: -0.15, w: 0.84, top: 0.25, bot: -0.19 },
  { y: -1.05, w: 0.62, top: 0.17, bot: -0.14 },
  { y: -1.60, w: 0.28, top: 0.08, bot: -0.07 },
];
function bodyAt(y) {
  if (y >= BST[0].y) return BST[0];
  if (y <= BST[BST.length-1].y) return BST[BST.length-1];
  for (let i=0;i<BST.length-1;i++) {
    if (y <= BST[i].y && y >= BST[i+1].y) {
      const t = (BST[i].y - y) / (BST[i].y - BST[i+1].y);
      return { w: lerp(BST[i].w, BST[i+1].w, t), top: lerp(BST[i].top, BST[i+1].top, t), bot: lerp(BST[i].bot, BST[i+1].bot, t) };
    }
  }
  return BST[0];
}
function bodyW(y, bottom) {
  const h = smooth(1.15, 2.0, y);
  const jw = bottom ? smooth(0.55, 1.75, y) * 0.72 : 0;
  return { body: 1-h, head: h*(1-jw), jaw: h*jw };
}
// tail centerline (kept straight in X so the unified grid and bones align)
function tailPos(t) {
  return [0, -1.55 - 4.64*t, 0.03 + 0.18*Math.sin(Math.PI*0.9*t)*t];
}
const TAIL_C = [0.10, 0.30, 0.50, 0.70, 0.90];
function tailChainW(t) {
  const tc = chainW(TAIL_C, t);
  const w = {};
  for (let i=0;i<5;i++) w['tail.0'+(i+1)] = tc[i];
  return w;
}
function tailW(t) {
  const bw = 0.5 * (1 - smooth(0.0, 0.12, t));
  const w = { body: bw };
  const tc = chainW(TAIL_C, t);
  for (let i=0;i<5;i++) w['tail.0'+(i+1)] = tc[i]*(1-bw);
  return w;
}
// wing planform / chord helpers
const WU  = [0.00, 0.16, 0.34, 0.52, 0.70, 0.86, 1.00];
const WX  = [0.78, 1.38, 2.08, 2.78, 3.48, 4.10, 4.86];
const WLE = [ 1.86, 1.57, 1.33, 1.02, 0.67, 0.25, -0.55];
const WTE = [-1.53,-1.40,-1.24,-1.09,-0.94,-0.80,-0.62];
function interpArr(xs, ys, x) {
  if (x <= xs[0]) return ys[0];
  if (x >= xs[xs.length-1]) return ys[ys.length-1];
  for (let i=0;i<xs.length-1;i++) if (x <= xs[i+1]) return lerp(ys[i], ys[i+1], (x-xs[i])/(xs[i+1]-xs[i]));
  return ys[ys.length-1];
}
const wingLE = u => interpArr(WU, WLE, u);
const wingTE = u => interpArr(WU, WTE, u);
const wingX  = u => interpArr(WU, WX, u);
function chainW(centers, u) {
  const out = new Array(centers.length).fill(0);
  if (u <= centers[0]) { out[0]=1; return out; }
  const last = centers.length-1;
  if (u >= centers[last]) { out[last]=1; return out; }
  for (let i=0;i<last;i++) if (u <= centers[i+1]) {
    const t = (u - centers[i]) / (centers[i+1]-centers[i]);
    out[i]=1-t; out[i+1]=t; return out;
  }
  out[last]=1; return out;
}
const WING_C = [0.08, 0.37, 0.64, 0.89];
const FIN_C  = [0.27, 0.52, 0.76];
function mixW(a, b, t) {
  const w = {};
  for (const k in a) w[k] = (w[k] || 0) + a[k]*(1-t);
  for (const k in b) w[k] = (w[k] || 0) + b[k]*t;
  return w;
}
function wingWeightsUnified(side, ax, y, bottom) {
  const u = clamp((ax - 0.78) / (4.86 - 0.78), 0, 1);
  const yl = wingLE(u), yt = wingTE(u);
  const v = clamp((y - yl) / Math.max(0.05, yt - yl), 0, 1);
  const rootBody = 1 - smooth(0.78, 1.32, ax);
  const rest = 1 - rootBody;
  const wc = chainW(WING_C, u);
  const tf = 0.68 * smooth(0.45, 0.92, v) * smooth(0.0, 0.30, u) * (1 - smooth(0.88, 0.99, u));
  const fc = chainW(FIN_C, u);
  const sn = side > 0 ? 'L' : 'R';
  const w = {};
  if (rootBody > 0) { const b = bodyW(y, bottom); for (const k in b) w[k] = b[k]*rootBody; }
  for (let i=0;i<4;i++) w['wing.'+sn+'.0'+(i+1)] = wc[i]*rest*(1-tf);
  for (let i=0;i<3;i++) w['fin.'+sn+'.0'+(i+1)] = fc[i]*rest*tf;
  return w;
}
function vertexW(x, y, bottom) {
  const ax = Math.abs(x);
  const tT = clamp((-1.55 - y) / 4.64, 0, 1);
  let out = mixW(bodyW(y, bottom), tailChainW(tT), smooth(-1.40, -1.78, y));
  const wf = smooth(0.74, 1.06, ax);
  if (wf > 0) out = mixW(out, wingWeightsUnified(x >= 0 ? 1 : -1, ax, y, bottom), wf);
  // cephalic lobes (part of the same skin): blend head -> ceph.01 -> ceph.02
  const reg = smooth(1.78, 2.12, y) * smooth(0.04, 0.14, ax);
  if (reg > 0) {
    const t = clamp((y - 1.86) / 0.96, 0, 1);
    const hb = 1 - smooth(0.02, 0.38, t);
    const c1 = 1 - smooth(0.35, 0.70, t);
    const c2 = 1 - c1;
    const sn = x >= 0 ? 'L' : 'R';
    const hw = { head: hb, ['ceph.' + sn + '.01']: (1-hb)*c1, ['ceph.' + sn + '.02']: (1-hb)*c2 };
    out = mixW(out, hw, reg);
  }
  return out;
}

// planform outline (right half from nose clockwise to tail tip) and its mirror
const OUTLINE_R = [
  [0.00, 2.26],
  [0.10, 2.31], [0.16, 2.46], [0.21, 2.66], [0.27, 2.82],
  [0.32, 2.87], [0.36, 2.81], [0.37, 2.63], [0.40, 2.43], [0.47, 2.20],
  [0.64, 2.02], [0.90, 1.83],
  [1.25, 1.63], [1.75, 1.46], [2.35, 1.24], [3.05, 0.94], [3.75, 0.52],
  [4.40, 0.00], [4.86, -0.62],
  // taut trailing edge: straight line from the wingtip to the tail base
  [4.55, -0.69], [3.85, -0.84], [3.10, -1.00], [2.40, -1.16],
  [1.80, -1.29], [1.30, -1.40], [0.82, -1.51], [0.44, -1.58],
  [0.27, -1.64], [0.21, -1.86],
];
for (let i=0;i<8;i++) {
  const y = -2.12 - i*0.555;
  const t = clamp((-1.55 - y) / 4.64, 0, 1);
  const r = 0.18*Math.pow(1-t, 0.82) + 0.018;
  OUTLINE_R.push([Math.max(0.014, r), y]);
}
OUTLINE_R.push([0.0, -6.19]);
const OUTLINE = OUTLINE_R.slice();
for (let i=OUTLINE_R.length-2; i>=1; i--) OUTLINE.push([-OUTLINE_R[i][0], OUTLINE_R[i][1]]);
function rayOutline(theta) {
  const dx = Math.cos(theta), dy = Math.sin(theta);
  let best = -1;
  for (let i=0;i<OUTLINE.length;i++) {
    const a = OUTLINE[i], b = OUTLINE[(i+1)%OUTLINE.length];
    const ex = b[0]-a[0], ey = b[1]-a[1];
    const den = dx*ey - dy*ex;
    if (Math.abs(den) < 1e-10) continue;
    const ax = a[0]-CEN[0], ay = a[1]-CEN[1];
    const t = (ax*ey - ay*ex) / den;
    const s = (ax*dy - ay*dx) / den;
    if (t > 0 && s >= -1e-6 && s <= 1+1e-6 && t > best) best = t;
  }
  return [CEN[0] + dx*best, CEN[1] + dy*best];
}

// smooth thickness + camber fields across the whole planform
function surfaceFields(x, y) {
  const ax = Math.abs(x);
  const st = bodyAt(y);
  const bodyC = (st.top + st.bot)*0.5, bodyH = (st.top - st.bot)*0.5;
  const maskBody = smooth(-1.85, -1.48, y) * (1 - smooth(2.26, 2.44, y));
  const inBodyY = y > -1.95 && y < 2.48;
  const latB = Math.exp(-Math.pow(ax / (st.w*1.12), 2.4));
  const Tbody = inBodyY ? bodyH * latB * maskBody : 0;

  const u = clamp((ax - 0.78) / (4.86 - 0.78), 0, 1);
  const yl = wingLE(u), yt = wingTE(u);
  const vraw = (y - yl) / (yt - yl);
  const v = clamp(vraw, 0, 1);
  const winV = smooth(-0.06, 0.04, vraw) * (1 - smooth(0.96, 1.06, vraw));
  // thick spar-like leading edge; the rest of the wing is a thin membrane
  // stretched between that spar and the body
  const prof = 0.15 + 0.85 * Math.exp(-Math.pow(v / 0.155, 1.65));
  const baseT = 0.135*(1-u) + 0.020;
  const wingFade = smooth(0.62, 1.02, ax);
  const Twing = baseT * prof * winV * wingFade;

  const tTail = clamp((-1.55 - y) / 4.64, 0, 1);
  const rTail = 0.18*Math.pow(1-tTail, 0.82) + 0.018;
  const maskTail = smooth(-1.35, -1.72, y);
  const latT = Math.sqrt(Math.max(0, 1 - Math.pow(ax / rTail, 2)));
  const Ttail = maskTail > 0 ? rTail * latT * maskTail : 0;
  // cephalic lobes: short, forward, modest thickness taper (thin base, not fat)
  let Thorn = 0, hornDz = 0;
  if (y > 1.72 && y < 2.98) {
    const th = clamp((y - 1.86) / 0.98, 0, 1);
    const xc = 0.29 + 0.028*th*th;
    const rH = 0.032 + 0.058 * Math.pow(1-th, 0.85);
    const dxH = ax - xc;
    const latH = Math.sqrt(Math.max(0, 1 - Math.pow(dxH / rH, 2)));
    const maskH = smooth(1.72, 1.98, y);
    Thorn = rH * latH * maskH;
    hornDz = -0.085 * Math.pow(th, 1.45) * latH * maskH;
  }
  const T = Math.max(0.004, Math.max(Tbody + Twing + Ttail, Thorn));

  const zcBody = bodyC;
  const zcWing = 0.02 + 0.09*Math.sin(Math.PI*u) - 0.14*u*u - 0.06*v*v*(1 - 0.3*u);
  const zcTail = 0.03 + 0.18*Math.sin(Math.PI*0.9*tTail)*tTail;
  let zc = lerp(zcBody, zcWing, wingFade);
  zc = lerp(zc, zcTail, smooth(-1.30, -1.80, y));
  zc += hornDz;
  const finH = finHeightAt(x, y);
  return { T, zc, finH, topZ: zc + T*1.06 + finH, botZ: zc - T*0.94 };
}
function topZAt(x, y) { return surfaceFields(x, y).topZ; }
// anatomical dorsal sail-fin, raised directly out of the top surface:
// swept-back leading edge, steep trailing edge, rounded blade blending into
// the back. Smooth over (x,y), so it shares the same continuous mesh.
const FIN_YA = -0.38, FIN_YB = -1.70, FIN_YC = -1.74, FIN_H = 0.60;
function finHeightAt(x, y) {
  if (y >= FIN_YA || y <= FIN_YC) return 0;
  let h;
  if (y > FIN_YB) {
    const t = (FIN_YA - y) / (FIN_YA - FIN_YB);            // 0 front -> 1 peak
    h = FIN_H * (0.10*t + 0.90*Math.pow(t, 1.28));
  } else {
    const t = (y - FIN_YC) / (FIN_YB - FIN_YC);            // 1 peak -> 0 rear
    h = FIN_H * Math.pow(clamp(t, 0, 1), 0.88);
  }
  const t2 = clamp((FIN_YA - y) / (FIN_YA - FIN_YB), 0, 1);
  const blade = 0.028 + 0.016*t2;
  const blend = 0.080;
  const lat = 1 - smooth(blade, blade + blend, Math.abs(x));
  return h * lat;
}

function botZAt(x, y) { return surfaceFields(x, y).botZ; }

// non-uniform angular stations: uniform ring + denser tail wedge
const TAILLOW = -Math.PI/2;
const tailOffsets = [-0.135,-0.105,-0.080,-0.060,-0.043,-0.028,-0.016,-0.006,0,0.006,0.016,0.028,0.043,0.060,0.080,0.105,0.135];
const angles = [];
const NA_U = 44;
const FRONT = Math.PI/2;
for (let i=0;i<NA_U;i++) {
  let a = -Math.PI + i*2*Math.PI/NA_U;
  let d = a - TAILLOW;
  while (d > Math.PI) d -= 2*Math.PI;
  while (d < -Math.PI) d += 2*Math.PI;
  if (Math.abs(d) < 0.15) continue;
  let df = a - FRONT;
  while (df > Math.PI) df -= 2*Math.PI;
  while (df < -Math.PI) df += 2*Math.PI;
  if (Math.abs(df) < 0.275) continue;
  angles.push(a);
}
for (const off of tailOffsets) angles.push(TAILLOW + off);
const frontOffsets = [-0.26,-0.235,-0.21,-0.19,-0.172,-0.156,-0.142,-0.128,-0.114,-0.100,-0.086,-0.072,-0.058,-0.044,-0.030,-0.016,-0.006,0.006,0.016,0.030,0.044,0.058,0.072,0.086,0.100,0.114,0.128,0.142,0.156,0.172,0.190,0.210,0.235,0.26];
for (const off of frontOffsets) angles.push(FRONT + off);
angles.sort((a,b)=>a-b);
const NA = angles.length;
const NR = 30;
const RHOS = [];
for (let k=1;k<=NR;k++) RHOS.push(Math.pow(k/NR, 1.5));
const ANG_PTS = angles.map(a => rayOutline(a));

function cellMat(cx, cy, isTop) {
  const ax = Math.abs(cx);
  if (ax > 0.95) {
    const u = clamp((ax - 0.78) / (4.86 - 0.78), 0, 1);
    const yl = wingLE(u), yt = wingTE(u);
    const vraw = (cy - yl) / Math.max(0.05, yt - yl);
    if (vraw > 0.81 || (ax > 4.15 && cy < -0.35)) return MI.MEMB;
  }
  if (isTop && finHeightAt(cx, cy) > 0.045) return MI.MEMB;
  return isTop ? MI.TOP : MI.BELLY;
}

// top and bottom skin vertices (shared XY grid -> seamless single shell)
const topGrid = [], botGrid = [];
for (let i=0;i<NA;i++) {
  const bx = ANG_PTS[i][0], by = ANG_PTS[i][1];
  const dx = bx - CEN[0], dy = by - CEN[1];
  const rowT = [], rowB = [];
  for (let k=0;k<NR;k++) {
    const rho = RHOS[k];
    const x = CEN[0] + dx*rho, y = CEN[1] + dy*rho;
    const f = surfaceFields(x, y);
    rowT.push(addVert([x, y, f.topZ], vertexW(x, y, false)));
    rowB.push(addVert([x, y, f.botZ], vertexW(x, y, true)));
  }
  topGrid.push(rowT); botGrid.push(rowB);
}
const f0 = surfaceFields(CEN[0], CEN[1]);
const poleT = addVert([CEN[0], CEN[1], f0.topZ], vertexW(CEN[0], CEN[1], false));
const poleB = addVert([CEN[0], CEN[1], f0.botZ], vertexW(CEN[0], CEN[1], true));

for (let i=0;i<NA;i++) {
  const i2 = (i+1)%NA;
  const ai = angles[i], ai2 = angles[i2];
  let amid = (ai + ai2)*0.5;
  if (i2 === 0) amid += Math.PI;
  // pole fan
  addFaceZ([poleT, topGrid[i][0], topGrid[i2][0]], MI.TOP, 1);
  addFaceZ([poleB, botGrid[i2][0], botGrid[i][0]], MI.BELLY, -1);
  for (let k=0;k<NR-1;k++) {
    const cxm = (topGrid[i][k] !== undefined) ? (verts[topGrid[i][k]][0] + verts[topGrid[i2][k+1]][0])*0.5 : 0;
    const cym = (verts[topGrid[i][k]][1] + verts[topGrid[i2][k+1]][1])*0.5;
    const mt = cellMat(cxm, cym, true);
    const mb = cellMat(cxm, cym, false);
    addFaceZ([topGrid[i][k], topGrid[i][k+1], topGrid[i2][k+1], topGrid[i2][k]], mt, 1);
    addFaceZ([botGrid[i][k], botGrid[i2][k], botGrid[i2][k+1], botGrid[i][k+1]], mb, -1);
  }
  // outer perimeter wall (rounded thin edge)
  const tb0 = topGrid[i][NR-1], tb1 = topGrid[i2][NR-1];
  const bb0 = botGrid[i][NR-1], bb1 = botGrid[i2][NR-1];
  const pcx = (verts[tb0][0] + verts[tb1][0])*0.5, pcy = (verts[tb0][1] + verts[tb1][1])*0.5;
  addFace([tb0, bb0, bb1, tb1], cellMat(pcx, pcy, true));
}

// one ragged membrane growth per wing, only near the tail (inner trailing edge)
let rseed = 7711;
const rrnd = () => { rseed = (rseed*1103515245 + 12345) & 0x7fffffff; return rseed / 0x7fffffff; };
{
  const cand = [];
  for (let i=0;i<NA;i++) {
    const i2=(i+1)%NA;
    const t0 = topGrid[i][NR-1], t1 = topGrid[i2][NR-1], b0 = botGrid[i][NR-1], b1 = botGrid[i2][NR-1];
    const mx = (verts[t0][0] + verts[t1][0])*0.5, my = (verts[t0][1] + verts[t1][1])*0.5;
    if (Math.abs(mx) < 1.05 || Math.abs(mx) > 3.65) continue;
    const u = clamp((Math.abs(mx) - 0.78) / (4.86 - 0.78), 0, 1);
    if (my > wingTE(u) + 0.16) continue;
    cand.push({ i, i2, t0, t1, b0, b1, mx, my, ax: Math.abs(mx) });
  }
  cand.sort((a,b) => a.ax - b.ax);
  const done = { L: false, R: false };
  for (const c of cand) {
    const side = c.mx > 0 ? 'L' : 'R';
    if (done[side]) continue;
    done[side] = true;
    const len = 0.36 + 0.10*rrnd();
    const tipX = c.mx + (rrnd()-0.5)*0.10, tipY = c.my - len, tipZ = (verts[c.t0][2] + verts[c.b0][2])*0.5 - 0.03 - 0.06*rrnd();
    const wTip = vweights[c.t0];
    const tip = addVert([tipX, tipY, tipZ], wTip);
    addFaceZ([c.t0, c.t1, tip], MI.MEMB, 1);
    addFaceZ([c.b1, c.b0, tip], MI.MEMB, -1);
    addFace([c.t0, c.b0, tip], MI.MEMB);
    addFace([c.t1, tip, c.b1], MI.MEMB);
    if (done.L && done.R) break;
  }
}

// cephalic bone path (inside the integrated lobes)
function cephPath(side, t) {
  const tt = clamp(t, 0, 1);
  return [side*(0.29 + 0.028*tt*tt), 1.90 + 0.95*tt, 0.02 - 0.085*Math.pow(tt, 1.45)];
}

// ---- bone spines + right-triangle sail fin ------------------------------
function addBoneSpike(base, dir, height, radius, w, bend, segs=6, sides=6) {
  const dl = Math.hypot(dir[0], dir[1], dir[2]) || 1;
  const ux = dir[0]/dl, uy = dir[1]/dl, uz = dir[2]/dl;
  const P = [];
  for (let i=0;i<=segs;i++) {
    const t = i/segs;
    P.push([
      base[0] + ux*height*t + (bend ? bend[0]*Math.pow(t, 1.45) : 0),
      base[1] + uy*height*t + (bend ? bend[1]*Math.pow(t, 1.45) : 0),
      base[2] + uz*height*t + (bend ? bend[2]*Math.pow(t, 1.45) : 0),
    ]);
  }
  const rings = [];
  for (let i=0;i<segs;i++) {
    const t = i/segs;
    const p = P[i];
    const pn = P[i+1], pp = P[Math.max(0, i-1)];
    let tx = pn[0]-pp[0], ty = pn[1]-pp[1], tz = pn[2]-pp[2];
    const tl = Math.hypot(tx,ty,tz) || 1; tx/=tl; ty/=tl; tz/=tl;
    let bx = [ty*0 - tz*0, tz*1 - tx*0, tx*0 - ty*1]; // cross(tan, X) = (0, tz, -ty)
    bx = [0, tz, -ty];
    let bl = Math.hypot(bx[0],bx[1],bx[2]);
    if (bl < 1e-4) { bx = [0,1,0]; bl = 1; }
    bx = [bx[0]/bl, bx[1]/bl, bx[2]/bl];
    const by = [ty*bx[2]-tz*bx[1], tz*bx[0]-tx*bx[2], tx*bx[1]-ty*bx[0]];
    const flare = 1 + 0.30 * Math.exp(-t * 7.0);
    const r = radius * flare * Math.pow(1-t, 0.86) + 0.004;
    const ring = [];
    for (let k=0;k<sides;k++) {
      const a = 2*Math.PI*k/sides;
      const ox = (bx[0]*Math.cos(a) + by[0]*Math.sin(a)) * r;
      const oy = (bx[1]*Math.cos(a) + by[1]*Math.sin(a)) * r;
      const oz = (bx[2]*Math.cos(a) + by[2]*Math.sin(a)) * r;
      ring.push(addVert([p[0]+ox, p[1]+oy, p[2]+oz], w));
    }
    rings.push(ring);
  }
  for (let i=0;i<segs-1;i++) for (let k=0;k<sides;k++) {
    const k2=(k+1)%sides;
    addFace([rings[i][k], rings[i][k2], rings[i+1][k2], rings[i+1][k]], MI.SPINE);
  }
  const tip = addVert(P[segs], w);
  for (let k=0;k<sides;k++) addFace([rings[segs-1][k], rings[segs-1][(k+1)%sides], tip], MI.SPINE);
}

// four curved bone spines from the neck to about one third of the back
{
  const ys = [1.68, 1.30, 0.92, 0.54];
  const hs = [0.34, 0.48, 0.40, 0.27];
  const rs = [0.078, 0.098, 0.088, 0.068];
  for (let i=0;i<4;i++) {
    const y = ys[i];
    addBoneSpike([0, y, topZAt(0, y) - 0.045], [0, -0.22, 1], hs[i], rs[i],
      vertexW(0, y, false), [0, -0.58*hs[i], 0.035*hs[i]], 7, 7);
  }
}
// exactly three curved bone thorns on the tail, behind the vertical sail-fin
{
  const ts = [0.11, 0.21, 0.31];   // first third of the tail
  const hs = [0.32, 0.26, 0.20];
  const rs = [0.072, 0.062, 0.052];
  for (let i=0;i<3;i++) {
    const t = ts[i];
    const p = tailPos(t);
    const r = 0.18*Math.pow(1-t, 0.82) + 0.018;
    addBoneSpike([p[0], p[1], p[2] + r*0.78], [0, -0.78, 0.63], hs[i], rs[i],
      tailW(t), [0, -0.36*hs[i], -0.04*hs[i]], 6, 7);
  }
}

// ---- sphere helper (mouth) -----------------------------------------------
function addSphere(center, rx, ry, rz, mat, w, rings=5, segs=8) {
  const idx = [];
  for (let j=0;j<=rings;j++) {
    const phi = Math.PI * j/rings;
    const row = [];
    for (let i=0;i<segs;i++) {
      const th = 2*Math.PI*i/segs;
      const x = Math.sin(phi)*Math.cos(th), y = Math.sin(phi)*Math.sin(th), z = Math.cos(phi);
      row.push(addVert([center[0]+x*rx, center[1]+y*ry, center[2]+z*rz], w));
    }
    idx.push(row);
  }
  for (let j=0;j<rings;j++) for (let i=0;i<segs;i++) {
    const i2=(i+1)%segs;
    addFace([idx[j][i], idx[j+1][i], idx[j+1][i2], idx[j][i2]], mat);
  }
}

// ---- mouth + anatomical curved gill slits -------------------------------
// closed manta mouth: a wide, thin, gently curved seam on the front underside
{
  const SEG = 12, X0 = -0.40, X1 = 0.40, YM = 1.84;
  let prevA = null, prevB = null;
  for (let i=0; i<=SEG; i++) {
    const t = i/SEG, x = lerp(X0, X1, t);
    const u = t*2 - 1;
    const yc = YM - 0.075*u*u;
    const hw = 0.008 + 0.013*Math.sin(Math.PI*t);
    const ya = yc - hw, yb = yc + hw;
    const wa = vertexW(x, ya, true), wb = vertexW(x, yb, true);
    const A = addVert([x, ya, botZAt(x, ya) - 0.013], wa);
    const B = addVert([x, yb, botZAt(x, yb) - 0.013], wb);
    if (prevA !== null) addFace([prevA, A, B, prevB], MI.MOUTH);
    prevA = A; prevB = B;
  }
}
// three tapered, gently curved gill slits per side at the wing-root level,
// one after another along the body
for (const side of [1,-1]) {
  for (let gi=0; gi<3; gi++) {
    const yFront = 1.34 - gi*0.37;
    const yBack = yFront - 0.28;
    const xBase = 0.46 + gi*0.045;
    const SEG = 7;
    let prevL = null, prevR = null;
    for (let s=0; s<=SEG; s++) {
      const t = s/SEG;
      const y = lerp(yFront, yBack, t);
      const cx = side * (xBase + 0.075*Math.pow(t, 1.35) + 0.025*Math.sin(Math.PI*t));
      const hw = 0.004 + 0.022*Math.sin(Math.PI * clamp(t, 0.02, 0.98));
      const z = botZAt(cx, y) - 0.013;
      const w = vertexW(cx, y, true);
      const L = addVert([cx - hw, y, z], w);
      const R = addVert([cx + hw, y, z], w);
      if (prevL !== null) addFace([prevL, prevR, R, L], MI.MOUTH);
      prevL = L; prevR = R;
    }
  }
}

// ---- build mesh object ---------------------------------------------------
const nV = verts.length;
const pos = new Float32Array(nV*3);
for (let i=0;i<nV;i++) { pos[i*3]=verts[i][0]; pos[i*3+1]=verts[i][1]; pos[i*3+2]=verts[i][2]; }
const fsizes = new Int32Array(faces.length);
let fvCount = 0;
for (let i=0;i<faces.length;i++) { fsizes[i]=faces[i].length; fvCount += faces[i].length; }
const fverts = new Int32Array(fvCount);
{ let o=0; for (const f of faces) { for (const id of f) fverts[o++]=id; } }
const me = D.meshes.new('SandRay_Mesh');
const ray = D.objects.new('SandRay', me);
C.scene.collection.objects.link(ray);
await bulk.mesh_upload({ object: ray.name, positions: pos, face_sizes: fsizes, face_vertices: fverts, smooth: true });
for (const m of MATS) me.materials.append(m);
me.polygons.foreach_set('material_index', Int32Array.from(fmat));
me.update();

// ---- armature ------------------------------------------------------------
const armData = D.armatures.new('SandRay_Armature');
const rig = D.objects.new('SandRay_Rig', armData);
C.scene.collection.objects.link(rig);
rig.show_in_front = true;
C.view_layer.objects.active = rig;
rig.select_set(true);
bpy.ops.object.mode_set({mode:'EDIT'});
const eb = armData.edit_bones;
function bone(name, head, tail, parentName, connect) {
  const b = eb.new(name);
  b.head = head; b.tail = tail;
  if (parentName) { b.parent = eb.get(parentName); b.use_connect = !!connect; }
  return b;
}
bone('root', [0,0,0], [0,0,0.45], null, false);
bone('body', [0,-1.60,0.02], [0,0.60,0.04], 'root', false);
bone('chest', [0,0.60,0.04], [0,1.60,0.06], 'body', true);
bone('head', [0,1.60,0.06], [0,2.35,0.04], 'chest', true);
bone('jaw', [0,1.20,-0.13], [0,2.25,-0.17], 'head', false);
// wings: 4 span bones + 3 trailing-fin bones per side
const WING_PTS = [[0.55,0.35,0.03],[1.55,0.25,0.04],[2.65,0.00,0.03],[3.65,-0.30,0.00],[4.62,-0.60,-0.06]];
const FIN_PTS  = [[1.20,-1.55,0.00],[2.25,-2.30,-0.03],[3.25,-2.25,-0.06],[4.20,-1.65,-0.10]];
for (const side of [1,-1]) {
  const sn = side > 0 ? 'L' : 'R';
  for (let i=0;i<4;i++) {
    const h = [WING_PTS[i][0]*side, WING_PTS[i][1], WING_PTS[i][2]];
    const t = [WING_PTS[i+1][0]*side, WING_PTS[i+1][1], WING_PTS[i+1][2]];
    bone('wing.'+sn+'.0'+(i+1), h, t, i===0 ? 'body' : 'wing.'+sn+'.0'+i, i>0);
  }
  for (let i=0;i<3;i++) {
    const h = [FIN_PTS[i][0]*side, FIN_PTS[i][1], FIN_PTS[i][2]];
    const t = [FIN_PTS[i+1][0]*side, FIN_PTS[i+1][1], FIN_PTS[i+1][2]];
    bone('fin.'+sn+'.0'+(i+1), h, t, i===0 ? 'wing.'+sn+'.02' : 'fin.'+sn+'.0'+i, i>0);
  }
  // cephalic 2-bone chain along the bezier
  const b0 = cephPath(side,0), b1 = cephPath(side,0.5), b2 = cephPath(side,1.0);
  bone('ceph.'+sn+'.01', b0, b1, 'head', false);
  bone('ceph.'+sn+'.02', b1, b2, 'ceph.'+sn+'.01', true);
}
// tail chain
let prevTail = null;
for (let i=0;i<5;i++) {
  const h = tailPos(i/5), t = tailPos((i+1)/5);
  const nm = 'tail.0'+(i+1);
  bone(nm, h, t, i===0 ? 'body' : prevTail, i>0);
  prevTail = nm;
}
bpy.ops.object.mode_set({mode:'OBJECT'});

// ---- weights & modifier --------------------------------------------------
const groups = [];
const boneNames = Object.keys(vweights.reduce((acc,w)=>{for (const k in w) acc[k]=1; return acc;}, {}));
const zero = ()=>new Float32Array(nV);
for (const bn of boneNames) {
  const w = zero();
  for (let i=0;i<nV;i++) if (vweights[i][bn]) w[i] = vweights[i][bn];
  groups.push({ name: bn, weights: w, mode: 'REPLACE' });
}
await bulk.vertex_groups({ object: ray.name, clear: true, groups });
ray.parent = rig;
const mod = ray.modifiers.new('Armature', 'ARMATURE');
mod.object = rig;
mod.use_deform_preserve_volume = true;
// whale-scale leviathan: ~24 m wingspan, ~24 m nose-to-tail
rig.scale = [2.5, 2.5, 2.5];

// ---- animation: Ray_Swim (48-frame loop @24fps) --------------------------
const FPS = 24, F_END = 240, TWO_PI = Math.PI*2;
C.scene.render.fps = FPS;
C.scene.frame_start = 1; C.scene.frame_end = F_END;
const pbs = rig.pose.bones;
function animate(name, channels) {
  const pb = pbs.get(name);
  if (!pb) return;
  pb.rotation_mode = 'XYZ';
  for (let f=1; f<=F_END+1; f+=6) {
    const ph = TWO_PI * ((f-1) % F_END) / F_END;
    const loc = channels.loc ? channels.loc(ph) : null;
    const rot = channels.rot ? channels.rot(ph) : [0,0,0];
    pb.location = loc || [0,0,0];
    pb.rotation_euler = rot;
    if (channels.loc) pb.keyframe_insert('location', {frame:f});
    if (channels.rot) pb.keyframe_insert('rotation_euler', {frame:f});
  }
}
animate('root', { loc: ph => [0, 0.08*Math.sin(ph + 0.2), 0] });
animate('body', { rot: ph => [0.030*Math.sin(ph+0.35), 0, 0.020*Math.sin(ph+1.0)] });
animate('chest', { rot: ph => [0.022*Math.sin(ph+0.55), 0, 0] });
animate('head', { rot: ph => [-0.035*Math.sin(ph+0.85), 0, 0] });
animate('jaw', { rot: ph => [0.035*(0.5+0.5*Math.sin(2*ph+0.4)), 0, 0] });
for (const side of ['L','R']) {
  for (let i=0;i<4;i++) {
    const amp = [0.14, 0.16, 0.19, 0.22][i];
    const lag = [0.0, 0.40, 0.80, 1.20][i];
    animate('wing.'+side+'.0'+(i+1), { rot: ph => [amp*Math.sin(ph - lag) + 0.010*Math.sin(2*ph - lag), 0, 0] });
  }
  for (let i=0;i<3;i++) {
    animate('fin.'+side+'.0'+(i+1), { rot: ph => [0.10*Math.sin(ph - 0.60 - i*0.45), 0, 0] });
  }
  animate('ceph.'+side+'.01', { rot: ph => [0.08*Math.sin(ph - 0.5), 0, 0.02*Math.sin(ph + 0.8)] });
  animate('ceph.'+side+'.02', { rot: ph => [0.11*Math.sin(ph - 0.85), 0, 0.018*Math.sin(ph + 0.3)] });
}
for (let i=0;i<5;i++) {
  animate('tail.0'+(i+1), { rot: ph => [0.035*Math.sin(2*ph - i*0.42), 0, 0.10*Math.sin(ph - i*0.55)] });
}
if (rig.animation_data && rig.animation_data.action) rig.animation_data.action.name = 'Ray_Swim';

// ---- preview stage: sand, lights, camera ---------------------------------
const stage = D.collections.new('PreviewStage');
C.scene.collection.children.link(stage);
function moveToStage(ob) {
  C.scene.collection.objects.unlink(ob);
  stage.objects.link(ob);
}
// desert floor
bpy.ops.mesh.primitive_plane_add({size: 240, location: [0, -5.0, -2.6]});
const floor = C.object || D.objects.get('Plane');
floor.name = 'Preview_Sand';
moveToStage(floor);
const fm = noiseMat('Preview_SandMat', [0.30,0.21,0.115], [0.58,0.43,0.25], [0.82,0.68,0.45], 0.45, 0.9, 0.3);
// enlarge the noise mapping for the big plane
{ const mp = fm.node_tree.nodes.get('Mapping'); if (mp) mp.inputs.get('Scale').default_value = [0.18, 0.12, 0.18]; }
floor.data.materials.append(fm);

// lights
bpy.ops.object.light_add({type:'SUN', location: [0, 0, 8]});
const sun = C.object || D.objects.get('Sun');
sun.name = 'Preview_Sun';
sun.data.energy = 3.8; sun.data.color = [1.0, 0.84, 0.64]; sun.data.angle = 0.05;
sun.rotation_euler = [0.72, 0.10, -0.55];
moveToStage(sun);
bpy.ops.object.light_add({type:'AREA', location: [-16, 8, 12]});
const fill = C.object || D.objects.get('Area');
fill.name = 'Preview_Fill';
fill.data.energy = 1700; fill.data.size = 18; fill.data.color = [0.62, 0.76, 1.0];
fill.rotation_euler = Vector([0,-2.0,0.5]).sub(fill.location).to_track_quat('-Z','Y').to_euler();
moveToStage(fill);
bpy.ops.object.light_add({type:'AREA', location: [13, -15, 8]});
const rim = C.object || D.objects.get('Area.001');
rim.name = 'Preview_Rim';
rim.data.energy = 2400; rim.data.size = 14; rim.data.color = [1.0, 0.66, 0.36];
rim.rotation_euler = Vector([0,-2.5,0.4]).sub(rim.location).to_track_quat('-Z','Y').to_euler();
moveToStage(rim);

// world
const w = D.worlds.new('Preview_World');
w.use_nodes = true;
const bg = w.node_tree.nodes.get('Background');
if (bg) { bg.inputs.get('Color').default_value = [0.035, 0.065, 0.105, 1]; bg.inputs.get('Strength').default_value = 0.8; }
C.scene.world = w;

// camera
const camData = D.cameras.new('SandRay_Camera');
const cam = D.objects.new('SandRay_Camera', camData);
C.scene.collection.objects.link(cam);
moveToStage(cam);
camData.lens = 40;
camData.clip_start = 0.05; camData.clip_end = 500;
cam.location = [27, 26, 14];
cam.rotation_euler = Vector([0, -2.8, 0.3]).sub(cam.location).to_track_quat('-Z','Y').to_euler();
C.scene.camera = cam;

// render setup
C.scene.render.engine = 'BLENDER_EEVEE';
C.scene.eevee.taa_render_samples = 32;
C.scene.render.resolution_x = 1280; C.scene.render.resolution_y = 720;
C.scene.render.resolution_percentage = 100;
C.scene.view_settings.view_transform = 'Standard';
C.scene.view_settings.look = 'None';
C.scene.render.image_settings.file_format = 'PNG';
C.scene.frame_set(1);

// save + render stills
await ba.session.save({path: OUT + '/sand_ray.blend'});
const still1 = await ba.render.frame({path: OUT + '/sand_ray_hero.png'});
// underside / front-low view (floor hidden so the camera can look up)
floor.hide_render = true;
bpy.ops.object.light_add({type:'AREA', location: [6, 15.0, -10.0]});
const bfill = C.object;
bfill.name = 'Preview_BellyFill';
bfill.data.energy = 1100; bfill.data.size = 12; bfill.data.color = [0.78, 0.84, 1.0];
bfill.rotation_euler = Vector([0, -1.5, -0.1]).sub(bfill.location).to_track_quat('-Z','Y').to_euler();
moveToStage(bfill);
cam.location = [5.5, 18.5, -9.5];
cam.rotation_euler = Vector([0, -1.8, -0.1]).sub(cam.location).to_track_quat('-Z','Y').to_euler();
const still2 = await ba.render.frame({path: OUT + '/sand_ray_belly.png'});
floor.hide_render = false;
D.objects.remove(bfill, {do_unlink:true});
// restore hero camera for saved file
cam.location = [27, 26, 14];
cam.rotation_euler = Vector([0, -2.8, 0.3]).sub(cam.location).to_track_quat('-Z','Y').to_euler();
await ba.session.save({path: OUT + '/sand_ray.blend'});

return {
  verts: nV, faces: faces.length, bones: armData.bones.length,
  actions: D.actions.items().map(([k,a])=>k),
  fcurves: rig.animation_data && rig.animation_data.action ? rig.animation_data.action.layers.get(0).strips.get(0).channelbag(rig.animation_data.action.slots.get(0)).fcurves.length : 0,
  heroLuma: still1.stats && still1.stats.mean_luma,
  bellyLuma: still2.stats && still2.stats.mean_luma,
};
