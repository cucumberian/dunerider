// Headless audit of the worm-bored cave network (SDF pipes, branches, loops)
// and of a bike riding around a vertical loop-the-loop.
// Run: node tests/caves.test.js
const path = require('path');
const ROOT = path.join(__dirname, '..');
const ctx2d = () => ({
    createImageData: (w, h) => ({ data: new Uint8ClampedArray(w * h * 4) }),
    putImageData: () => {}, beginPath: () => {}, arc: () => {}, fill: () => {},
    stroke: () => {}, fillRect: () => {}, fillText: () => {}, save: () => {}, restore: () => {},
    translate: () => {}, rotate: () => {}, moveTo: () => {}, lineTo: () => {}, closePath: () => {},
    ellipse: () => {}, quadraticCurveTo: () => {}, drawImage: () => {},
    createRadialGradient: () => ({ addColorStop: () => {} }),
});
global.document = { createElement: () => ({ width: 0, height: 0, getContext: ctx2d }) };
global.window = { addEventListener: () => {} };
const THREE = require(ROOT + '/lib/three.min.js');
global.THREE = THREE;
const fs = require('fs'), vm = require('vm');
for (const f of ['config', 'noise', 'caves', 'planet', 'weather', 'bike'])
    vm.runInThisContext(fs.readFileSync(ROOT + '/js/' + f + '.js', 'utf8'), { filename: f });

let pass = 0, fail = 0;
const ok = (name, cond, info) => {
    if (cond) { pass++; console.log('  PASS', name, info || ''); }
    else { fail++; console.log('  FAIL', name, info || ''); }
};
const scene = { add: () => {}, remove: () => {} };
const planet = new Planet(scene, 7, { N: 128 });
planet.generateSync();
const cav = planet.caves;

console.log('== cave audit ==');
ok('cave network exists', !!cav && cav.systems.length >= 3, 'systems=' + (cav ? cav.systems.length : 0));
ok('all systems have branches and a loop',
   cav.systems.every(s => s.loop && s.paths.filter(p => p.branch).length >= 2),
   cav.systems.map(s => s.paths.filter(p => p.branch).length + 'br').join(','));
ok('loops are round and rideable (L + r >= 24 m)',
   cav.systems.every(s => s.loop.L + s.loop.r >= 24 && s.loop.arc > Math.PI * 1.4),
   cav.systems.map(s => (s.loop.L + s.loop.r).toFixed(1) + 'm').join(','));
ok('loop ends do not overlap themselves',
   cav.systems.every(s => {
       const pts = s.loop.pts;
       return pts[0].distanceTo(pts[pts.length - 1]) > 2 * s.loop.r + 0.5;
   }));

// open entrances vs closed worm surfacings
ok('not every worm surfacing creates a passage',
   cav.openEntrances.length >= 3 && cav.closedVents.length >= cav.openEntrances.length,
   'open=' + cav.openEntrances.length + ' closed=' + cav.closedVents.length);
let mouthOk = true, ventSolid = true;
for (const e of cav.openEntrances) {
    const sysE = cav.systems[e.sys];
    const mainE = sysE.paths.find(p => p.main) || sysE.paths[0];
    let found = false;
    for (const p of mainE.pts) {
        const q = cav.query(p, {});
        if (q.air > 1) { found = true; break; }
    }
    if (!found || !e.pits || !e.pits.length) mouthOk = false;
}
for (const v of cav.closedVents) {
    const surf = planet.radiusAt(v.dir);
    const p = v.dir.clone().multiplyScalar(surf - 25);
    const q = cav.query(p, {});
    if (q.air > -1) ventSolid = false;
}
ok('open entrances are connected to the cave void', mouthOk);
ok('closed vents are solid underneath (no passage)', ventSolid, 'vents=' + cav.closedVents.length);

// tunnels stay underground past the mouth ramp; loop has a rock roof
let coverMin = 1e9, loopCoverMin = 1e9;
for (const s of cav.systems) {
    for (const p of s.paths) {
        for (let i = 0; i < p.pts.length; i++) {
            if (p.main && i < 8) continue;           // entrance ramp zone
            const d = p.pts[i].clone().normalize();
            const cov = planet.radiusAt(d) - p.pts[i].length() - p.radii[i];
            if (cov < coverMin) coverMin = cov;
        }
    }
    for (const q of s.loop.pts) {
        const d = q.clone().normalize();
        const cov = planet.radiusAt(d) - q.length() - s.loop.r;
        if (cov < loopCoverMin) loopCoverMin = cov;
    }
}
ok('tunnels stay underground (rock roof)', coverMin > 1.0, 'min roof=' + coverMin.toFixed(1) + 'm');
ok('loop stays underground', loopCoverMin > 1.5, 'min loop roof=' + loopCoverMin.toFixed(1) + 'm');

// SDF probes: loop bottom / top normals point toward the loop centre
{
    const lp = cav.systems[0].loop, q = {};
    const botP = lp.P.clone().addScaledVector(lp.upRad, -(lp.r - 1));
    cav.query(botP, q);
    const botN = q.nx * lp.upRad.x + q.ny * lp.upRad.y + q.nz * lp.upRad.z;
    const botAir = q.air;
    const topP = lp.C.clone().addScaledVector(lp.upRad, lp.L + lp.r - 1);
    cav.query(topP, q);
    const topN = q.nx * lp.upRad.x + q.ny * lp.upRad.y + q.nz * lp.upRad.z;
    const topAir = q.air;
    cav.query(lp.C, q);
    const centreAir = q.air;
    ok('loop SDF: bottom wall normal points up (to loop centre)', botAir > 0.5 && botAir < 1.6 && botN > 0.8,
       'air=' + botAir.toFixed(2) + ' n·up=' + botN.toFixed(2));
    ok('loop SDF: top wall is inverted (normal points down)', topAir > 0.5 && topN < -0.8,
       'air=' + topAir.toFixed(2) + ' n·up=' + topN.toFixed(2));
    ok('loop centre is inside rock', centreAir < 0, 'air=' + centreAir.toFixed(2));
}

// voxel meshes were built for every system
ok('voxel cave meshes built',
   cav.systems.every(s => s.mesh && s.mesh.geometry.attributes.position.count > 3000),
   cav.systems.map(s => s.mesh ? s.mesh.geometry.attributes.position.count : 0).join(','));

// ---- bike riding the loop ------------------------------------------------
const weather = new Weather(42);
const bike = new Bike(scene, planet);
const wrap = a => { while (a > Math.PI) a -= Math.PI * 2; while (a < -Math.PI) a += Math.PI * 2; return a; };
function rideLoop(sysIdx, v0, secs, throttle) {
    const lp = cav.systems[sysIdx].loop;
    const up = lp.upRad.clone(), t = lp.t.clone();
    const wallBottom = lp.C.clone().addScaledVector(up, -(lp.L + lp.r));
    bike.pos.copy(wallBottom).addScaledVector(up, 1.1);
    bike.vel.copy(t).multiplyScalar(v0);
    bike.up.copy(up); bike._upT = up.clone(); bike.heading.copy(t);
    bike.pitch = 0; bike.roll = 0; bike.lean = 0; bike.leanRate = 0;
    bike.pitchRate = 0; bike.yawRate = 0;
    bike.contacts = [true, true]; bike.lens = [CFG.SUS_REST, CFG.SUS_REST];
    bike.prevLens = [CFG.SUS_REST, CFG.SUS_REST];
    bike.groundSm = [0, 0]; bike.wheelGy = [0, 0];
    bike.air = false; bike.airTime = 0; bike.crashed = false; bike.crashTimer = 0;
    bike._noCrash = 100; bike.groundTime = 0.3; bike._wasInCave = false;
    bike.inCave = false; bike.stuckTime = 0; bike.events.length = 0;
    const input = { throttle, brake: 0, steer: 0, lean: 0, hop: false, boost: 0 };
    let prog = 0, prevAng = null, minAir = 9, nan = false, crashed = false;
    const q = {};
    for (let i = 0; i < Math.round(secs * 60); i++) {
        bike.update(1 / 60, input, weather, null);
        const rel = bike.pos.clone().sub(lp.C);
        const ang = Math.atan2(rel.dot(up), rel.dot(t));
        if (prevAng !== null) prog += wrap(ang - prevAng);
        prevAng = ang;
        cav.query(bike.pos, q);
        if (q.air < minAir) minAir = q.air;
        if (bike.crashed) crashed = true;
        if (!isFinite(bike.pos.x + bike.vel.length())) { nan = true; break; }
    }
    return { deg: prog * 180 / Math.PI, minAir, nan, crashed };
}
const fast = rideLoop(0, 22, 6, 1);
ok('bike rides a full loop-the-loop (no teleport, stays in tube)',
   fast.deg > 250 && fast.minAir > 0 && !fast.nan,
   'progress=' + fast.deg.toFixed(0) + '°, minAir=' + fast.minAir.toFixed(2));
const slow = rideLoop(0, 7, 6, 0);
ok('too slow -> bike does not loop (falls off the wall)', slow.deg < 60 && !slow.nan,
   'progress=' + slow.deg.toFixed(0) + '°');

// normal surface riding still works with the cave module loaded
{
    const d = planet.spawnDir.clone();
    const head = new THREE.Vector3(1, 0, 0).cross(d).normalize();
    bike.place(d, head);
    for (let i = 0; i < 120; i++) bike.update(1 / 60, { throttle: 0, brake: 0, steer: 0, lean: 0, hop: false, boost: 0 }, weather, null);
    const alt = bike.pos.length() - planet.radiusAtXYZ(bike.pos.x, bike.pos.y, bike.pos.z);
    ok('spawn/surface physics unaffected by caves', !bike.inCave && alt > 0.6 && alt < 1.8 && !bike.crashed,
       'alt=' + alt.toFixed(2) + ' inCave=' + bike.inCave);
}

// ---- live worm-bored caves (created while the worm digs) -----------------
{
    const sc2 = { add: () => {}, remove: () => {} };
    const pl2 = new Planet(sc2, 7, { N: 128 });
    pl2.generateSync();
    const cv2 = pl2.caves;
    // deterministic fake worm following a great circle, diving and surfacing
    const w = {
        radius: 52,
        dir: pl2.spawnDir.clone().addScaledVector(new THREE.Vector3(1, 0, 0), 0.2).normalize(),
        heading: null, depth: 0, trail: [{ cRad: 0, sGy: 0 }],
    };
    w.heading = new THREE.Vector3(1, 0, 0).cross(w.dir).normalize();
    const segA = 4 / pl2.R;
    const stepDepth = (depth, n) => {
        for (let k = 0; k < n; k++) {
            const axis = new THREE.Vector3().crossVectors(w.dir, w.heading).normalize();
            w.dir.applyAxisAngle(axis, segA).normalize();
            w.heading.applyAxisAngle(axis, segA).normalize();
            w.depth += (depth - w.depth) * 0.1;
            const sGy = pl2.baseRadiusAt(w.dir);
            w.trail[0].sGy = sGy;
            w.trail[0].cRad = sGy + 0.14 * w.radius - w.depth;
            cv2.wormDig(w);
        }
    };
    // start near the surface, dive deep, resurface, dive again...
    for (const dep of [10, 95, 115, 105, 90, 45, 12, 95, 120, 95, 25, 100, 110, 30, 95, 110]) {
        stepDepth(dep, 36);
    }
    const d = cv2.dyn;
    ok('worm mines live cave tunnels as voxels (not polygons)',
       d.segs.length > 80 && d.field.size > 500 && d.meshCount > 0 &&
       d.totalVerts > 300 && d.totalFaces > 50,
       'segs=' + d.segs.length + ' cells=' + d.field.size + ' chunks=' + d.meshCount +
       ' verts=' + d.totalVerts + ' faces=' + (d.totalFaces | 0));
    // orientation colours: dark floor, spice ceiling
    const ccTop = cv2._caveColor(100, 0, 0, -1, 0, 0, 100);   // inward normal points planetward = ceiling
    const ccBot = cv2._caveColor(100, 0, 0, 1, 0, 0, 100);    // inward normal points outward = floor
    ok('cave voxels: floor dark, ceiling spice-coloured',
       ccTop[0] > ccTop[1] && ccTop[1] > ccTop[2] && ccTop[0] > 0.6 &&
       ccBot[0] < ccTop[0] * 0.5 && ccBot[1] < ccTop[1] * 0.5,
       'top=' + ccTop.map(x => x.toFixed(2)).join(',') + ' bottom=' + ccBot.map(x => x.toFixed(2)).join(','));
    ok('not every worm dive opens a surface passage',
       d.dives >= 3 && d.openDives >= 1 && d.sealedDives >= 1 &&
       d.openDives < d.dives,
       'dives=' + d.dives + ' open=' + d.openDives + ' sealed=' + d.sealedDives);
    const qq = {};
    let dynAir = false;
    for (const sg of d.segs) {
        const mid = new THREE.Vector3(sg.ax + sg.dx * 0.5, sg.ay + sg.dy * 0.5, sg.az + sg.dz * 0.5);
        cv2.query(mid, qq);
        if (qq.air > 3) { dynAir = true; break; }
    }
    ok('live tunnel has open SDF air inside', dynAir);
    const ent = d.entrances[0];
    if (ent) {
        cv2.query(ent.inside, qq);
        ok('open worm dive connects to the surface', qq.air > 0.5 && ent.r > 8,
           'air=' + qq.air.toFixed(2) + ' r=' + ent.r.toFixed(1));
    } else {
        ok('open worm dive connects to the surface', false, 'no open entrance');
    }
    const sv = d.sealed[0];
    if (sv) {
        const roof = sv.dir.clone().multiplyScalar(pl2.radiusAt(sv.dir) - 2);
        cv2.query(roof, qq);
        cv2.query(sv.center, {});
        const centreAir = cv2.query(sv.center, {}).air;
        ok('sealed worm dive has solid roof (no passage)', qq.air < -1 && centreAir > 3,
           'roofAir=' + qq.air.toFixed(2) + ' centreAir=' + centreAir.toFixed(2));
    } else {
        ok('sealed worm dive has solid roof (no passage)', false, 'no sealed dive');
    }
}

// ---- cave steering: no auto-turn, rider can steer both ways --------------
{
    const sys0 = cav.systems[0], pth = sys0.paths[0];
    const rideSteer = (steer) => {
        const i = 18;
        const P = pth.pts[i], P2 = pth.pts[i + 1], P0 = pth.pts[i - 1];
        const radial = P.clone().normalize();
        const head = P2.clone().sub(P0).normalize();
        head.addScaledVector(radial, -head.dot(radial)).normalize();
        const bottom = P.clone().addScaledVector(radial, -(sys0.R_T - 1.1));
        const q = cav.query(bottom, {});
        bike.pos.copy(bottom);
        bike.vel.copy(head).multiplyScalar(9);
        const up = new THREE.Vector3(q.nx, q.ny, q.nz);
        bike.up.copy(up); bike._upT = up.clone(); bike.heading.copy(head);
        bike.pitch = 0; bike.roll = 0; bike.lean = 0; bike.leanRate = 0; bike.pitchRate = 0; bike.yawRate = 0;
        bike.contacts = [true, true]; bike.lens = [CFG.SUS_REST, CFG.SUS_REST];
        bike.prevLens = [CFG.SUS_REST, CFG.SUS_REST]; bike.groundSm = [0, 0]; bike.wheelGy = [0, 0];
        bike.air = false; bike.airTime = 0; bike.crashed = false; bike.crashTimer = 0;
        bike._noCrash = 100; bike.groundTime = 0.3; bike._wasInCave = false; bike.inCave = false; bike.stuckTime = 0;
        const input = { throttle: 0.35, brake: 0, steer, lean: 0, hop: false, boost: 0 };
        let inC = 0, nan = false;
        for (let k = 0; k < 90; k++) {
            bike.update(1 / 60, input, weather, null);
            if (bike.inCave) inC++;
            if (!isFinite(bike.pos.x + bike.vel.length() + bike.heading.x)) nan = true;
        }
        const hd0 = head.clone().addScaledVector(radial, -head.dot(radial)).normalize();
        const hd2 = bike.heading.clone().addScaledVector(radial, -bike.heading.dot(radial)).normalize();
        const ang = Math.acos(Math.max(-1, Math.min(1, hd0.dot(hd2)))) * 180 / Math.PI;
        const side = new THREE.Vector3().crossVectors(radial, head);
        const signed = Math.atan2(hd2.dot(side), hd2.dot(hd0)) * 180 / Math.PI;
        return { ang, signed, inC, nan, crashed: bike.crashed };
    };
    const s0 = rideSteer(0), sp = rideSteer(1), sn = rideSteer(-1);
    ok('cave steering: bike does not turn by itself',
       s0.ang < 3 && s0.inC === 90 && !s0.nan,
       'no-steer turn=' + s0.ang.toFixed(1) + '° inCave=' + s0.inC);
    ok('cave steering: rider turns left/right',
       sp.ang > 25 && sn.ang > 25 && sp.signed * sn.signed < 0 && sp.inC === 90 && sn.inC === 90 &&
       !sp.nan && !sn.nan,
       '+' + sp.signed.toFixed(0) + '° / ' + sn.signed.toFixed(0) + '°');
}

// ---- cave fall: upside-down drop crashes and self-rights on the tube floor --
{
    const sysC = cav.systems[0], pathC = sysC.paths[0];
    const P = pathC.pts[18].clone(), radial = P.clone().normalize(), R = pathC.radii[18];
    const tang = pathC.pts[19].clone().sub(pathC.pts[17]).normalize();
    tang.addScaledVector(radial, -tang.dot(radial)).normalize();
    bike.pos.copy(P); bike.vel.set(0, 0, 0);
    const upset = radial.clone().multiplyScalar(-1);
    bike.up.copy(upset); bike._upT = upset.clone(); bike.heading.copy(tang);
    bike.pitch = Math.PI; bike.roll = 0; bike.lean = 0; bike.leanRate = 0;
    bike.pitchRate = 0; bike.yawRate = 0;
    bike.contacts = [false, false]; bike.lens = [CFG.SUS_MAX, CFG.SUS_MAX];
    bike.prevLens = [CFG.SUS_MAX, CFG.SUS_MAX]; bike.groundSm = [0, 0]; bike.wheelGy = [0, 0];
    bike.air = true; bike.airTime = 0.5; bike.crashed = false; bike.crashTimer = 0;
    bike._noCrash = 0; bike.groundTime = 0; bike._wasInCave = false; bike.inCave = false; bike.stuckTime = 0;
    bike.events.length = 0;
    let crashEv = false, crashedEver = false, nan = false;
    const inp = { throttle: 0, brake: 0, steer: 0, lean: 0, hop: false, boost: 0 };
    for (let k = 0; k < 300; k++) {
        bike.update(1 / 60, inp, weather, null);
        if (bike.crashed) crashedEver = true;
        if (bike.events.some(e => e.type === 'crash')) { crashEv = true; bike.events.length = 0; }
        if (!isFinite(bike.pos.x + bike.up.x + bike.pitch)) nan = true;
    }
    const qEnd = cav.query(bike.pos, {});
    const upDot = bike.up.dot(bike.pos.clone().normalize());
    ok('cave fall/flip: crash event fires and bike rights itself on the floor',
       crashEv && crashedEver && !bike.crashed && !nan &&
       upDot > 0.8 && qEnd.air > 0.7 && qEnd.air < 2.6,
       'crash=' + crashEv + ' finalUp·grav=' + upDot.toFixed(2) + ' air=' + qEnd.air.toFixed(2));
}

console.log('== RESULT: ' + pass + ' pass, ' + fail + ' fail ==');
process.exit(fail ? 1 : 0);
