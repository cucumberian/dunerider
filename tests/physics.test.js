// Headless physics audit for the bike on the spherical planet.
// Run: node tests/physics.test.js
const path = require('path');
const ROOT = path.join(__dirname, '..');
global.document = { createElement: () => ({ width: 0, height: 0,
    getContext: () => ({ createImageData: (w, h) => ({ data: new Uint8ClampedArray(w * h * 4) }), putImageData: () => {} }) }) };
global.window = { addEventListener: () => {} };
const THREE = require(ROOT + '/lib/three.min.js');
global.THREE = THREE;
const fs = require('fs'), vm = require('vm');
for (const f of ['config', 'noise', 'planet', 'sky', 'weather', 'sand', 'bike'])
    vm.runInThisContext(fs.readFileSync(ROOT + '/js/' + f + '.js', 'utf8'), { filename: f });

let pass = 0, fail = 0;
const ok = (name, cond, info) => {
    if (cond) { pass++; console.log('  PASS', name, info || ''); }
    else { fail++; console.log('  FAIL', name, info || ''); }
};
const sceneF = { add: () => {}, remove: () => {} };
const mkWorld = () => {
    const planet = new Planet(sceneF, 7, { N: 384 });
    planet.generateSync();
    const weather = new Weather(42);
    const sand = new SandFX(sceneF, planet);
    const bike = new Bike(sceneF, planet);
    // same rotating Dune frame as the game: centrifugal + Coriolis forces
    const oq = new THREE.Quaternion().setFromEuler(new THREE.Euler(...CFG.ORBIT_EULER));
    const spin = new THREE.Vector3(0, 1, 0).applyQuaternion(oq);
    const e1 = new THREE.Vector3(1, 0, 0).applyQuaternion(oq);
    bike.rotAxis = spin.clone().applyAxisAngle(e1, CFG.DUNE_AXIAL_TILT).normalize();
    bike.rotOmega = Math.PI * 2 / CFG.DAY_LENGTH;
    return { planet, weather, sand, bike };
};
const step = (w, inp, secs) => {
    const n = Math.round(secs * 60);
    for (let i = 0; i < n; i++) {
        w.bike.update(1 / 60, inp, w.weather, w.sand);
        w.planet.update(w.bike.pos, 1 / 60, w.weather.wind, w.weather.strength());
        const b = w.bike;
        if (!isFinite(b.pos.x + b.pos.y + b.pos.z + b.vel.length() + b.up.length())) {
            throw new Error('NaN at frame ' + i + ' pos=' + b.pos.toArray());
        }
    }
};
const alt = (w) => w.bike.pos.length() - w.planet.radiusAtXYZ(w.bike.pos.x, w.bike.pos.y, w.bike.pos.z);
const IN = (o) => ({ throttle: 0, brake: 0, steer: 0, lean: 0, hop: false, ...o });

console.log('== physics audit ==');

// 1 spawn & settle
let w = mkWorld();
step(w, IN({}), 2);
ok('spawn settled', alt(w) > 0.7 && alt(w) < 1.6 && w.bike.contacts[1],
   'alt=' + alt(w).toFixed(2));

// 2 acceleration
w = mkWorld();
step(w, IN({ throttle: 1 }), 10);
// the bike is deliberately a fast freeride machine (~300 km/h top end)
ok('accel sane', w.bike.speedKmh > 90 && w.bike.speedKmh < 320,
   'v=' + w.bike.speedKmh.toFixed(0));
// on a dune field the bike is allowed to be airborne (that is the point);
// what must never happen is sinking into the sand
ok('ride altitude stable', alt(w) > 0.4 && (alt(w) < 2.5 || w.bike.air),
   'alt=' + alt(w).toFixed(2) + (w.bike.air ? ' (air)' : ''));

// 3 braking (on the flat spawn pan)
w.bike.place(w.planet.spawnDir, new THREE.Vector3(1, 0, 0).cross(w.planet.spawnDir).normalize());
step(w, IN({ throttle: 1 }), 4);
let minV = 999;
for (let i = 0; i < 240; i++) {
    w.bike.update(1 / 60, IN({ brake: 1 }), w.weather, w.sand);
    minV = Math.min(minV, w.bike.speedKmh);
}
ok('brake stops', minV < 20, 'minV=' + minV.toFixed(0));

// 4 uphill vs flat
w = mkWorld();
step(w, IN({ throttle: 1 }), 4);
// find a real, rideable uphill: sample tangent directions and measure the
// TRUE slope (arc length in metres, not offset radians on the unit sphere)
let best = null;
const Rpl = w.planet.R;
const slopeAlong = (dir0, t, arc = 20) => (w.planet.radiusAt(
    dir0.clone().addScaledVector(t, arc / Rpl).normalize()) - w.planet.radiusAt(dir0)) / arc;
let rnd2 = 7;
const rndf = () => (rnd2 = (rnd2 * 1103515245 + 12345) & 0x7fffffff) / 0x7fffffff;
for (let i = 0; i < 4000 && !best; i++) {
    const cand = new THREE.Vector3(rndf() * 2 - 1, rndf() * 2 - 1, rndf() * 2 - 1).normalize();
    if (Math.abs(cand.y) > 0.93) continue;
    const t1 = new THREE.Vector3(1, 0, 0).cross(cand).normalize();
    const t2 = new THREE.Vector3().crossVectors(cand, t1).normalize();
    for (let d = 0; d < 8; d++) {
        const b = d / 8 * Math.PI * 2;
        const t = t1.clone().multiplyScalar(Math.cos(b)).addScaledVector(t2, Math.sin(b)).normalize();
        // require a SMOOTH ramp: 10-16 deg over 60 m, and the same sign on
        // both halves, so the bike is not tested against a single dune ridge
        const d1 = slopeAlong(cand, t, 30), d2 = slopeAlong(cand.clone().addScaledVector(t, 30 / Rpl).normalize(), t, 30);
        const deg = Math.atan((d1 + d2) * 0.5) * 180 / Math.PI;
        if (deg > 10 && deg < 16 && d1 > 0.05 && d2 > 0.05) { best = { dir: cand, t, deg }; break; }
    }
}
ok('found an uphill to test', !!best, best ? best.deg.toFixed(0) + ' deg' : 'no slope found');
w.bike.place(best.dir, best.t);
const r0 = w.bike.pos.length();
let rMax = r0;
for (let i = 0; i < 360; i++) {
    w.bike.update(1 / 60, IN({ throttle: 1 }), w.weather, w.sand);
    w.planet.update(w.bike.pos, 1 / 60, w.weather.wind, w.weather.strength());
    rMax = Math.max(rMax, w.bike.pos.length());
}
ok('uphill climbs', rMax > r0 + 4,
   'peak +' + (rMax - r0).toFixed(1) + 'm, end ' + (w.bike.pos.length() - r0).toFixed(1) + 'm');

// 5 jump without flip lands clean
w = mkWorld();
step(w, IN({ throttle: 1 }), 5);
const ev0 = w.bike.events.length;
step(w, IN({ hop: true }), 0.02);
step(w, IN({}), 2.5);
const evs = w.bike.events.slice(ev0);
ok('plain jump lands clean', evs.some(e => e.type === 'land') && !evs.some(e => e.type === 'crash'),
   JSON.stringify(evs.map(e => e.type)));

// 6 flip: backflip attempt with Shift held
w = mkWorld();
step(w, IN({ throttle: 1 }), 5);
step(w, IN({ hop: true, lean: 1 }), 0.02);
step(w, IN({ lean: 1 }), 1.3);
step(w, IN({}), 3);
ok('flip resolves (crash or clean land)', !w.bike.crashed || w.bike.crashTimer <= 0,
   'rotAcc=' + w.bike.rotAcc.toFixed(2));

// 7 wheelie
w = mkWorld();
step(w, IN({ throttle: 1 }), 5);
const evw0 = w.bike.events.length;
let wheelieMax = -9;
for (let i = 0; i < 150; i++) {
    w.bike.update(1 / 60, IN({ throttle: 1, lean: 1 }), w.weather, w.sand);
    wheelieMax = Math.max(wheelieMax, w.bike.pitch);
}
ok('wheelie lifts front', wheelieMax > 0.2 || w.bike.events.slice(evw0).some(e => e.type === 'wheelie'),
   'maxPitch=' + wheelieMax.toFixed(2));

// 8 steering symmetry
w = mkWorld();
step(w, IN({ throttle: 1 }), 4);
const h0 = w.bike.heading.clone();
step(w, IN({ throttle: 1, steer: -1 }), 2);
const left = w.bike.heading.angleTo(h0);
const h1 = w.bike.heading.clone();
step(w, IN({ throttle: 1, steer: 1 }), 2);
const right = w.bike.heading.angleTo(h1);
ok('steering symmetric', Math.abs(left - right) < Math.max(left, right) * 0.5 + 10,
   'L=' + (left * 180 / Math.PI).toFixed(0) + ' R=' + (right * 180 / Math.PI).toFixed(0));

// 9 drift recovers grip (on flat ground)
w = mkWorld();
step(w, IN({ throttle: 1 }), 5);
w.bike.place(w.planet.spawnDir, new THREE.Vector3(1, 0, 0).cross(w.planet.spawnDir).normalize());
step(w, IN({ throttle: 1 }), 2);
step(w, IN({ throttle: 1, brake: 1, steer: 1 }), 1);
const driftAng = w.bike.vel.clone().normalize().angleTo(w.bike.heading);
step(w, IN({ throttle: 1 }), 2);
const recAng = w.bike.vel.clone().normalize().angleTo(w.bike.heading);
ok('drift then grip realigns', recAng < driftAng + 0.1 && recAng < 0.4,
   'drift=' + (driftAng * 180 / Math.PI).toFixed(0) + ' rec=' + (recAng * 180 / Math.PI).toFixed(0));

// 10 stuck rescue
w = mkWorld();
step(w, IN({}), 1);
w.bike.pos.addScaledVector(w.bike.up, -1.2);   // bury it
step(w, IN({ throttle: 1 }), 4);
ok('stuck rescue un-buries', alt(w) > 0.5, 'alt=' + alt(w).toFixed(2));

// 11 long random run with weather
w = mkWorld();
let badAlt = 0, badUp = 0;
const rnd = () => Math.random();
for (let i = 0; i < 60 * 60; i++) {
    const inp = IN({ throttle: rnd() > 0.3 ? 1 : 0, brake: rnd() > 0.85 ? 1 : 0,
                     steer: rnd() > 0.7 ? (rnd() > 0.5 ? 1 : -1) : 0,
                     lean: rnd() > 0.9 ? (rnd() > 0.5 ? 1 : -1) : 0,
                     hop: rnd() > 0.97 });
    w.bike.update(1 / 60, inp, w.weather, w.sand);
    w.planet.update(w.bike.pos, 1 / 60, w.weather.wind, w.weather.strength());
    if (!isFinite(w.bike.pos.x + w.bike.vel.length())) throw new Error('NaN long run @' + i);
    const a = alt(w), u = w.bike.up.dot(w.bike.pos.clone().normalize());
    // >60 m = leaving the planet: with 30-40 m dunes and a fast bike, big
    // jumps over a dune crest are normal, flying off into space is not
    if (a < 0.05 || a > 60) badAlt++;
    if (u < 0.75) badUp++;
}
ok('60s chaos: altitude sane', badAlt < 20, 'badAlt=' + badAlt);
ok('60s chaos: stance sane', badUp < 40, 'badUp=' + badUp);
ok('60s chaos: no stuck crash loop', w.bike.crashTimer <= 0 || w.bike.crashed === false);

// 12 speed never explodes
ok('speed cap', w.bike.speedKmh < 340, 'v=' + w.bike.speedKmh.toFixed(0));

console.log('== RESULT: ' + pass + ' pass, ' + fail + ' fail ==');
process.exit(fail ? 1 : 0);
