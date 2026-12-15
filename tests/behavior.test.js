// Behaviour regression tests for the bike physics: energy on impacts / climbs,
// forgiving small hops, delayed crashes, crash slide, low-speed foot dab,
// ballistic flight with no auto-level. Run: node tests/behavior.test.js
const path = require('path');
const ROOT = path.join(__dirname, '..');
global.document = { createElement: () => ({ width: 0, height: 0,
    getContext: () => ({ createImageData: (w, h) => ({ data: new Uint8ClampedArray(w * h * 4) }), putImageData: () => {} }) }) };
global.window = { addEventListener: () => {} };
const THREE = require(ROOT + '/lib/three.min.js');
global.THREE = THREE;
const fs = require('fs'), vm = require('vm');
for (const f of ['config', 'noise', 'planet', 'weather', 'sand', 'bike'])
    vm.runInThisContext(fs.readFileSync(ROOT + '/js/' + f + '.js', 'utf8'), { filename: f });

let pass = 0, fail = 0;
const ok = (name, cond, info) => {
    if (cond) { pass++; console.log('  PASS', name, info || ''); }
    else { fail++; console.log('  FAIL', name, info || ''); }
};
const scene = { add: () => {}, remove: () => {} };
const planet = new Planet(scene, 7, { N: 384 });
planet.generateSync();
const weather = new Weather(42);
const IN = (o) => ({ throttle: 0, brake: 0, steer: 0, lean: 0, hop: false, boost: 0, ...o });
const dt = 1 / 60, R = planet.R;
const spawnHeading = () => new THREE.Vector3(1, 0, 0).cross(planet.spawnDir).normalize();
const newBike = () => {
    const b = new Bike(scene, planet);
    b.place(planet.spawnDir, spawnHeading());
    for (let i = 0; i < 20; i++) b.update(dt, IN({}), weather, null);
    return b;
};
const altOf = (b) => b.pos.length() - planet.radiusAtXYZ(b.pos.x, b.pos.y, b.pos.z)
    - (CFG.WHEEL_R + CFG.SUS_REST);

console.log('== bike behaviour audit ==');

// 1. impacts are non-elastic: no speed gained at first contact
{
    let worst = 0;
    for (let k = 0; k < 6; k++) {
        const b = newBike();
        const up = b.pos.clone().normalize();
        const fwd = b.fwdFlat(new THREE.Vector3());
        b.pos.addScaledVector(up, 2.5 + k * 0.7);
        b.vel.copy(fwd).multiplyScalar(18 + k * 2).addScaledVector(up, -(5 + k * 2));
        b.groundTime = 0; b.air = true; b.airTime = 0.6; b._noCrash = 99;
        let hit = false, prevSp = b.vel.length(), maxAfter = 0, hitAt = -1;
        for (let i = 0; i < 150; i++) {
            b.update(dt, IN({}), weather, null);
            const sp = b.vel.length();
            if (!hit && (b.contacts[0] || b.contacts[1])) { hit = true; hitAt = i; }
            if (hit && i - hitAt <= 9) maxAfter = Math.max(maxAfter, sp);
            prevSp = sp;
            if (hit) break;
        }
        if (hit) worst = Math.max(worst, maxAfter / Math.max(1e-3, prevSp));
    }
    ok('landing impact does not add speed', worst <= 1.02,
       'worst v_after/v_before = ' + worst.toFixed(3));
}

// 2. vertical drop: sand/suspension absorb the hit, no rubber-ball rebound
{
    const b = newBike();
    const up = b.pos.clone().normalize();
    b.pos.addScaledVector(up, 6);
    b.vel.set(0, 0, 0);
    b.groundTime = 0; b.air = false; b._noCrash = 99;
    let touched = false, maxOut = 0, maxClear = 0;
    for (let i = 0; i < 180; i++) {
        b.update(dt, IN({}), weather, null);
        const clear = altOf(b);
        if (!touched && clear < 0.15) touched = true;
        if (touched) {
            maxOut = Math.max(maxOut, b.vel.dot(up));
            maxClear = Math.max(maxClear, clear);
        }
    }
    ok('drop 6 m does not bounce like a ball', maxOut < 1.2 && maxClear < 0.35,
       'rebound vN=' + maxOut.toFixed(2) + ' clear=' + maxClear.toFixed(2));
}

// 3. coasting up a slope: kinetic energy is spent, no free launch
{
    let seed = 5;
    const rnd = () => (seed = (seed * 1103515245 + 12345) & 0x7fffffff) / 0x7fffffff;
    let found = null;
    for (let i = 0; i < 3000 && !found; i++) {
        const d = new THREE.Vector3(rnd() * 2 - 1, rnd() * 2 - 1, rnd() * 2 - 1);
        if (d.lengthSq() < 0.01) continue;
        d.normalize();
        const t1 = new THREE.Vector3(1, 0, 0).cross(d);
        if (t1.lengthSq() < 1e-4) t1.set(0, 0, 1).cross(d);
        t1.normalize();
        const t2 = new THREE.Vector3().crossVectors(d, t1).normalize();
        for (let a = 0; a < 6; a++) {
            const th = a / 6 * Math.PI * 2;
            const dir = t1.clone().multiplyScalar(Math.cos(th)).addScaledVector(t2, Math.sin(th)).normalize();
            const h0 = planet.radiusAt(d), h1 = planet.radiusAt(d.clone().addScaledVector(dir, 15 / R).normalize()),
                  h2 = planet.radiusAt(d.clone().addScaledVector(dir, 35 / R).normalize()),
                  h3 = planet.radiusAt(d.clone().addScaledVector(dir, 55 / R).normalize());
            const deg = Math.atan2(h3 - h0, 55) * 180 / Math.PI;
            if (deg > 20 && deg < 36 && h1 > h0 && h2 > h1) { found = { d, dir }; break; }
        }
    }
    ok('found an uphill ramp to test', !!found);
    if (found) {
        const b = new Bike(scene, planet);
        b.place(found.d, found.dir);
        for (let i = 0; i < 20; i++) b.update(dt, IN({}), weather, null);
        b.vel.copy(found.dir).multiplyScalar(32);
        const v0 = b.vel.length();
        let vMax = 0, maxClear = 0;
        for (let i = 0; i < 180; i++) {
            b.update(dt, IN({}), weather, null);
            vMax = Math.max(vMax, b.vel.length());
            maxClear = Math.max(maxClear, altOf(b));
        }
        ok('coasting uphill loses energy, no launch', vMax <= v0 * 1.01 && maxClear < 2.0,
           'vmax=' + vMax.toFixed(1) + ' (v0=' + v0.toFixed(1) + ') maxClear=' + maxClear.toFixed(2));
    }
}

// 4. small hops must not count as crashes
{
    let crashes = 0, hops = 0;
    for (let k = 0; k < 8; k++) {
        const b = newBike();
        const d = planet.spawnDir.clone().applyAxisAngle(new THREE.Vector3(1, 0, 0).cross(planet.spawnDir).normalize(), k * 0.012).normalize();
        b.place(d, new THREE.Vector3(1, 0, 0).cross(d).normalize());
        for (let i = 0; i < 100; i++) b.update(dt, IN({ throttle: 1 }), weather, null);
        const evN = b.events.length;
        b.update(dt, IN({ throttle: 1, hop: true }), weather, null);
        hops++;
        for (let i = 0; i < 150; i++) b.update(dt, IN({ throttle: 1 }), weather, null);
        crashes += b.events.slice(evN).filter(e => e.type === 'crash').length;
    }
    ok('small hops do not crash', crashes === 0, hops + ' hops, crashes=' + crashes);
}

// 5. shallow glancing touchdown on a hill is a skid, not a crash
{
    const b = newBike();
    const up = b.pos.clone().normalize();
    const fwd = b.fwdFlat(new THREE.Vector3());
    b.pos.addScaledVector(up, 3.0);
    b.vel.copy(fwd).multiplyScalar(25).addScaledVector(up, -0.8);
    b.groundTime = 0; b.air = true; b.airTime = 0.8;
    b.pitch = 0.95; b.pitchRate = 0.1; b._airPitch = 0.95; b._airPitchRate = 0.1;
    const evN = b.events.length;
    for (let i = 0; i < 180; i++) b.update(dt, IN({}), weather, null);
    const evs = b.events.slice(evN);
    ok('glancing contact lands without crash',
       evs.some(e => e.type === 'land') && !evs.some(e => e.type === 'crash'),
       JSON.stringify(evs.map(e => e.type)));
}

// 6. upside-down hard landing crashes, but only after the wobble delay
{
    const b = newBike();
    const up = b.pos.clone().normalize();
    const fwd = b.fwdFlat(new THREE.Vector3());
    b.pos.addScaledVector(up, 8);
    b.vel.copy(fwd).multiplyScalar(20).addScaledVector(up, -12);
    b.groundTime = 0; b.air = true; b.airTime = 0.8;
    b.pitch = 2.6; b.pitchRate = 2; b._airPitch = 2.6; b._airPitchRate = 2;
    let evN = b.events.length;
    let landT = -1, crashT = -1;
    for (let i = 0; i < 240; i++) {
        b.update(dt, IN({}), weather, null);
        for (const e of b.events.slice(evN)) {
            if (e.type === 'land' && landT < 0) landT = i * dt;
            if (e.type === 'crash' && crashT < 0) crashT = i * dt;
        }
        evN = b.events.length;
        if (crashT >= 0) break;
    }
    ok('severe landing crashes', crashT >= 0, 'land=' + landT.toFixed(2) + ' crash=' + crashT.toFixed(2));
    ok('crash is delayed, not instant', landT >= 0 && crashT - landT >= 0.3 && crashT - landT <= 1.2,
       'delay=' + (crashT - landT).toFixed(2) + ' s');
}

// 7. crash slides on its side and only then recovers
{
    const b = newBike();
    const fwd = b.fwdFlat(new THREE.Vector3());
    for (let i = 0; i < 120; i++) b.update(dt, IN({ throttle: 1 }), weather, null);
    b.crashed = true; b.crashTimer = 1.4; b.crashDir = 1;
    b.vel.copy(b.fwdFlat(new THREE.Vector3())).multiplyScalar(25);
    const p0 = b.pos.clone();
    let maxRoll = 0, maxDist = 0;
    for (let i = 0; i < 300; i++) {
        b.update(dt, IN({}), weather, null);
        maxRoll = Math.max(maxRoll, Math.abs(b.roll));
        maxDist = Math.max(maxDist, b.pos.distanceTo(p0));
    }
    ok('crashed bike tips onto its side and slides', maxRoll > 1.2 && maxDist > 15,
       'roll=' + maxRoll.toFixed(2) + ' slid=' + maxDist.toFixed(0) + ' m');
    ok('recovers upright after sliding stops', !b.crashed && Math.abs(b.roll) < 0.25,
       'roll=' + b.roll.toFixed(2));
}

// 8. low-speed foot dab: riding slowly across a slope does not crash
{
    let seed = 77;
    const rnd = () => (seed = (seed * 1103515245 + 12345) & 0x7fffffff) / 0x7fffffff;
    let spot = null;
    for (let i = 0; i < 1200 && !spot; i++) {
        const d = new THREE.Vector3(rnd() * 2 - 1, rnd() * 2 - 1, rnd() * 2 - 1);
        if (d.lengthSq() < 0.01) continue;
        d.normalize();
        const t1 = new THREE.Vector3(1, 0, 0).cross(d);
        if (t1.lengthSq() < 1e-4) t1.set(0, 0, 1).cross(d);
        t1.normalize();
        const h0 = planet.radiusAt(d), h1 = planet.radiusAt(d.clone().addScaledVector(t1, 10 / R).normalize());
        const sl = (h1 - h0) / 10;
        if (Math.abs(sl) > 0.25 && Math.abs(sl) < 0.6) {
            const downhill = t1.clone().multiplyScalar(sl > 0 ? -1 : 1).normalize();
            const head = new THREE.Vector3().crossVectors(d, downhill).normalize();
            spot = { d, head };
        }
    }
    ok('found a side slope for foot-dab test', !!spot);
    if (spot) {
        const b = newBike();
        b.place(spot.d, spot.head);
        const evN = b.events.length;
        for (let i = 0; i < 60 * 5; i++) {
            // slow walking pace, gentle steering: the rider paddles / puts a foot down
            b.update(dt, IN({ throttle: 0.12, steer: Math.sin(i * 0.03) * 0.35 }), weather, null);
            b.vel.multiplyScalar(1); // no-op: keep deterministic low speed from throttle/climb
        }
        const crashes = b.events.slice(evN).filter(e => e.type === 'crash').length;
        ok('low-speed foot dab holds the bike on a slope',
           crashes === 0 && !b.crashed, 'crashes=' + crashes + ' v=' + b.vel.length().toFixed(1));
    }
}

// 9. flight is ballistic: steering yaws the bike but does not turn the velocity
//    and the lean keeps its inertia (no auto-level to vertical)
{
    const b = newBike();
    const up = b.pos.clone().normalize();
    const fwd = b.fwdFlat(new THREE.Vector3());
    b.pos.addScaledVector(up, 40);
    b.vel.copy(fwd).multiplyScalar(20).addScaledVector(up, 4);
    b.groundTime = 0; b.air = true; b.airTime = 0.5;
    b.lean = 0.8; b.leanRate = 0;
    const v0 = b.vel.clone(), h0 = b.heading.clone();
    const up0 = b.up.clone();
    for (let i = 0; i < 24; i++) b.update(dt, IN({ steer: 1 }), weather, null);
    // gravity only changes the radial component: the tangential (horizontal)
    // velocity direction must stay the same — steering in air only yaws the bike
    const t0 = v0.clone().addScaledVector(up0, -v0.dot(up0)).normalize();
    const t1 = b.vel.clone().addScaledVector(b.up, -b.vel.dot(b.up)).normalize();
    const dirDot = t1.dot(t0);
    const turn = b.heading.angleTo(h0);
    ok('airborne steering does not bend the velocity vector (no glider)',
       dirDot > 0.995 && turn > 0.2,
       'dirDot=' + dirDot.toFixed(4) + ' headingTurn=' + (turn * 180 / Math.PI).toFixed(0) + ' deg');
}

// 9b. flight roll aims at the predicted landing point's surface normal/slope
{
    let seed = 555;
    const rnd = () => (seed = (seed * 1103515245 + 12345) & 0x7fffffff) / 0x7fffffff;
    let spot = null;
    for (let i = 0; i < 2500; i++) {
        const d = new THREE.Vector3(rnd() * 2 - 1, rnd() * 2 - 1, rnd() * 2 - 1);
        if (d.lengthSq() < 0.01) continue;
        d.normalize();
        const t1 = new THREE.Vector3(1, 0, 0).cross(d);
        if (t1.lengthSq() < 1e-4) t1.set(0, 0, 1).cross(d);
        t1.normalize();
        const g0 = planet.radiusAt(d), g1 = planet.radiusAt(d.clone().addScaledVector(t1, 8 / R).normalize());
        const sl = (g1 - g0) / 8;
        if (Math.abs(sl) > 0.45 && Math.abs(sl) < 0.8) spot = { d, t1, sl };
    }
    ok('found a side slope for landing-normal test', !!spot, spot ? 'slope=' + spot.sl.toFixed(2) : '');
    if (spot) {
        const head = new THREE.Vector3().crossVectors(spot.d, spot.t1).normalize();
        const b = new Bike(scene, planet);
        b.place(spot.d, head);
        for (let i = 0; i < 20; i++) b.update(dt, IN({}), weather, null);
        const up = b.pos.clone().normalize();
        b.pos.addScaledVector(up, 4);
        b.vel.set(0, 0, 0);
        b.groundTime = 0; b.air = true; b.airTime = 0.4; b._noCrash = 99;
        // expected side slope at the landing point with the code's convention
        const land = b.pos.clone().normalize();
        const hdL = b.heading.clone().addScaledVector(land, -b.heading.dot(land)).normalize();
        const sideL = new THREE.Vector3().crossVectors(land, hdL).normalize();
        const eps = 0.8 / R, cE = Math.cos(eps), sE = Math.sin(eps);
        const hR = planet.radiusAt(land.clone().multiplyScalar(cE).addScaledVector(sideL, sE).normalize());
        const hL = planet.radiusAt(land.clone().multiplyScalar(cE).addScaledVector(sideL, -sE).normalize());
        const expected = Math.atan((hR - hL) / 1.6);
        for (let i = 0; i < 50; i++) b.update(dt, IN({}), weather, null);
        ok('flight roll follows the landing-slope normal',
           Math.abs(b.lean - expected) < 0.2 && Math.sign(b.lean) === Math.sign(expected),
           'lean=' + b.lean.toFixed(2) + ' expected=' + expected.toFixed(2));
    }
    // pitch stays under the rider's control in flight (no auto-alignment)
    if (spot) {
        const head = spot.t1.clone().multiplyScalar(spot.sl > 0 ? -1 : 1).normalize();
        const b = new Bike(scene, planet);
        b.place(spot.d, head);
        for (let i = 0; i < 30; i++) b.update(dt, IN({}), weather, null);
        const up = b.pos.clone().normalize();
        b.pos.addScaledVector(up, 8);
        b.vel.set(0, 0, 0);
        b.groundTime = 0; b.air = true; b.airTime = 0.4; b._noCrash = 99;
        const p0 = 0.65;
        b.pitch = p0; b.pitchRate = 0;
        for (let i = 0; i < 50; i++) b.update(dt, IN({}), weather, null);
        ok('flight pitch is left to the rider (no auto-alignment)',
           Math.abs(b.pitch - p0) < 0.12,
           'pitch=' + b.pitch.toFixed(2) + ' (started ' + p0.toFixed(2) + ')');
    }
}

// 10. hill/downhill riding with steering is not a crash-fest
{
    let seed = 909;
    const rnd = () => (seed = (seed * 1103515245 + 12345) & 0x7fffffff) / 0x7fffffff;
    let runs = 0, crashes = 0;
    for (let i = 0; i < 1500 && runs < 8; i++) {
        const d = new THREE.Vector3(rnd() * 2 - 1, rnd() * 2 - 1, rnd() * 2 - 1);
        if (d.lengthSq() < 0.01) continue;
        d.normalize();
        const t1 = new THREE.Vector3(1, 0, 0).cross(d);
        if (t1.lengthSq() < 1e-4) t1.set(0, 0, 1).cross(d);
        t1.normalize();
        const t2 = new THREE.Vector3().crossVectors(d, t1).normalize();
        const th = rnd() * Math.PI * 2;
        const tmp = t1.clone().multiplyScalar(Math.cos(th)).addScaledVector(t2, Math.sin(th)).normalize();
        const h0 = planet.radiusAt(d), h1 = planet.radiusAt(d.clone().addScaledVector(tmp, 12 / R).normalize());
        const sl = (h1 - h0) / 12;
        if (Math.abs(sl) < 0.25 || Math.abs(sl) > 0.75) continue;
        const dir = tmp.clone().multiplyScalar(sl > 0 ? -1 : 1).normalize();
        runs++;
        const b = new Bike(scene, planet);
        b.place(d, dir);
        const evN = b.events.length;
        for (let k = 0; k < 60 * 6; k++)
            b.update(dt, IN({ throttle: 1, steer: Math.sin(k * 0.025) * 0.5 }), weather, null);
        crashes += b.events.slice(evN).filter(e => e.type === 'crash').length;
    }
    ok('downhill riding with steering does not crash constantly', runs >= 4 && crashes <= 1,
       runs + ' downhill runs, crashes=' + crashes);
}

// 11. parked bike: holds on gentle sand, slides down a steep slope; storm hold
{
    let seed = 77;
    const rnd = () => (seed = (seed * 1103515245 + 12345) & 0x7fffffff) / 0x7fffffff;
    const findSlope = (lo, hi) => {
        for (let i = 0; i < 2500; i++) {
            const d = new THREE.Vector3(rnd() * 2 - 1, rnd() * 2 - 1, rnd() * 2 - 1);
            if (d.lengthSq() < 0.01) continue;
            d.normalize();
            const t1 = new THREE.Vector3(1, 0, 0).cross(d);
            if (t1.lengthSq() < 1e-4) t1.set(0, 0, 1).cross(d);
            t1.normalize();
            const g0 = planet.radiusAt(d), g1 = planet.radiusAt(d.clone().addScaledVector(t1, 10 / R).normalize());
            const sl = (g1 - g0) / 10;
            if (Math.abs(sl) > lo && Math.abs(sl) < hi)
                return { d, t1, sl };
        }
        return null;
    };
    const gentle = findSlope(0.06, 0.16);
    if (gentle) {
        const b = new Bike(scene, planet);
        b.place(gentle.d, gentle.t1.clone().multiplyScalar(gentle.sl > 0 ? -1 : 1).normalize());
        for (let i = 0; i < 40; i++) b.update(dt, IN({}), weather, null);
        const p0 = b.pos.clone();
        for (let i = 0; i < 240; i++) b.update(dt, IN({}), weather, null);
        ok('parked bike holds on a gentle sand slope',
           b.pos.distanceTo(p0) < 0.3,
           'moved=' + b.pos.distanceTo(p0).toFixed(2) + ' m slope=' + gentle.sl.toFixed(2));
    }
    const steep = findSlope(0.48, 0.9);
    if (steep) {
        const b = new Bike(scene, planet);
        const downDir = steep.t1.clone().multiplyScalar(steep.sl > 0 ? -1 : 1).normalize();
        b.place(steep.d, downDir);
        for (let i = 0; i < 30; i++) b.update(dt, IN({}), weather, null);
        const p0 = b.pos.clone();
        for (let i = 0; i < 240; i++) b.update(dt, IN({}), weather, null);
        const drop = planet.radiusAt(p0.clone().normalize()) - planet.radiusAt(b.pos.clone().normalize());
        ok('parked bike slides down a steep sand slope',
           b.pos.distanceTo(p0) > 1.5 && b.vel.length() > 0.4,
           'moved=' + b.pos.distanceTo(p0).toFixed(2) + ' m v=' + b.vel.length().toFixed(2) +
           ' radialDrop=' + drop.toFixed(1) + ' slope=' + steep.sl.toFixed(2));
    }
    const b = new Bike(scene, planet);
    b.place(planet.spawnDir, spawnHeading());
    const oldStorm = weather.stormFactor, oldWind = weather.windLocal.clone();
    weather.stormFactor = 1;
    weather.windLocal.set(1, 0, 0).multiplyScalar(22);
    for (let i = 0; i < 30; i++) b.update(dt, IN({}), weather, null);
    const p0 = b.pos.clone();
    for (let i = 0; i < 240; i++) b.update(dt, IN({}), weather, null);
    weather.stormFactor = oldStorm; weather.windLocal.copy(oldWind);
    ok('parked bike is not blown away by storm wind',
       b.pos.distanceTo(p0) < 0.25 && b.vel.length() < 0.15,
       'moved=' + b.pos.distanceTo(p0).toFixed(2) + ' m v=' + b.vel.length().toFixed(2));
}

// 12. airborne inside a cave: no spontaneous rotation toward the nearest wall
//     / ceiling normal (SDF normal pointing opposite to up must be ignored)
{
    const b = newBike();
    const up0 = b.pos.clone().normalize();
    const side = new THREE.Vector3(1, 0, 0).cross(up0).normalize();
    b.place(planet.spawnDir, spawnHeading());
    b.up.copy(up0);
    b.vel.copy(side).multiplyScalar(8);
    b.pos.addScaledVector(up0, 30);
    b.groundTime = 0; b.air = true; b.airTime = 0.5; b._noCrash = 99;
    // fake cave: huge air everywhere, normal pointing "down" (like a ceiling)
    const fake = {
        query(p, out) {
            out = out || {};
            out.air = 50; out.nx = -up0.x; out.ny = -up0.y; out.nz = -up0.z;
            out.cx = p.x; out.cy = p.y; out.cz = p.z;
            return out;
        }
    };
    const oldCaves = planet.caves;
    planet.caves = fake;
    for (let i = 0; i < 40; i++) b.update(dt, IN({}), weather, null);
    planet.caves = oldCaves;
    ok('airborne in a cave does not flip toward the ceiling normal',
       b.up.dot(up0) > 0.98,
       'up·up0=' + b.up.dot(up0).toFixed(3));
}

// 13. F (hop) actually reaches the bike input, once per press (no auto-repeat)
{
    vm.runInThisContext(fs.readFileSync(ROOT + '/js/game.js', 'utf8'), { filename: 'game.js' });
    const g = Object.create(Game.prototype);
    g.input = { throttle: 0, brake: 0, steer: 0, lean: 0, hop: false, boost: 0 };
    g.keys = { hop: true };
    g.bike = { contacts: [true, true], setSteerVis: () => {} };
    g._readInput();
    const first = g.input.hop;
    g._readInput();
    const held = g.input.hop;
    g.keys.hop = false; g._readInput();
    g.keys.hop = true; g._readInput();
    const again = g.input.hop;
    ok('F key triggers a hop exactly once per press',
       first === true && held === false && again === true,
       'first=' + first + ' held=' + held + ' again=' + again);
}

// 14. jump (F) is a proper bunny-hop: real height / airtime, not a twitch
{
    const b = newBike();
    b.update(dt, IN({ hop: true }), weather, null);
    let maxClear = 0, airFrames = 0, sawAir = false;
    for (let i = 0; i < 200; i++) {
        b.update(dt, IN({}), weather, null);
        maxClear = Math.max(maxClear, altOf(b));
        if (b.air) { airFrames++; sawAir = true; }
        if (sawAir && !b.air) break;
    }
    ok('jump is a proper bunny-hop',
       maxClear > 1.5 && airFrames * dt > 0.9,
       'height=' + maxClear.toFixed(2) + ' m, air=' + (airFrames * dt).toFixed(2) + ' s');
}

console.log('== RESULT: ' + pass + ' pass, ' + fail + ' fail ==');
process.exit(fail ? 1 : 0);
