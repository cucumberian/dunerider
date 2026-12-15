// Headless audit for the small neural bike behaviour model (js/bikenn.js).
// Run: node tests/bikenn.test.js
const path = require('path');
const ROOT = path.join(__dirname, '..');
global.document = { createElement: () => ({ width: 0, height: 0,
    getContext: () => ({ createImageData: (w, h) => ({ data: new Uint8ClampedArray(w * h * 4) }), putImageData: () => {} }) }) };
global.window = { addEventListener: () => {} };
const THREE = require(ROOT + '/lib/three.min.js');
global.THREE = THREE;
const fs = require('fs'), vm = require('vm');
for (const f of ['config', 'noise', 'planet', 'weather', 'bike', 'bikenn'])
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
const bike = new Bike(scene, planet);
const nn = new BikeNN();
const dt = 1 / 60, HSTEPS = 24, IDLE = { throttle: 0, brake: 0, steer: 0, lean: 0, hop: false, boost: 0 };
let seed = 1234567;
const rnd = () => (seed = (seed * 1103515245 + 12345) & 0x7fffffff) / 0x7fffffff;

console.log('== bike neural behaviour model audit ==');
ok('network weights present', nn.w.W1.length === BikeNN.NHID * BikeNN.NIN &&
   nn.w.W2.length === BikeNN.NOUT * BikeNN.NHID,
   'nin=' + BikeNN.NIN + ' hid=' + BikeNN.NHID);
ok('prediction is finite', (() => {
    bike.place(planet.spawnDir, new THREE.Vector3(1, 0, 0).cross(planet.spawnDir).normalize());
    for (let i = 0; i < 10; i++) bike.update(dt, IDLE, weather, null);
    const p = nn.predict(bike, planet, IDLE);
    return p && isFinite(p.speed + p.alt + p.pitch + p.pitchRate + p.pCrashed);
})());

// fresh simulation (not training data): 0.4 s-ahead accuracy
const errs = [[], [], [], [], [], []];
let n = 0, airOK = 0, crashOK = 0;
for (let ep = 0; ep < 36; ep++) {
    const dir = new THREE.Vector3(rnd() * 2 - 1, rnd() * 2 - 1, rnd() * 2 - 1);
    if (dir.lengthSq() < 0.01) { ep--; continue; }
    dir.normalize();
    let h = new THREE.Vector3(1, 0, 0).cross(dir);
    if (h.lengthSq() < 1e-4) h = new THREE.Vector3(0, 0, 1).cross(dir);
    h.normalize().applyAxisAngle(dir, rnd() * Math.PI * 2);
    bike.place(dir, h);
    for (let i = 0; i < 18; i++) bike.update(dt, IDLE, weather, null);
    for (let b = 0; b < 16; b++) {
        const r = rnd();
        const inp = { throttle: r < 0.75 ? 1 : 0, brake: r > 0.85 ? 1 : 0,
                      steer: (rnd() * 2 - 1) * (r < 0.5 ? 0.4 : 1),
                      lean: (rnd() * 2 - 1) * (r < 0.6 ? 0.2 : 1),
                      hop: rnd() < 0.12, boost: r > 0.5 && r < 0.65 ? 1 : 0 };
        const p = nn.predict(bike, planet, inp);
        for (let s = 0; s < HSTEPS; s++) { bike.update(dt, inp, weather, null); inp.hop = false; }
        const g = planet.radiusAtXYZ(bike.pos.x, bike.pos.y, bike.pos.z);
        const act = {
            speed: bike.vel.length(), vRad: bike.vel.dot(bike.up),
            alt: bike.pos.length() - g - (CFG.WHEEL_R + CFG.SUS_REST),
            pitch: bike.pitch, pitchRate: bike.pitchRate, yawRate: bike.yawRate,
            air: bike.air ? 1 : 0, crash: bike.crashed ? 1 : 0,
        };
        errs[0].push(Math.abs(p.speed - act.speed)); errs[1].push(Math.abs(p.vRad - act.vRad));
        errs[2].push(Math.abs(p.alt - act.alt)); errs[3].push(Math.abs(p.pitch - act.pitch));
        errs[4].push(Math.abs(p.pitchRate - act.pitchRate)); errs[5].push(Math.abs(p.yawRate - act.yawRate));
        if ((p.air > 0.5) === (act.air > 0.5)) airOK++;
        if ((p.crashed > 0.5) === (act.crash > 0.5)) crashOK++;
        n++;
        if (bike.crashed) break;
    }
}
const mean = (a) => a.reduce((x, y) => x + y, 0) / Math.max(1, a.length);
const mae = errs.map(mean);
ok('speed prediction', mae[0] < 7, 'MAE ' + mae[0].toFixed(2) + ' m/s');
ok('clearance prediction', mae[2] < 1.2, 'MAE ' + mae[2].toFixed(2) + ' m');
ok('pitch prediction', mae[3] < 0.6, 'MAE ' + mae[3].toFixed(3) + ' rad');
ok('airborne classification', airOK / n > 0.85, (100 * airOK / n).toFixed(1) + '%');
ok('crash classification', crashOK / n > 0.93, (100 * crashOK / n).toFixed(1) + '%');

// model-predictive rider: the NN picks controls, real physics integrates
const brain = new BikeBrain(nn);
bike.place(planet.spawnDir, new THREE.Vector3(1, 0, 0).cross(planet.spawnDir).normalize());
let dist = 0, crashes = 0, evN = bike.events.length;
const prev = bike.pos.clone();
for (let i = 0; i < 60 * 15; i++) {
    const c = brain.control(bike, planet, dt);
    bike.update(dt, c, weather, null);
    if (!isFinite(bike.pos.x + bike.pos.y + bike.pos.z + bike.vel.length()))
        throw new Error('NaN in NN autopilot at frame ' + i);
    dist += bike.pos.distanceTo(prev); prev.copy(bike.pos);
    for (let e = evN; e < bike.events.length; e++) if (bike.events[e].type === 'crash') crashes++;
    evN = bike.events.length;
}
ok('NN rider keeps the bike moving', dist > 250, 'dist ' + dist.toFixed(0) + ' m in 15 s');
ok('NN rider does not crash-loop', crashes <= 3, 'crashes ' + crashes);

// slope riding: moderate side/downhill slopes should be rideable, and the
// NN rider should be at least as good as plain full throttle there
{
    let sd = 424242;
    const rr = () => (sd = (sd * 1103515245 + 12345) & 0x7fffffff) / 0x7fffffff;
    const R = planet.R;
    const gradAt = (d) => {
        const t1 = new THREE.Vector3(1, 0, 0).cross(d);
        if (t1.lengthSq() < 1e-4) t1.set(0, 0, 1).cross(d);
        t1.normalize();
        const t2 = new THREE.Vector3().crossVectors(d, t1).normalize();
        const g0 = planet.radiusAt(d);
        const g1 = planet.radiusAt(d.clone().addScaledVector(t1, 10 / R).normalize());
        const g2 = planet.radiusAt(d.clone().addScaledVector(t2, 10 / R).normalize());
        const sx = (g1 - g0) / 10, sy = (g2 - g0) / 10;
        return { t1, t2, sx, sy, mag: Math.hypot(sx, sy) };
    };
    const spots = [];
    for (let i = 0; i < 900 && spots.length < 4; i++) {
        const d = new THREE.Vector3(rr() * 2 - 1, rr() * 2 - 1, rr() * 2 - 1);
        if (d.lengthSq() < 0.01) continue;
        d.normalize();
        const g = gradAt(d);
        if (g.mag > 0.35 && g.mag < 0.6) spots.push({ d, g });
    }
    const run = (d, head, mode) => {
        bike.place(d, head);
        let dist = 0, crashes = 0, evN = bike.events.length;
        const prev = bike.pos.clone();
        for (let i = 0; i < 60 * 8; i++) {
            const inp = mode === 'nn' ? brain.control(bike, planet, dt)
                : { throttle: 1, brake: 0, steer: 0, lean: 0, hop: false, boost: 0 };
            bike.update(dt, inp, weather, null);
            dist += bike.pos.distanceTo(prev); prev.copy(bike.pos);
            for (let e = evN; e < bike.events.length; e++) if (bike.events[e].type === 'crash') crashes++;
            evN = bike.events.length;
        }
        return { dist, crashes };
    };
    let nc = 0, pc = 0, nd = 0, pd = 0;
    for (const { d, g } of spots) {
        const gvec = new THREE.Vector3().addScaledVector(g.t1, g.sx)
            .addScaledVector(g.t2, g.sy).normalize();
        const heads = [new THREE.Vector3().crossVectors(d, gvec).normalize(), gvec.clone().negate()];
        for (const h of heads) {
            const a = run(d, h, 'nn'), b = run(d, h, 'plain');
            nc += a.crashes; nd += a.dist; pc += b.crashes; pd += b.dist;
        }
    }
    ok('NN rider handles moderate slopes', nc <= pc + 2,
       'crashes NN ' + nc + ' vs plain ' + pc);
    ok('NN rider keeps speed on slopes', nd > pd * 0.75,
       'dist NN ' + nd.toFixed(0) + ' vs plain ' + pd.toFixed(0) + ' m');
}
console.log('== RESULT: ' + pass + ' pass, ' + fail + ' fail ==');
process.exit(fail ? 1 : 0);
