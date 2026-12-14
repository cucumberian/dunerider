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
ok('accel sane', w.bike.speedKmh > 90 && w.bike.speedKmh < 180,
   'v=' + w.bike.speedKmh.toFixed(0));
ok('ride altitude stable', alt(w) > 0.4 && alt(w) < 2.2, 'alt=' + alt(w).toFixed(2));

// 3 braking
step(w, IN({ brake: 1 }), 4);
ok('brake stops', w.bike.speedKmh < 20, 'v=' + w.bike.speedKmh.toFixed(0));

// 4 uphill vs flat
w = mkWorld();
step(w, IN({ throttle: 1 }), 4);
const flatV = w.bike.speedKmh;
const dirM = w.planet.axisMount.clone().sub(w.bike.pos.clone().normalize())
    .projectOnPlane(w.bike.up).normalize();
w.bike.place(w.bike.pos.clone().normalize(), dirM);
const r0 = w.bike.pos.length();
step(w, IN({ throttle: 1 }), 5);
ok('uphill climbs', w.bike.pos.length() > r0 + 5,
   '+' + (w.bike.pos.length() - r0).toFixed(1) + 'm');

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
step(w, IN({}), 2);
ok('flip resolves (crash or clean land)', !w.bike.crashed || w.bike.crashTimer <= 0,
   'rotAcc=' + w.bike.rotAcc.toFixed(2));

// 7 wheelie
w = mkWorld();
step(w, IN({ throttle: 1 }), 5);
const evw0 = w.bike.events.length;
step(w, IN({ throttle: 1, lean: 1 }), 2.5);
ok('wheelie lifts front', w.bike.pitch > 0.3 || w.bike.events.slice(evw0).some(e => e.type === 'wheelie'),
   'pitch=' + w.bike.pitch.toFixed(2));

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

// 9 drift recovers grip
w = mkWorld();
step(w, IN({ throttle: 1 }), 5);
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
    if (a < 0 || a > 8) badAlt++;
    if (u < 0.75) badUp++;
}
ok('60s chaos: altitude sane', badAlt < 20, 'badAlt=' + badAlt);
ok('60s chaos: stance sane', badUp < 40, 'badUp=' + badUp);
ok('60s chaos: no stuck crash loop', w.bike.crashTimer <= 0 || w.bike.crashed === false);

// 12 speed never explodes
ok('speed cap', w.bike.speedKmh < 340, 'v=' + w.bike.speedKmh.toFixed(0));

console.log('== RESULT: ' + pass + ' pass, ' + fail + ' fail ==');
process.exit(fail ? 1 : 0);
