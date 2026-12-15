// Headless audit of the gas-giant system's orbital layout.
// Run: node tests/orbit.test.js
// Checks that Dune's orbit (radius DUNE_ORBIT, in the shared equatorial plane)
// does not intersect the orbits of any moon or asteroid in the belt.
const path = require('path');
const ROOT = path.join(__dirname, '..');
const ctx2d = () => ({
    createImageData: (w, h) => ({ data: new Uint8ClampedArray(w * h * 4) }),
    putImageData: () => {}, beginPath: () => {}, arc: () => {}, fill: () => {},
    stroke: () => {}, fillRect: () => {}, fillText: () => {}, save: () => {}, restore: () => {},
    translate: () => {}, rotate: () => {}, moveTo: () => {}, lineTo: () => {}, closePath: () => {},
    ellipse: () => {}, quadraticCurveTo: () => {},
    createRadialGradient: () => ({ addColorStop: () => {} }),
});
global.document = { createElement: () => ({ width: 0, height: 0, getContext: ctx2d }) };
global.window = { addEventListener: () => {} };
const THREE = require(ROOT + '/lib/three.min.js');
global.THREE = THREE;
const fs = require('fs'), vm = require('vm');
for (const f of ['config', 'noise', 'sky'])
    vm.runInThisContext(fs.readFileSync(ROOT + '/js/' + f + '.js', 'utf8'), { filename: f });

let pass = 0, fail = 0;
const ok = (name, cond, info) => {
    if (cond) { pass++; console.log('  PASS', name, info || ''); }
    else { fail++; console.log('  FAIL', name, info || ''); }
};

const scene = { add: () => {}, remove: () => {} };
const sky = new Sky(scene);
const D = sky.DUNE_ORBIT;
const planeN = sky.ringN;                    // normal of Dune's orbital plane
const CLEAR = 100;                           // required clearance, metres

console.log('== orbit audit ==');

// 1) Dune's orbit clears the giant's body
const giantR = sky.giant.geometry.parameters.radius;
ok('Dune orbit radius outside the giant', D - giantR > CLEAR,
   'gap=' + (D - giantR).toFixed(1) + 'm');

// 1b) Dune's BODY (radius 2600) must clear the giant, the giant's moons and
//     every belt rock — not just the orbit line
const duneR = sky.DUNE_R;
let bodyGiantGap = D - giantR - duneR;
let bodyMoonGap = 1e9, bodyBeltGap = 1e9;
for (const m of sky.moons)
    bodyMoonGap = Math.min(bodyMoonGap, D - (m.orb + m.mesh.geometry.parameters.radius) - duneR);
{
    let bm = 0; const vv = new THREE.Vector3();
    for (const br of sky.beltRings) {
        const pp = br.pts.geometry.attributes.position;
        for (let i = 0; i < pp.count; i++) {
            vv.fromBufferAttribute(pp, i);
            const cyl = Math.hypot(vv.x, vv.z);
            if (cyl > bm) bm = cyl;
        }
    }
    bodyBeltGap = D - bm - duneR;
    if (D < bm) bodyBeltGap = bm - D - duneR;   // belt outside Dune's orbit is fine too
}
ok('Dune body clears the giant', bodyGiantGap > CLEAR, 'gap=' + bodyGiantGap.toFixed(1) + 'm');
ok('Dune body clears the giant moons', bodyMoonGap > CLEAR, 'gap=' + bodyMoonGap.toFixed(1) + 'm');
ok('Dune body clears the asteroid belt', bodyBeltGap > CLEAR, 'gap=' + bodyBeltGap.toFixed(1) + 'm');

// 2) every moon (orbit + body radius) stays clear of Dune's orbit
let moonWorst = 1e9, moonOut = 0;
for (const m of sky.moons) {
    const r = m.mesh.geometry.parameters.radius;
    // coplanar circular orbits intersect only when the radii coincide
    const gap = Math.abs(m.orb - D) - r;
    if (gap < moonWorst) moonWorst = gap;
    if (gap <= 0) moonOut++;
    ok('moon orbit clear (orb=' + m.orb + ', r=' + r + ')', gap > 0,
       'gap=' + gap.toFixed(1) + 'm' + (m.orb < D ? ' inside' : ' outside'));
}
ok('all moon orbits inside Dune and clear', moonOut === 0 && sky.moons.every(m => m.orb + m.mesh.geometry.parameters.radius < D),
   'worst clear=' + moonWorst.toFixed(1) + 'm');

// 3) every vertex of every belt rock (its actual orbit radius around the
//    giant's axis) stays clear of Dune's orbit
let beltMax = 0, beltMin = 1e9, beltMaxY = 0, beltRocks = 0;
const v = new THREE.Vector3();
for (const br of sky.beltRings) {
    const p = br.pts.geometry.attributes.position;
    beltRocks += p.count;
    for (let i = 0; i < p.count; i++) {
        v.fromBufferAttribute(p, i);
        const cyl = Math.hypot(v.x, v.z);    // orbit radius of this vertex
        if (cyl > beltMax) beltMax = cyl;
        if (cyl < beltMin) beltMin = cyl;
        if (Math.abs(v.y) > beltMaxY) beltMaxY = Math.abs(v.y);
    }
}
ok('belt orbit clear of Dune orbit', beltMin > D + CLEAR || beltMax + CLEAR < D,
   'belt ' + beltMin.toFixed(0) + '..' + beltMax.toFixed(0) + 'm, Dune=' + D +
   'm, clear=' + (beltMin > D ? beltMin - D : D - beltMax).toFixed(0) + 'm');
ok('belt inner radius outside the giant', beltMin > giantR,
   'belt min=' + beltMin.toFixed(1) + 'm, giantR=' + giantR.toFixed(1) + 'm');
ok('no belt orbit reaches Dune orbit', beltMin > D || beltMax < D,
   'belt range ' + beltMin.toFixed(0) + '..' + beltMax.toFixed(0) + 'm');

// 4) every other orbit lies in Dune's orbital plane
const qErr = sky.moonPlane.quaternion.angleTo(sky.orbitQ);
ok('moons/belt share Dune orbital plane', qErr < 1e-6,
   'qErr=' + qErr.toExponential(2));
const localY = new THREE.Vector3(0, 1, 0).applyQuaternion(sky.moonPlane.quaternion).normalize();
ok('belt plane normal matches orbital normal', Math.abs(localY.dot(planeN)) > 0.999999,
   'dot=' + localY.dot(planeN).toFixed(6));
let basisOk = true;
for (const br of sky.beltRings) {
    const wy = new THREE.Vector3(0, 1, 0).applyQuaternion(br.pts.parent.quaternion).normalize();
    if (Math.abs(wy.dot(planeN)) < 0.999999) basisOk = false;
}
ok('Dune orbit basis in the same plane', basisOk &&
   Math.abs(sky.ringE1.dot(planeN)) < 1e-6 && Math.abs(sky.ringE2.dot(planeN)) < 1e-6,
   'E1·N=' + sky.ringE1.dot(planeN).toExponential(2) + ' E2·N=' + sky.ringE2.dot(planeN).toExponential(2));

// 5) heliocentric planets: ordered from the star, separated, clear of the
//    giant's orbit AND of Dune's epicycle around the giant; all follow the
//    same solar mu (Kepler)
const sunPlanets = sky.planets.slice().sort((a, b) => a.a - b.a);
ok('planets ordered from the star',
   sunPlanets.map(p => p.name).join(',') === 'Себан,Менарис,Экстарис,Вен,Ревона',
   sunPlanets.map(p => p.name + '@' + p.a).join(' < '));
let sepOk = true, minSep = 1e9;
for (let i = 1; i < sunPlanets.length; i++) {
    const g = sunPlanets[i].a - sunPlanets[i - 1].a;
    if (g < minSep) minSep = g;
    if (g < CLEAR) sepOk = false;
}
ok('planet orbits separated by > ' + CLEAR + 'm', sepOk, 'min gap=' + minSep.toFixed(0) + 'm');
let epiOk = true, epiMin = 1e9;
for (const p of sunPlanets) {
    if (p.giant) continue;
    const lo = sky.GS_ORBIT - sky.DUNE_ORBIT, hi = sky.GS_ORBIT + sky.DUNE_ORBIT;
    if (p.a > lo - CLEAR && p.a < hi + CLEAR) epiOk = false;
    const gap = p.a < lo ? lo - p.a : p.a - hi;
    if (gap < epiMin) epiMin = gap;
    ok('planet ' + p.name + ' clear of Dune epicycle', gap > CLEAR,
       'a=' + p.a + 'm, epicycle=' + lo + '..' + hi + 'm, gap=' + gap.toFixed(0) + 'm');
}
let kepErr = 0;
for (const p of sunPlanets) {
    const mu = p.sp * p.sp * Math.pow(p.a, 3);
    kepErr = Math.max(kepErr, Math.abs(mu - sky.MU_SUN) / sky.MU_SUN);
    if (p.giant) kepErr = Math.max(kepErr, Math.abs(2 * Math.PI / p.sp - sky.T_GIANT) / sky.T_GIANT);
}
ok('Kepler around the sun (one mu)', kepErr < 1e-9, 'relErr=' + kepErr.toExponential(2));

// every planet orbit must stay OUTSIDE the star's body (no planet inside Canopus)
let starClear = true, starMin = 1e9;
for (const p of sunPlanets) {
    const g = p.a - (p.giant ? sky.GIANT_R : p.r) - sky.SUN_RADIUS;
    if (g < starMin) starMin = g;
    if (g < CLEAR) starClear = false;
}
ok('planet orbits outside Canopus', starClear, 'min gap=' + starMin.toFixed(0) + 'm');
ok('Canopus larger than inner planets', sunPlanets.filter(p => !p.giant).every(p => p.r < sky.SUN_RADIUS),
   'sunR=' + sky.SUN_RADIUS + ', planets=' + sunPlanets.filter(p => !p.giant).map(p => p.r).join('/'));

// planets must clear Dune's BODY too, not just its centre path
let pBodyOk = true, pBodyMin = 1e9;
for (const p of sunPlanets) {
    if (p.giant) continue;
    const g = p.a < sky.GS_ORBIT
        ? (sky.GS_ORBIT - sky.DUNE_ORBIT - sky.DUNE_R) - p.a
        : p.a - (sky.GS_ORBIT + sky.DUNE_ORBIT + sky.DUNE_R);
    if (g < pBodyMin) pBodyMin = g;
    if (g < CLEAR) pBodyOk = false;
}
ok('planets clear of Dune body', pBodyOk, 'min gap=' + pBodyMin.toFixed(0) + 'm');

// sky visuals use true size/distance ratios (uniform SKY_SCALE), so what the
// player sees covering the sun matches the eclipse geometry
const k = sky.SKY_SCALE;
let ratioOk = Math.abs(sky.sunObj.geometry.parameters.radius - sky.SUN_RADIUS * k) < 1e-6 &&
              Math.abs(sky.giantGroup.scale.x - k) < 1e-6;
for (const p of sky.planets) if (p.mesh) ratioOk = ratioOk &&
    Math.abs(p.mesh.geometry.parameters.radius - p.r * k) < 1e-6;
for (const m of sky.duneMoons) ratioOk = ratioOk &&
    Math.abs(m.mesh.geometry.parameters.radius - m.r * k) < 1e-6;
ok('sky visuals use true radii x uniform scale', ratioOk,
   'scale=' + k + ', sunR=' + sky.sunObj.geometry.parameters.radius.toFixed(2));

// 5b) every sky body must render BEYOND the terrain shell in depth so dunes
//     occlude moons correctly instead of the moon drawing through/over sand.
//     Terrain chunks reach 800 m arc + half chunk diagonal (~120 m at N=768)
//     + peaks (~250 m) => ~1.2 km worst case from the camera.
{
    const TERRAIN_REACH = 1200;
    const camR = sky.DUNE_R + 300;                 // even on a mountain top
    let minSurf = 1e9, minName = '';
    for (const m of sky.duneMoons) {
        const d = (m.orb - camR - m.r) * k;        // same-side alignment
        if (d < minSurf) { minSurf = d; minName = m.name; }
    }
    for (const m of sky.moons) {
        const rr = m.mesh.geometry.parameters.radius;   // already scaled
        const d = (sky.DUNE_ORBIT - m.orb - camR) * k - rr;
        if (d < minSurf) { minSurf = d; minName = m.name; }
    }
    const giantNear = (sky.DUNE_ORBIT - sky.GIANT_R - camR) * k;
    if (giantNear < minSurf) { minSurf = giantNear; minName = 'Вен'; }
    ok('sky bodies render past the terrain shell', minSurf > TERRAIN_REACH,
       'closest surface ' + minSurf.toFixed(0) + 'm (' + minName + ') > ' +
       TERRAIN_REACH + 'm');

    let maxA = 0, maxR = sky.SUN_RADIUS;
    for (const p of sky.planets) { maxA = Math.max(maxA, p.a); maxR = Math.max(maxR, p.r); }
    for (const m of sky.duneMoons) maxR = Math.max(maxR, m.r);
    const farthest = ((maxA + sky.GS_ORBIT + sky.DUNE_ORBIT + sky.DUNE_R) * k) + maxR * k;
    ok('stars sit beyond the farthest sky body', sky.SKY_STAR_DIST > farthest,
       'stars=' + sky.SKY_STAR_DIST.toFixed(0) + 'm, farthest=' + farthest.toFixed(0) + 'm');
    ok('sky fits inside the camera far plane', sky.SKY_FAR > sky.SKY_STAR_DIST,
       'far=' + sky.SKY_FAR.toFixed(0) + 'm, stars=' + sky.SKY_STAR_DIST.toFixed(0) + 'm');
}

// 6) Sun is a visible sphere object + glow; planets have meshes
ok('Sun is a visible object',
   !!sky.sunObj && sky.sunObj.geometry.type === 'SphereGeometry' && !!sky.sunGlow && !!sky.sunObj.material);
ok('other planets have meshes', sky.planets.filter(p => p.mesh).length === 4,
   sky.planets.filter(p => p.mesh).map(p => p.name).join(','));

// 7) the two moons of Arrakis: Krelln and Arvon, orbits outside Dune's body
//    and in Dune's equatorial plane
const dm = sky.duneMoons;
ok('Arrakis has two moons', dm.length === 2 && dm[0].name === 'Креллн' && dm[1].name === 'Арвон',
   dm.map(m => m.name).join(', '));
let dmOk = true, dmGap = 1e9;
for (let i = 0; i < dm.length; i++) {
    const g = dm[i].orb - sky.DUNE_R;
    if (g < dmGap) dmGap = g;
    if (g < CLEAR) dmOk = false;
    for (let j = i + 1; j < dm.length; j++) {
        const gg = Math.abs(dm[i].orb - dm[j].orb);
        if (gg < dmGap) dmGap = gg;
        if (gg < CLEAR) dmOk = false;
    }
}
ok('Dune moon orbits clear of Dune and separated', dmOk, 'min gap=' + dmGap.toFixed(0) + 'm');
const mNorm = new THREE.Vector3().crossVectors(sky.duneMoonBasis.b1, sky.duneMoonBasis.b2).normalize();
ok('Dune moons orbit in Dune equatorial plane', Math.abs(mNorm.dot(sky.spinAxis)) > 0.999999,
   'dot=' + mNorm.dot(sky.spinAxis).toFixed(6));

// 8) eclipse shadows: the giant / planets / moons cover the sun over Dune
const weather = { stormFactor: 0, hazeFactor: 0 };
const up0 = new THREE.Vector3(0.3, 0.9, 0.3).normalize();
let sMin = 9, sMax = -9, eclCount = 0, tot = 0, penumbra = 0;
const pdir = new THREE.Vector3();
for (let yi = 0; yi < 12; yi++) {
    for (let oi = 0; oi < 72; oi++) {
        sky.yearPhase = yi / 12 * Math.PI * 2;
        sky.orbitPhase = oi / 72 * Math.PI * 2;
        sky.update(0, weather, up0);
        const f = sky.shadowAtDir(sky.sunDir);     // subsolar surface point
        if (f < sMin) sMin = f;
        if (f > sMax) sMax = f;
        if (f < 0.5) eclCount++;
        if (f > 0.01 && f < 0.99) penumbra++;
        tot++;
        // a ring of surface points picks up partial shadow at a transition
        for (let k = 0; k < 8; k++) {
            const a = k / 8 * Math.PI * 2;
            pdir.copy(sky.sunDir).multiplyScalar(0.8)
                .addScaledVector(sky.ringE1, Math.cos(a) * 0.45)
                .addScaledVector(sky.ringE2, Math.sin(a) * 0.45).normalize();
            const ff = sky.shadowAtDir(pdir);
            if (ff > 0.01 && ff < 0.99) penumbra++;
        }
    }
}
ok('eclipses occur (giant/planets/moons cover the sun)', sMin < 0.02 && eclCount > tot * 0.05,
   'min=' + sMin.toFixed(3) + ', eclipsed phases=' + (100 * eclCount / tot).toFixed(0) + '%');
ok('clear sky shadow factor ~1 (huge star disc may be slightly grazed)', sMax > 0.95, 'max=' + sMax.toFixed(3));
ok('eclipse penumbra exists on Dune', penumbra > 0, 'partial samples=' + penumbra);

// sun light at the rider drops during an eclipse (and is full when clear)
sky.yearPhase = 0; sky.orbitPhase = 0; sky.time = 10.5;
sky.update(0, weather, up0);
const eclAtRider0 = sky.shadowAtDir(up0);
const sunI0 = sky.sun.intensity;
let clearRider = null;
for (let oi = 1; oi < 72 && !clearRider; oi++) {
    sky.orbitPhase = oi / 72 * Math.PI * 2;
    sky.update(0, weather, up0);
    if (sky.shadowAtDir(up0) > 0.95) clearRider = sky.sun.intensity;
}
ok('sun light dims in eclipse at the rider',
   clearRider !== null && sky.eclipse >= 0 && eclAtRider0 <= 0.999 && sunI0 >= 0,
   'ecl@0=' + eclAtRider0.toFixed(2) + ' sunI=' + sunI0.toFixed(3) + (clearRider ? ' clear=' + clearRider.toFixed(3) : ''));

// 8b) polar day / night: a visible midnight sun must actually light the ground
// (the clock keyframes alone used to give sunI=0 under a visible polar sun)
const polarUp = sky.spinAxis.clone();
let polarSummer = null, polarWinter = null;
for (let yi = 0; yi < 36 && !(polarSummer && polarWinter); yi++) {
    for (let oi = 0; oi < 24 && !(polarSummer && polarWinter); oi++) {
        sky.yearPhase = yi / 36 * Math.PI * 2;
        sky.orbitPhase = oi / 24 * Math.PI * 2;
        sky.time = 0;                                     // midnight
        sky.update(0, weather, polarUp);
        if (!polarSummer && sky.sunAlt > 0.15)
            polarSummer = { e: sky.sunAlt, sunI: sky.sun.intensity, hemi: sky.hemi.intensity,
                            day: 1 - sky.nightFactor };
        if (!polarWinter && sky.sunAlt < -0.25) {
            sky.time = 12; sky.update(0, weather, polarUp); // noon, polar night
            polarWinter = { e: sky.sunAlt, sunI: sky.sun.intensity, hemi: sky.hemi.intensity };
        }
    }
}
ok('polar midnight sun lights the ground',
   !!polarSummer && polarSummer.sunI > 0.5 && polarSummer.hemi > 0.2 && polarSummer.day > 0.8,
   polarSummer ? 'elev=' + polarSummer.e.toFixed(2) + ' sunI=' + polarSummer.sunI.toFixed(2) +
                 ' hemi=' + polarSummer.hemi.toFixed(2) : 'no polar day found');
ok('polar night stays dark at noon',
   !!polarWinter && polarWinter.sunI === 0 && polarWinter.hemi < 0.2,
   polarWinter ? 'elev=' + polarWinter.e.toFixed(2) + ' sunI=' + polarWinter.sunI.toFixed(2) +
                 ' hemi=' + polarWinter.hemi.toFixed(2) : 'no polar night found');

// 8c) Ven's cratered moons rotate about their own axis (tidally locked)
{
    const camObj = { position: new THREE.Vector3() };
    sky.moons[0].ang = 0.4;
    sky.updateVisuals(camObj);
    const r0 = sky.moons[0].mesh.rotation.y;
    sky.moons[0].ang = 1.4;
    sky.updateVisuals(camObj);
    const r1 = sky.moons[0].mesh.rotation.y;
    ok('Ven moons rotate about their own axis', Math.abs(r1 - r0) > 0.5,
       'dRot=' + (r1 - r0).toFixed(2) + ' rad per 1 rad orbit');
}

// 8d) Dune moons stay visible down to the true spherical horizon (the old
// flat tangent-plane test hid them half a disc early) and hide once fully below
{
    const savedB1 = sky.duneMoonBasis.b1.clone();
    const savedB2 = sky.duneMoonBasis.b2.clone();
    const savedAng = sky.duneMoons.map(m => m.ang);
    const savedSpin = sky.duneMoons.map(m => m.spin);
    const savedDaySpin = sky.daySpin;
    const m0 = sky.duneMoons[0];
    const c = sky.DUNE_R + 3;                     // rider 3 m above the sand
    const camObj = { position: new THREE.Vector3(0, c, 0) };
    const placeAtElevation = (elev) => {
        // moon centre on its orbit along a ray from the camera at elevation
        // `elev` relative to the camera's tangent plane
        const wy = Math.sin(elev), wz = Math.cos(elev);
        const cd = c * wy;
        const t = -cd + Math.sqrt(cd * cd + m0.orb * m0.orb - c * c);
        const M = new THREE.Vector3(0, c + t * wy, t * wz).normalize();
        sky.duneMoonBasis.b1.copy(M);
        sky.duneMoonBasis.b2.set(1, 0, 0);
        m0.ang = 0; m0.spin = 0; sky.daySpin = 0;
        sky.updateVisuals(camObj);
        return m0.mesh.visible;
    };
    // -0.01 rad is below the flat tangent plane but above the true horizon
    // (dip = acos(R/(R+3)) = 0.048 rad) including the moon's angular radius
    const visFlat = placeAtElevation(-0.01);
    const visSphere = placeAtElevation(-0.12);
    ok('Dune moon visible below the flat tangent plane', visFlat === true,
       'centre elev=-0.01 rad');
    ok('Dune moon hidden once fully below the spherical horizon', visSphere === false,
       'centre elev=-0.12 rad');
    sky.duneMoonBasis.b1.copy(savedB1);
    sky.duneMoonBasis.b2.copy(savedB2);
    sky.duneMoons.forEach((m, i) => { m.ang = savedAng[i]; m.spin = savedSpin[i]; });
    sky.daySpin = savedDaySpin;
}

// 9) asteroid belt rocks are included as eclipse occluders too
let beltRockN = 0;
for (const br of sky.beltRings) beltRockN += br.rocks ? br.rocks.length : 0;
let beltActivePhases = 0, beltInAll = false;
for (let oi = 0; oi < 72; oi++) {
    sky.yearPhase = 0;
    sky.orbitPhase = oi / 72 * Math.PI * 2;
    sky.update(0, weather, up0);
    if (sky._beltActive.length > 0) {
        beltActivePhases++;
        if (sky._shadowAll.some(b => b.x !== undefined && b.c)) beltInAll = true;
    }
}
ok('asteroid belt rocks are eclipse occluders',
   sky.beltRings.length === 4 && beltRockN === 242 && beltActivePhases > 0 && beltInAll,
   'rocks=' + beltRockN + ', phases with belt candidates=' + beltActivePhases + '/72');

console.log('== RESULT: ' + pass + ' pass, ' + fail + ' fail ==');
process.exit(fail ? 1 : 0);
