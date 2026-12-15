// Headless audit of the giant sandworm: size, solid body, live cave digging.
// Run: node tests/worm.test.js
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
for (const f of ['config', 'noise', 'caves', 'planet', 'worm'])
    vm.runInThisContext(fs.readFileSync(ROOT + '/js/' + f + '.js', 'utf8'), { filename: f });

let pass = 0, fail = 0;
const ok = (name, cond, info) => {
    if (cond) { pass++; console.log('  PASS', name, info || ''); }
    else { fail++; console.log('  FAIL', name, info || ''); }
};

const scene = { add: () => {}, remove: () => {} };
const planet = new Planet(scene, 7, { N: 64 });
planet.generateSync();
const worm = new Worm(scene, planet, planet.spawnDir);
planet.worm = worm;

ok('sandworm is huge (mouth swallows a harvester)',
   worm.radius >= 45 && worm.radius * 2 >= 90 && worm.segCount * worm.spacing >= 600,
   'diam=' + (worm.radius * 2) + 'm length=' + (worm.segCount * worm.spacing) + 'm');
ok('worm body tube is built for its new size',
   worm.bodyMesh.geometry.attributes.position.count === worm._vCount &&
   worm._vCount === worm.segCount * worm._RG + 2 + worm._TEX * worm._RG &&
   worm._TEX >= 5 && worm.trail.length === worm.segCount,
   'verts=' + worm.bodyMesh.geometry.attributes.position.count + ' tailRings=' + worm._TEX + ' trail=' + worm.trail.length);

// long articulated tail: far past the last body ring and visibly moving
{
    const realPerf = global.performance;
    let fakeT = 0;
    global.performance = { now: () => fakeT };
    worm._placeBody();
    const geo = worm.bodyMesh.geometry.attributes.position;
    const arr = geo.array;
    const N = worm.segCount, RG = worm._RG;
    const lastC = new THREE.Vector3(), p0 = new THREE.Vector3();
    for (let j = 0; j < RG; j++) {
        p0.fromArray(arr, ((N - 1) * RG + j) * 3);
        lastC.add(p0);
    }
    lastC.multiplyScalar(1 / RG);
    const tipIdx = (N * RG + 1) * 3;
    const tip = new THREE.Vector3().fromArray(arr, tipIdx);
    const tailLen = tip.distanceTo(lastC);
    const tailR = worm._segRadius(N - 1);
    fakeT = 1000;
    worm._placeBody();
    const moved = new THREE.Vector3().fromArray(geo.array, tipIdx).distanceTo(tip);
    global.performance = realPerf;
    ok('tail is long and articulated (sways behind the body)',
       tailLen > tailR * 6.0 && moved > 0.5,
       'tail=' + tailLen.toFixed(0) + 'm (' + (tailLen / tailR).toFixed(1) + ' tailR), sway=' + moved.toFixed(1) + 'm');
}

const bikePos = planet.spawnDir.clone().multiplyScalar(planet.R);
let nan = false;
for (let i = 0; i < 120; i++) {
    worm.update(1 / 30, bikePos, null, null, null);
    if (!isFinite(worm.dir.x + worm.dir.y + worm.depth + worm.headPos(new THREE.Vector3()).length())) nan = true;
}
const d = planet.caves.dyn;
ok('worm updates without NaN and carves voxel tunnels live',
   !nan && d.segs.length > 10 && d.field.size > 100 && d.meshCount > 0 &&
   d.totalVerts > 100 && d.entrances.length >= 1,
   'segs=' + d.segs.length + ' cells=' + d.field.size + ' chunks=' + d.meshCount +
   ' verts=' + d.totalVerts + ' faces=' + (d.totalFaces | 0));
ok('trail collision surface follows the bigger body',
   worm.trail.every(t => isFinite(t.cRad) && isFinite(t.sGy)) &&
   Math.abs(worm.trail[0].cRad - (worm.trail[0].sGy + 0.14 * worm.radius - worm.trail[0].depth)) < 0.05,
   'cRad=' + worm.trail[0].cRad.toFixed(1));

console.log('== RESULT: ' + pass + ' pass, ' + fail + ' fail ==');
process.exit(fail ? 1 : 0);
