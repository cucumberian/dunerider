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
   worm._vCount === worm.segCount * worm._RG + 2 + 2 * worm._RG &&
   worm.trail.length === worm.segCount,
   'verts=' + worm.bodyMesh.geometry.attributes.position.count + ' trail=' + worm.trail.length);

const bikePos = planet.spawnDir.clone().multiplyScalar(planet.R);
let nan = false;
for (let i = 0; i < 120; i++) {
    worm.update(1 / 30, bikePos, null, null, null);
    if (!isFinite(worm.dir.x + worm.dir.y + worm.depth + worm.headPos(new THREE.Vector3()).length())) nan = true;
}
const d = planet.caves.dyn;
ok('worm updates without NaN and carves tunnels live',
   !nan && d.segs.length > 10 && d.rings > 10 && d.mesh &&
   d.geo.drawRange.count > 100 && d.entrances.length >= 1,
   'segs=' + d.segs.length + ' rings=' + d.rings + ' draw=' + (d.geo ? d.geo.drawRange.count : 0));
ok('trail collision surface follows the bigger body',
   worm.trail.every(t => isFinite(t.cRad) && isFinite(t.sGy)) &&
   planet._rawRadius(worm.dir) > planet.baseRadiusAt(worm.dir),
   'cRad=' + worm.trail[0].cRad.toFixed(1));

console.log('== RESULT: ' + pass + ' pass, ' + fail + ' fail ==');
process.exit(fail ? 1 : 0);
