const OUT = '/home/human/ai/games/dune-1/assets/sand_ray';
const ray = D.objects.get('SandRay');
const rig = D.objects.get('SandRay_Rig');
if (!ray || !rig) throw new Error('SandRay objects missing');
C.scene.frame_set(1);
C.view_layer.objects.active = ray;
ray.select_set(true);

// ---- decimate to a low-poly game mesh, keeping the rig weights -------------
const arm = ray.modifiers.get('Armature');
if (arm) arm.show_viewport = false;
const dec = ray.modifiers.new('LowPoly', 'DECIMATE');
dec.decimate_type = 'COLLAPSE';
dec.ratio = 0.24;
dec.use_collapse_triangulate = true;
bpy.ops.object.modifier_apply({modifier: 'LowPoly'});
if (arm) arm.show_viewport = true;
ray.data.shade_flat();
const me = ray.data;

// ---- UVs from object coordinates (textures tile across the body) ----------
const uv = me.uv_layers.new({name: 'UVMap'});
const nLoops = me.loops.length, nVerts = me.vertices.length;
const vi = new Int32Array(nLoops);
me.loops.foreach_get('vertex_index', vi);
const co = new Float32Array(nVerts*3);
me.vertices.foreach_get('co', co);
const uvArr = new Float32Array(nLoops*2);
for (let l=0; l<nLoops; l++) {
  const v = vi[l]*3;
  uvArr[l*2] = (co[v] + 6.0) * 0.26;
  uvArr[l*2+1] = (co[v+1] + 9.0) * 0.26;
}
uv.data.foreach_set('uv', uvArr);

// ---- tiny pixel-art textures (palette + deterministic noise) --------------
function hash2(x, y, s) {
  let n = (x*374761393 + y*668265263 + s*1442695041) | 0;
  n = (n ^ (n >>> 13)) * 1274126177 | 0;
  return ((n ^ (n >>> 16)) >>> 0) / 4294967295;
}
function makeTex(name, painter) {
  const S = 64;
  const img = D.images.new(name, S, S, {alpha: false});
  img.colorspace_settings.name = 'sRGB';
  const px = new Float32Array(S*S*4);
  for (let y=0; y<S; y++) for (let x=0; x<S; x++) {
    const c = painter(x, y, S);
    const o = (y*S + x)*4;
    px[o] = c[0]; px[o+1] = c[1]; px[o+2] = c[2]; px[o+3] = 1;
  }
  img.pixels.foreach_set(px);
  img.pack();
  img.use_fake_user = true;
  return img;
}
const SKIN = [[0.40,0.29,0.17],[0.58,0.44,0.26],[0.72,0.57,0.35],[0.83,0.69,0.45],[0.92,0.81,0.58]];
const BELLY = [[0.68,0.57,0.38],[0.79,0.68,0.47],[0.88,0.78,0.57],[0.95,0.88,0.70]];
const MEMB = [[0.58,0.44,0.25],[0.73,0.58,0.35],[0.84,0.70,0.45],[0.93,0.82,0.59]];
const BONE = [[0.36,0.29,0.20],[0.51,0.42,0.29],[0.67,0.58,0.42],[0.83,0.75,0.58]];
const MOUTH = [[0.12,0.06,0.04],[0.18,0.09,0.06],[0.26,0.14,0.09]];
const texSkin = makeTex('RayPixel_Skin', (x,y,S) => {
  const n = hash2(x,y,7), band = Math.sin(y*0.55 + Math.sin(x*0.18)*1.5);
  let i = band > 0.45 ? 3 : (band < -0.35 ? 1 : 2);
  if (n > 0.955) i = 1; else if (n < 0.03) i = 4;
  return SKIN[i];
});
const texBelly = makeTex('RayPixel_Belly', (x,y,S) => {
  const n = hash2(x,y,11);
  let i = n < 0.30 ? 0 : (n < 0.66 ? 1 : (n < 0.93 ? 2 : 3));
  return BELLY[i];
});
const texMemb = makeTex('RayPixel_Membrane', (x,y,S) => {
  const n = hash2(x,y,17), streak = Math.sin(x*0.42 + Math.sin(y*0.23)*2.0);
  let i = streak > 0.45 ? 3 : (streak > -0.2 ? 2 : 1);
  if (n > 0.90) i = 0;
  return MEMB[i];
});
const texBone = makeTex('RayPixel_Bone', (x,y,S) => {
  const n = hash2(x,y,23), crack = Math.sin(x*0.8 + y*0.31);
  let i = crack > 0.55 ? 3 : (crack > -0.15 ? 2 : 1);
  if (n > 0.91) i = 0;
  return BONE[i];
});
const texMouth = makeTex('RayPixel_Mouth', (x,y,S) => {
  const n = hash2(x,y,29);
  return MOUTH[n > 0.82 ? 2 : (n > 0.35 ? 1 : 0)];
});

// ---- replace materials with tiny nearest-filtered textures ----------------
function pixelMat(name, img, rough) {
  const m = D.materials.get(name);
  if (!m) return;
  m.use_nodes = true;
  const nt = m.node_tree;
  for (const n of Array.from(nt.nodes)) nt.nodes.remove(n);
  const out = nt.nodes.new('ShaderNodeOutputMaterial');
  const bsdf = nt.nodes.new('ShaderNodeBsdfPrincipled');
  const tex = nt.nodes.new('ShaderNodeTexImage');
  tex.image = img;
  tex.interpolation = 'Closest';
  tex.extension = 'REPEAT';
  bsdf.inputs.get('Roughness').default_value = rough;
  bsdf.inputs.get('Specular IOR Level').default_value = 0.25;
  nt.links.new(tex.outputs.get('Color'), bsdf.inputs.get('Base Color'));
  nt.links.new(bsdf.outputs.get('BSDF'), out.inputs.get('Surface'));
}
pixelMat('Ray_SkinTop', texSkin, 0.78);
pixelMat('Ray_Belly', texBelly, 0.84);
pixelMat('Ray_Membrane', texMemb, 0.82);
pixelMat('Ray_BoneSpines', texBone, 0.76);
pixelMat('Ray_Mouth', texMouth, 0.8);

// ---- save and render previews --------------------------------------------
C.scene.frame_set(1);
await ba.session.save({path: OUT + '/sand_ray.blend'});
const cam = C.scene.camera;
const floor = D.objects.get('Preview_Sand');
const heroLoc = [27, 26, 14], heroTgt = [0, -2.8, 0.3];
cam.location = heroLoc;
cam.rotation_euler = Vector(heroTgt).sub(cam.location).to_track_quat('-Z','Y').to_euler();
const still1 = await ba.render.frame({path: OUT + '/sand_ray_hero.png'});
// underside preview
if (floor) floor.hide_render = true;
bpy.ops.object.light_add({type:'AREA', location: [6, 15, -10]});
const bf = C.object; bf.name = 'Preview_BellyFillLow';
bf.data.energy = 1100; bf.data.size = 12; bf.data.color = [0.78,0.84,1.0];
bf.rotation_euler = Vector([0,-1.5,-0.1]).sub(bf.location).to_track_quat('-Z','Y').to_euler();
cam.location = [5.5, 18.5, -9.5];
cam.rotation_euler = Vector([0,-1.8,-0.1]).sub(cam.location).to_track_quat('-Z','Y').to_euler();
const still2 = await ba.render.frame({path: OUT + '/sand_ray_belly.png'});
if (floor) floor.hide_render = false;
D.objects.remove(bf, {do_unlink: true});
cam.location = heroLoc;
cam.rotation_euler = Vector(heroTgt).sub(cam.location).to_track_quat('-Z','Y').to_euler();
await ba.session.save({path: OUT + '/sand_ray.blend'});
me.calc_loop_triangles();
return {
  verts: me.vertices.length,
  polygons: me.polygons.length,
  tris: me.loop_triangles.length,
  materials: ray.data.materials.items().map(([k,m]) => m && m.name),
  heroLuma: still1.stats && still1.stats.mean_luma,
  bellyLuma: still2.stats && still2.stats.mean_luma,
};
