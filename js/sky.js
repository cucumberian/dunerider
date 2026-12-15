// Day/night cycle: sun & moon lights, sky/fog colors, stars.
// Public-domain atmospheric scattering shader (Rayleigh + Mie):
// github.com/wwwtyro/glsl-atmosphere — physical sunrises/sunsets.
const ATMOS_GLSL = `
#define PI 3.141592
#define iSteps 20
#define jSteps 8

vec2 rsi(vec3 r0, vec3 rd, float sr) {
    // ray-sphere intersection that assumes
    // the sphere is centered at the origin.
    // No intersection when result.x > result.y
    float a = dot(rd, rd);
    float b = 2.0 * dot(rd, r0);
    float c = dot(r0, r0) - (sr * sr);
    float d = (b*b) - 4.0*a*c;
    if (d < 0.0) return vec2(1e5,-1e5);
    return vec2(
        (-b - sqrt(d))/(2.0*a),
        (-b + sqrt(d))/(2.0*a)
    );
}

vec3 atmosphere(vec3 r, vec3 r0, vec3 pSun, float iSun, float rPlanet, float rAtmos, vec3 kRlh, float kMie, float shRlh, float shMie, float g) {
    // Normalize the sun and view directions.
    pSun = normalize(pSun);
    r = normalize(r);

    // Calculate the step size of the primary ray.
    vec2 p = rsi(r0, r, rAtmos);
    if (p.x > p.y) return vec3(0,0,0);
    p.y = min(p.y, rsi(r0, r, rPlanet).x);
    float iStepSize = (p.y - p.x) / float(iSteps);

    // Initialize the primary ray time.
    float iTime = 0.0;

    // Initialize accumulators for Rayleigh and Mie scattering.
    vec3 totalRlh = vec3(0,0,0);
    vec3 totalMie = vec3(0,0,0);

    // Initialize optical depth accumulators for the primary ray.
    float iOdRlh = 0.0;
    float iOdMie = 0.0;

    // Calculate the Rayleigh and Mie phases.
    float mu = dot(r, pSun);
    float mumu = mu * mu;
    float gg = g * g;
    float pRlh = 3.0 / (16.0 * PI) * (1.0 + mumu);
    float pMie = 3.0 / (8.0 * PI) * ((1.0 - gg) * (mumu + 1.0)) / (pow(1.0 + gg - 2.0 * mu * g, 1.5) * (2.0 + gg));

    // Sample the primary ray.
    for (int i = 0; i < iSteps; i++) {

        // Calculate the primary ray sample position.
        vec3 iPos = r0 + r * (iTime + iStepSize * 0.5);

        // Calculate the height of the sample.
        float iHeight = length(iPos) - rPlanet;

        // Calculate the optical depth of the Rayleigh and Mie scattering for this step.
        float odStepRlh = exp(-iHeight / shRlh) * iStepSize;
        float odStepMie = exp(-iHeight / shMie) * iStepSize;

        // Accumulate optical depth.
        iOdRlh += odStepRlh;
        iOdMie += odStepMie;

        // Calculate the step size of the secondary ray.
        float jStepSize = rsi(iPos, pSun, rAtmos).y / float(jSteps);

        // Initialize the secondary ray time.
        float jTime = 0.0;

        // Initialize optical depth accumulators for the secondary ray.
        float jOdRlh = 0.0;
        float jOdMie = 0.0;

        // Sample the secondary ray.
        for (int j = 0; j < jSteps; j++) {

            // Calculate the secondary ray sample position.
            vec3 jPos = iPos + pSun * (jTime + jStepSize * 0.5);

            // Calculate the height of the sample.
            float jHeight = length(jPos) - rPlanet;

            // Accumulate the optical depth.
            jOdRlh += exp(-jHeight / shRlh) * jStepSize;
            jOdMie += exp(-jHeight / shMie) * jStepSize;

            // Increment the secondary ray time.
            jTime += jStepSize;
        }

        // Calculate attenuation.
        vec3 attn = exp(-(kMie * (iOdMie + jOdMie) + kRlh * (iOdRlh + jOdRlh)));

        // Accumulate scattering.
        totalRlh += odStepRlh * attn;
        totalMie += odStepMie * attn;

        // Increment the primary ray time.
        iTime += iStepSize;

    }

    // Calculate and return the final color.
    return iSun * (pRlh * kRlh * totalRlh + pMie * kMie * totalMie);
}

#pragma glslify: export(atmosphere)
`;


// ---- gas giant weather: procedural, animated, zero textures ---------------
// One fragment shader does the whole atmosphere: differential zonal jets
// advect a cheap 3D value-noise field, several storm ovals twist the band
// lookup around their centres (domain warp) and paint a spiralling core.
// No canvas redraws, no texture uploads — only a handful of uniforms/frame.
// PS1-style output: 15-bit colour (5 bits per channel) with a 4x4 ordered
// dither, exactly the kind of banding the console's framebuffer produced
const PSX_GLSL = `
float bayer4(vec2 c) {
    vec2 p = floor(mod(c, 4.0));
    float x0 = mod(p.x, 2.0), y0 = mod(p.y, 2.0);
    float x1 = floor(p.x * 0.5), y1 = floor(p.y * 0.5);
    float m0 = 2.0 * x0 + 3.0 * y0 - 4.0 * x0 * y0;
    float m1 = 2.0 * x1 + 3.0 * y1 - 4.0 * x1 * y1;
    return (4.0 * m1 + m0 + 0.5) / 16.0;
}
vec3 psxColor(vec3 c) {
    c = clamp(c, 0.0, 1.0);
    c += (bayer4(gl_FragCoord.xy) - 0.5) / 31.0;
    return floor(clamp(c, 0.0, 1.0) * 31.0 + 0.5) / 31.0;
}
`;

const GIANT_VERT = `
uniform vec3 uSunDir;
uniform vec3 uSunCol;
uniform vec3 uAmb;
varying vec3 vObj;
varying vec3 vN;
varying vec3 vW;
varying vec3 vLit;
varying float vMu;
void main() {
    vObj = normalize(position);
    vec3 nW = normalize((modelMatrix * vec4(normal, 0.0)).xyz);
    vN = nW;
    vec4 wp = modelMatrix * vec4(position, 1.0);
    vW = wp.xyz;
    // PS1 Gouraud lighting: the sun term is evaluated per vertex and
    // interpolated over the low-poly sphere instead of per pixel
    float mu = dot(nW, uSunDir);
    float lam = pow(clamp(mu * 0.5 + 0.5, 0.0, 1.0), 2.4);
    vMu = mu;
    vLit = uSunCol * (0.22 * max(mu, 0.0) + 0.78 * lam) + uAmb;
    gl_Position = projectionMatrix * viewMatrix * wp;
}
`;

const GIANT_FRAG = `
uniform float uTime;
uniform vec3 uEmissive;
varying vec3 vObj;
varying vec3 vN;
varying vec3 vW;
varying vec3 vLit;
varying float vMu;
${PSX_GLSL}
float hash31(vec3 p) {
    p = fract(p * 0.1031);
    p += dot(p, p.yzx + 33.33);
    return fract((p.x + p.y) * p.z);
}
float vnoise(vec3 p) {
    vec3 i = floor(p);
    vec3 f = fract(p);
    f = f * f * (3.0 - 2.0 * f);
    float a = mix(hash31(i), hash31(i + vec3(1.0, 0.0, 0.0)), f.x);
    float b = mix(hash31(i + vec3(0.0, 1.0, 0.0)), hash31(i + vec3(1.0, 1.0, 0.0)), f.x);
    float c = mix(hash31(i + vec3(0.0, 0.0, 1.0)), hash31(i + vec3(1.0, 0.0, 1.0)), f.x);
    float d = mix(hash31(i + vec3(0.0, 1.0, 1.0)), hash31(i + vec3(1.0, 1.0, 1.0)), f.x);
    return mix(mix(a, b, f.y), mix(c, d, f.y), f.z);
}
vec3 rotAxis(vec3 v, vec3 axis, float a) {
    float c = cos(a), s = sin(a);
    return v * c + cross(axis, v) * s + axis * dot(axis, v) * (1.0 - c);
}
// elliptical tangent coordinates around a storm centre
vec2 vortexCoords(vec3 p, vec3 d, float size, float aspect) {
    vec3 e = normalize(cross(vec3(0.0, 1.0, 0.0), d));
    vec3 n = cross(d, e);
    return vec2(dot(p, e) / aspect, dot(p, n)) / size;
}
// swirl the band sampling around the storm: rotating the sample direction
// about the storm axis bends the zonal stripes into a spiral
vec3 vortexWarp(vec3 p, vec3 d, float size, float aspect, float swirl, float phase, float t) {
    vec2 lc = vortexCoords(p, d, size, aspect);
    float r2 = dot(lc, lc);
    if (r2 > 1.6) return p;
    float w = 1.0 - smoothstep(0.0, 1.25, sqrt(r2));
    w *= w;
    return rotAxis(p, d, w * swirl * (0.9 + 0.1 * sin(t * 0.6 + phase)));
}
void vortexPaint(inout vec3 col, vec3 p, vec3 d, float size, float aspect,
                 vec3 tint, vec3 eye, float swirl, float phase, float t) {
    vec2 lc = vortexCoords(p, d, size, aspect);
    float r = length(lc);
    if (r > 1.25) return;
    float core = 1.0 - smoothstep(0.08, 1.0, r);
    float sp = sin(r * 15.0 - swirl * 0.8 * atan(lc.y, lc.x) - t * 1.2 + phase);
    col = mix(col, tint * (0.84 + 0.16 * sp), core * 0.74);
    col = mix(col, eye, (1.0 - smoothstep(0.0, 0.30, r)) * 0.55);
}

// storm centres on the unit sphere (lat/lon baked in object space)
const vec3 V1D = vec3(-0.391, -0.342,  0.854);   // great spot, ~20S
const vec3 V2D = vec3( 0.169,  0.087,  0.981);   // white oval, ~5N
const vec3 V3D = vec3(-0.848, -0.139,  0.510);   // small brown oval, ~8S
const vec3 V4D = vec3( 0.448, -0.559,  0.698);   // white oval, ~34S

void main() {
    // PS1-style 256x128 equirect texture: the weather is evaluated only at
    // texel centres (nearest-neighbour), so the atmosphere keeps a chunky
    // low-res sprite-map look without giant blocks.
    const float PI2 = 6.2831853;
    vec3 p0 = normalize(vObj);
    float lon0 = atan(p0.z, p0.x);
    float lat0 = asin(clamp(p0.y, -1.0, 1.0));
    vec2 tuv = vec2(lon0 / PI2 + 0.5, lat0 / 3.14159265 + 0.5);
    tuv = (floor(tuv * vec2(256.0, 128.0)) + 0.5) / vec2(256.0, 128.0);
    float lon = (tuv.x - 0.5) * PI2;
    float lat = (tuv.y - 0.5) * 3.14159265;
    float cl = cos(lat);
    vec3 p = vec3(cl * cos(lon), sin(lat), cl * sin(lon));
    vec3 q = p;
    q = vortexWarp(q, V1D, 0.32, 1.9,  2.3, 0.0, uTime);
    q = vortexWarp(q, V2D, 0.13, 1.6, -2.0, 1.7, uTime);
    q = vortexWarp(q, V3D, 0.10, 1.5,  1.9, 3.1, uTime);
    q = vortexWarp(q, V4D, 0.11, 1.7, -1.8, 4.4, uTime);

    // differential zonal wind: every latitude drags the turbulence at its
    // own angular speed, so neighbouring bands shear past each other
    float wind = 0.035 + 0.085 * (0.5 + 0.5 * sin(q.y * 7.0 + 0.6)
                                      + 0.3 * sin(q.y * 17.0));
    float a = uTime * wind;
    float ca = cos(a), sa = sin(a);
    vec3 nq = vec3(q.x * ca - q.z * sa, q.y, q.x * sa + q.z * ca);
    float t1 = vnoise(nq * vec3(2.6, 8.0, 2.6) + vec3(0.0, 3.1, 0.0));
    float t2 = vnoise(nq * vec3(6.2, 19.0, 6.2) + vec3(1.7, 0.0, 4.3));

    // warped latitude bands from smooth analytic stripes + noise eddies
    float bx = q.y * 10.5 + (t1 - 0.5) * 3.2 + (t2 - 0.5) * 1.0 + 0.4;
    float b1 = 0.5 + 0.5 * sin(bx * 2.0);
    float b2 = 0.5 + 0.5 * sin(bx * 4.5 + 1.3);
    float b3 = 0.5 + 0.5 * sin(bx * 9.0 - 0.5 + t2 * 2.0);
    vec3 col = mix(vec3(0.93, 0.83, 0.63), vec3(0.76, 0.55, 0.34),
                   smoothstep(0.28, 0.76, b1));
    col = mix(col, vec3(0.56, 0.36, 0.23), smoothstep(0.55, 0.95, b2) * 0.62);
    col = mix(col, vec3(0.98, 0.91, 0.75), smoothstep(0.60, 0.96, 1.0 - b1) * 0.48);
    col *= 0.85 + 0.20 * b3 + 0.12 * (t2 - 0.5) + 0.10 * (t1 - 0.5);
    // cool polar hoods
    col = mix(col, vec3(0.40, 0.45, 0.53), smoothstep(0.66, 1.0, abs(p.y)) * 0.62);

    vortexPaint(col, p, V1D, 0.32, 1.9, vec3(0.88, 0.42, 0.26), vec3(0.96, 0.62, 0.40),  2.3, 0.0, uTime);
    vortexPaint(col, p, V2D, 0.13, 1.6, vec3(0.96, 0.88, 0.72), vec3(1.00, 0.96, 0.86), -2.0, 1.7, uTime);
    vortexPaint(col, p, V3D, 0.10, 1.5, vec3(0.80, 0.60, 0.40), vec3(0.95, 0.80, 0.58),  1.9, 3.1, uTime);
    vortexPaint(col, p, V4D, 0.11, 1.7, vec3(0.94, 0.85, 0.68), vec3(1.00, 0.95, 0.82), -1.8, 4.4, uTime);

    vec3 N = normalize(vN);
    vec3 V = normalize(cameraPosition - vW);
    float dayS = smoothstep(-0.10, 0.45, vMu);
    // limb haze: light scattering through the top of the atmosphere
    float rim = pow(1.0 - clamp(dot(N, V), 0.0, 1.0), 3.0);
    col += vec3(0.70, 0.52, 0.32) * rim * (0.35 + 0.65 * dayS);
    float facing = clamp(dot(N, V), 0.0, 1.0);
    col = col * vLit * (0.72 + 0.28 * facing) + uEmissive * col;
    gl_FragColor = vec4(psxColor(col), 1.0);
}
`;


// ---- other planets: cheap PS1-lit banded spheres (no textures) ------------
const PLANET_VERT = `
varying vec3 vN;
varying vec3 vObj;
void main() {
    vObj = normalize(position);
    vN = normalize((modelMatrix * vec4(normal, 0.0)).xyz);
    gl_Position = projectionMatrix * viewMatrix * modelMatrix * vec4(position, 1.0);
}
`;
const PLANET_FRAG = `
uniform vec3 uSunDir;
uniform vec3 uColA;
uniform vec3 uColB;
uniform float uBands;
uniform float uEmis;
varying vec3 vN;
varying vec3 vObj;
${PSX_GLSL}
float hash31p(vec3 p) {
    p = fract(p * 0.1031);
    p += dot(p, p.yzx + 33.33);
    return fract((p.x + p.y) * p.z);
}
void main() {
    vec3 N = normalize(vN);
    float mu = dot(N, uSunDir);
    float day = smoothstep(-0.18, 0.30, mu);
    float lat = vObj.y;
    float wob = sin(lat * 9.0) * 0.5 + sin(lat * 21.0 + 1.7) * 0.25;
    float band = 0.5 + 0.5 * sin(lat * uBands * 3.0 + wob * 2.0);
    float mott = hash31p(floor(vObj * 18.0) + floor(uColA * 7.0));
    vec3 base = mix(uColA, uColB, clamp(band * 0.8 + (mott - 0.5) * 0.3 + 0.1, 0.0, 1.0));
    vec3 col = base * (0.05 + 0.95 * day) + base * uEmis * day;
    gl_FragColor = vec4(psxColor(col), 1.0);
}
`;

// ---- textured moons (Krelln / Arvon around Arrakis) -----------------------
const MOON_VERT = `
varying vec3 vN;
varying vec2 vUv;
void main() {
    vUv = uv;
    vN = normalize((modelMatrix * vec4(normal, 0.0)).xyz);
    gl_Position = projectionMatrix * viewMatrix * modelMatrix * vec4(position, 1.0);
}
`;
const MOON_FRAG = `
uniform sampler2D uMap;
uniform vec3 uSunDir;
uniform float uEmis;
varying vec3 vN;
varying vec2 vUv;
${PSX_GLSL}
void main() {
    vec3 base = texture2D(uMap, vUv).rgb;
    float mu = dot(normalize(vN), uSunDir);
    float day = smoothstep(-0.16, 0.28, mu);
    vec3 col = base * (0.055 + 0.945 * day) + base * uEmis;
    gl_FragColor = vec4(psxColor(col), 1.0);
}
`;

class Sky {
    constructor(scene) {
        this.scene = scene;
        this.time = CFG.START_HOUR;         // hours 0..24
        this.nightFactor = 0;

        // ---- orbital framework -------------------------------------------
        // Everything follows T^2 = 4*pi^2*a^3/mu with one mu per parent body,
        // in scene units and seconds. Pick ONE reference orbit (Dune around the
        // giant) and every satellite / belt radius gets its real orbital speed
        // from it instead of an arbitrary per-body constant.
        // Canopus system scale: the giant Ven is 10x Dune's radius, the
        // inner planets are Dune-sized, and Ven's moons are Dune-sized too.
        this.GS_ORBIT = 195000;    // giant -> star (Canopus); +50% distance from the star
        this.DUNE_ORBIT = 57200;   // Dune -> giant (2.2 x Ven radius: close & dramatic)
        this.GIANT_R = 26000;      // Ven radius (10 x Dune)
        this.T_DUNE = 1150;        // Dune's orbital period around the giant, s
        this.T_GIANT = 9000;       // giant's year around the star, s
        this.MU_GIANT = 4 * Math.PI * Math.PI * Math.pow(this.DUNE_ORBIT, 3) / (this.T_DUNE * this.T_DUNE);
        this.ORBIT_K = 2 * Math.PI * Math.pow(this.DUNE_ORBIT, 1.5) / this.T_DUNE;
        // one mu per parent: the sun's mu comes from the giant's year, and it
        // sets the periods of every other planet around the sun
        this.MU_SUN = 4 * Math.PI * Math.PI * Math.pow(this.GS_ORBIT, 3) / (this.T_GIANT * this.T_GIANT);
        this.DUNE_R = 2600;         // Dune's body radius (matches Planet.R)
        this.SKY_SCALE = 0.8;       // uniform scale of the whole sky (distances AND radii):
                                    // angular sizes and eclipse geometry stay true.
                                    // It must keep every sky body beyond the terrain
                                    // shell (~1 km): at 0.03 Dune's moons rendered only
                                    // 66-288 m from the camera, so near dunes depth-clipped
                                    // them and farther ridges were drawn behind them.
        this.SUN_RADIUS = 12000;    // Canopus model radius: larger than the inner planets (2400-6000),
                                    // small enough to leave their orbits clear; stylised
        this.eclipse = 1;           // fraction of the sun visible at the rider (1 = clear)

        this.sun = new THREE.DirectionalLight(0xffe8c0, 1.0);
        this.sun.castShadow = false;
        scene.add(this.sun);
        this.moon = new THREE.DirectionalLight(0x8fa8ff, 0.0);
        scene.add(this.moon);
        this.hemi = new THREE.HemisphereLight(0xbfd4ff, 0xc09060, 0.5);
        scene.add(this.hemi);

        this.fog = new THREE.Fog(0xd8c8a8, 60, 520);
        scene.fog = this.fog;
        scene.background = new THREE.Color(0xd8c8a8);

        this.sunDir = new THREE.Vector3(0, 1, 0);    // apparent sun from the rider (parallax)
        this.sunDirC = new THREE.Vector3(0, 1, 0);   // direction to the sun from Dune's centre
        this.giantSunDir = new THREE.Vector3(0, 1, 0); // direction to the sun from the giant
        this._uSunDir = { value: new THREE.Vector3(0, 1, 0) };
        this._buildGiant();
        this._buildSkyBodies();
        this._buildStars();
        this.giantGroup.scale.setScalar(this.SKY_SCALE);
        this._sunI = 1;
        // color keyframes over the day
        this.stops = [
            { h: 0,    sky: 0x02030a, fog: 0x0a0d18, sun: 0x223044, sunI: 0, amb: 0.10 },
            { h: 5,    sky: 0x05060e, fog: 0x12141f, sun: 0x30405c, sunI: 0, amb: 0.14 },
            { h: 6.5,  sky: 0x0a0810, fog: 0x6a3c28, sun: 0xff9a50, sunI: 0.5, amb: 0.28 },
            { h: 8,    sky: 0x060810, fog: 0x8a5c34, sun: 0xffd9a0, sunI: 1.05, amb: 0.45 },
            { h: 13,   sky: 0x04060c, fog: 0x906038, sun: 0xfff2dc, sunI: 1.2, amb: 0.5 },
            { h: 17.5, sky: 0x080610, fog: 0x7a4c30, sun: 0xffb060, sunI: 0.9, amb: 0.45 },
            { h: 19,   sky: 0x050408, fog: 0x4a281c, sun: 0xff7a38, sunI: 0.4, amb: 0.28 },
            { h: 20.5, sky: 0x03040a, fog: 0x0e0c16, sun: 0x30405c, sunI: 0, amb: 0.14 },
            { h: 24,   sky: 0x070a16, fog: 0x0b1020, sun: 0x223044, sunI: 0, amb: 0.10 },
        ];
        this._c = { sky: new THREE.Color(), fog: new THREE.Color(), sun: new THREE.Color() };
    }

    // the gas giant this planet orbits on a low orbit: it hangs HUGE in the
    // sky, rings tilted, with several moons circling in the ring plane
    _buildGiant() {
        this.giantGroup = new THREE.Group();
        this.giantMat = new THREE.ShaderMaterial({
            uniforms: {
                uTime: { value: 0 },
                uSunDir: { value: new THREE.Vector3(0, 1, 0) },
                uSunCol: { value: new THREE.Color(1, 1, 1) },
                uAmb: { value: new THREE.Color(0, 0, 0) },
                uEmissive: { value: new THREE.Color(0, 0, 0) },
            },
            vertexShader: GIANT_VERT,
            fragmentShader: GIANT_FRAG,
            fog: false,
        });
        this.giant = new THREE.Mesh(new THREE.SphereGeometry(this.GIANT_R, 18, 12), this.giantMat);
        this.giant.frustumCulled = false;
        this.giantGroup.add(this.giant);

        // ONE orbital plane for the whole system: the sun, the giant's year,
        // Dune's orbit and the moons + asteroid belt all share the giant's
        // equatorial plane. The giant's spin axis is its normal, so bands and
        // storms turn around the same equator the satellites orbit in.
        const orbitRot = new THREE.Euler(CFG.ORBIT_EULER[0], CFG.ORBIT_EULER[1], CFG.ORBIT_EULER[2]);
        this.orbitQ = new THREE.Quaternion().setFromEuler(orbitRot);

        // moons (and the belt) orbiting in the giant's equatorial plane
        this.moonPlane = new THREE.Group();
        this.moonPlane.quaternion.copy(this.orbitQ);
        this.giantGroup.add(this.moonPlane);
        this.moons = [];
        // Kepler's third law around the giant, tied to Dune's own orbit
        const KEPLER_K = this.ORBIT_K;
        const mdefs = [
            { name: 'Вен-I',   r: 2400, orb: 32000, col: 0xd8c8a8 },   // moons are Dune-sized
            { name: 'Вен-II',  r: 2000, orb: 38000, col: 0xb8a890 },
            { name: 'Вен-III', r: 2600, orb: 44000, col: 0xc8b090 },
            { name: 'Вен-IV',  r: 1900, orb: 50000, col: 0xa89878 },
        ];
        // canvas texture for a moon: base colour, noise mottling and a set of
        // meteor craters (dark bowl + light rim)
        const moonTexture = (colHex, seed) => {
            const c = document.createElement('canvas');
            c.width = 128; c.height = 64;
            const ctx = c.getContext('2d');
            const img = ctx.createImageData(128, 64);
            const nz = new Noise(seed);
            const br = (colHex >> 16) & 255, bg = (colHex >> 8) & 255, bb = colHex & 255;
            for (let y = 0; y < 64; y++) {
                for (let x = 0; x < 128; x++) {
                    // cylindrical 3D-noise lookup: seamless in longitude (no meridian seam)
                    const a = x / 128 * Math.PI * 2;
                    const ca = Math.cos(a), sa = Math.sin(a);
                    const n = nz.n3(ca * 1.21, sa * 1.21, y * 0.06) * 0.35
                            + nz.n3(ca * 3.44, sa * 3.44, y * 0.17 + 5.3) * 0.2;
                    const k = 0.72 + n;
                    const o = (y * 128 + x) * 4;
                    img.data[o] = Math.min(255, br * k);
                    img.data[o + 1] = Math.min(255, bg * k);
                    img.data[o + 2] = Math.min(255, bb * k);
                    img.data[o + 3] = 255;
                }
            }
            ctx.putImageData(img, 0, 0);
            // craters (drawn wrapped across the 0/128 longitude seam)
            const drawCrater = (cx, cy, rr) => {
                // bowl
                ctx.fillStyle = 'rgba(0,0,0,0.28)';
                ctx.beginPath(); ctx.arc(cx, cy, rr, 0, Math.PI * 2); ctx.fill();
                // bright rim (upper-left arc)
                ctx.strokeStyle = 'rgba(255,255,255,0.22)';
                ctx.lineWidth = Math.max(0.6, rr * 0.22);
                ctx.beginPath(); ctx.arc(cx, cy, rr, Math.PI * 0.9, Math.PI * 1.9); ctx.stroke();
                // shadow on the opposite rim
                ctx.strokeStyle = 'rgba(0,0,0,0.25)';
                ctx.beginPath(); ctx.arc(cx, cy, rr, Math.PI * -0.1, Math.PI * 0.9); ctx.stroke();
            };
            for (let k = 0; k < 26; k++) {
                const cx = 8 + Math.random() * 112;
                const cy = 6 + Math.random() * 52;
                const rr = 1.2 + Math.pow(Math.random(), 2) * 6;
                drawCrater(cx, cy, rr);
                drawCrater(cx - 128, cy, rr);
                drawCrater(cx + 128, cy, rr);
            }
            const tex = new THREE.CanvasTexture(c);
            tex.magFilter = tex.minFilter = THREE.NearestFilter;
            return tex;
        };
        for (let i = 0; i < mdefs.length; i++) {
            const d = mdefs[i];
            const moon = new THREE.Mesh(new THREE.SphereGeometry(d.r, 10, 8),
                new THREE.MeshLambertMaterial({ color: 0xffffff, map: moonTexture(d.col, 700 + i),
                                                fog: false }));
            moon.frustumCulled = false;
            this.moonPlane.add(moon);
            this.moons.push({ name: d.name, mesh: moon, orb: d.orb, r: d.r,
                              sp: KEPLER_K / Math.pow(d.orb, 1.5),
                              ang: Math.random() * 6.28 });
        }
        // ring plane basis in world space (planet orbits inside this plane)
        this.ringN = new THREE.Vector3(0, 1, 0).applyQuaternion(this.orbitQ).normalize();
        this.ringE1 = new THREE.Vector3(1, 0, 0).applyQuaternion(this.orbitQ)
            .addScaledVector(this.ringN, -new THREE.Vector3(1, 0, 0).applyQuaternion(this.orbitQ).dot(this.ringN))
            .normalize();
        this.ringE2 = new THREE.Vector3().crossVectors(this.ringN, this.ringE1).normalize();

        // ---- asteroid belt around the giant --------------------------------
        // Rocks are merged into one mesh per sub-ring (one draw call), but every
        // rock keeps its own centre, spin axis, phase and speed as vertex
        // attributes, so the vertex shader can tumble each of them separately.
        this._beltTime = 0;
        this.beltRings = [];
        const beltMat = new THREE.MeshLambertMaterial({ vertexColors: true, fog: false });
        beltMat.onBeforeCompile = (sh) => {
            sh.uniforms.uTime = { value: 0 };
            sh.vertexShader = 'attribute vec3 aCen;\n attribute vec3 aAx;\n attribute vec2 aRot;\n uniform float uTime;\n' +
                sh.vertexShader
                    .replace('#include <beginnormal_vertex>', `#include <beginnormal_vertex>
                        {
                            float ang0 = aRot.x + uTime * aRot.y;
                            float c0 = cos(ang0), s0 = sin(ang0);
                            objectNormal = objectNormal * c0 + cross(aAx, objectNormal) * s0
                                         + aAx * dot(aAx, objectNormal) * (1.0 - c0);
                        }`)
                    .replace('#include <begin_vertex>', `
                        vec3 transformed = vec3(position);
                        {
                            vec3 rel = transformed - aCen;
                            float ang = aRot.x + uTime * aRot.y;
                            float ca = cos(ang), sa = sin(ang);
                            rel = rel * ca + cross(aAx, rel) * sa + aAx * dot(aAx, rel) * (1.0 - ca);
                            transformed = aCen + rel;
                        }`);
            beltMat.userData.shader = sh;
        };
        this.beltMat = beltMat;
        // radii stay inside Dune's orbit (5900): a ring plane that reaches the
        // camera draws a giant dark band across the ground
        // the belt sits OUTSIDE Dune's orbit (Dune 57200, moons of Dune reach
        // ~64425, belt 73400..86700) so it never crosses Dune or its moons
        const beltRings = [
            { n: 70, r: 78500 }, { n: 64, r: 79500 },
            { n: 58, r: 80500 }, { n: 50, r: 81500 },
        ];
        const beltPal = [
            [0.72, 0.66, 0.55], [0.55, 0.48, 0.40], [0.82, 0.76, 0.64],
            [0.46, 0.42, 0.40], [0.66, 0.55, 0.44], [0.60, 0.58, 0.56],
        ];
        const rnd = (a, b) => a + Math.random() * (b - a);
        const m4 = new THREE.Matrix4(), nm3 = new THREE.Matrix3(), v3 = new THREE.Vector3();
        for (const rd of beltRings) {
            const pos = [], nor = [], col = [], cen = [], ax = [], rot = [], idx = [];
            const rocks = [];
            let vo = 0;
            for (let i = 0; i < rd.n; i++) {
                // shape variety: a few polyhedra, then random per-axis squash
                // enough polygons to read as a rock, not a crystal: icosahedron
                // detail 1 (80 tris) for small ones, detail 2 (320) for the big
                // ones; the 8/20-face shapes looked like tetrahedra
                const size = (4 + Math.pow(Math.random(), 1.8) * 42) * 6.2;
                const g = new THREE.IcosahedronGeometry(size, size > 16 ? 2 : 1);
                const p = g.attributes.position;
                const sx = rnd(0.82, 1.18), sy = rnd(0.78, 1.14), sz = rnd(0.82, 1.18);
                // round-ish potato: a SUM OF SMOOTH SPHERICAL HARMONICS gives
                // gentle lumps. The old per-corner random hash made neighbouring
                // corners jump to completely different radii — every rock was a
                // spiky shard. Coefficients are fixed per rock, so all copies of
                // a corner (non-indexed geometry) get the same value.
                const h = [0, 1, 2, 3, 4, 5, 6].map(() => Math.random() * 2 - 1);
                for (let k = 0; k < p.count; k++) {
                    const px = p.getX(k), py = p.getY(k), pz = p.getZ(k);
                    const l = Math.hypot(px, py, pz) || 1;
                    const dx = px / l, dy = py / l, dz = pz / l;
                    const f = 1
                        + 0.16 * h[0] * Math.sin(dx * 3.1 + h[1] * 2)
                        + 0.14 * h[2] * Math.sin(dy * 2.7 + h[3] * 2)
                        + 0.14 * h[4] * Math.sin(dz * 3.3 + h[5] * 2)
                        + 0.09 * h[6] * Math.sin((dx + dy) * 4.2 + h[1]);
                    p.setXYZ(k, px * f * sx, py * f * sy, pz * f * sz);
                }
                g.computeVertexNormals();
                // orbit position inside the ring (slight eccentricity + height)
                const aa = Math.random() * Math.PI * 2;
                const rr = rd.r * (0.94 + Math.random() * 0.12);
                const hh = (Math.random() - 0.5) * 300 * 6.2;
                const cx = Math.cos(aa) * rr, cy = hh, cz = Math.sin(aa) * rr;
                m4.makeRotationY(Math.random() * 6.28);
                m4.setPosition(cx, cy, cz);
                nm3.getNormalMatrix(m4);
                // own spin: random axis, slow random speed
                const axV = new THREE.Vector3(rnd(-1, 1), rnd(-1, 1), rnd(-1, 1));
                if (axV.lengthSq() < 1e-4) axV.set(0, 1, 0);
                axV.normalize();
                const ph = Math.random() * Math.PI * 2;
                const sp = rnd(0.008, 0.05) * (Math.random() < 0.5 ? -1 : 1);
                const base = beltPal[Math.floor(Math.random() * beltPal.length)];
                const shade = 0.72 + Math.random() * 0.5;
                let rmax = 0;
                for (let k = 0; k < p.count; k++) {
                    v3.fromBufferAttribute(p, k).applyMatrix4(m4);
                    const dr = Math.hypot(v3.x - cx, v3.y - cy, v3.z - cz);
                    if (dr > rmax) rmax = dr;
                    pos.push(v3.x, v3.y, v3.z);
                    v3.fromBufferAttribute(g.attributes.normal, k).applyMatrix3(nm3).normalize();
                    nor.push(v3.x, v3.y, v3.z);
                    col.push(base[0] * shade, base[1] * shade, base[2] * shade);
                    cen.push(cx, cy, cz);
                    ax.push(axV.x, axV.y, axV.z);
                    rot.push(ph, sp);
                }
                if (g.index) {
                    const gi = g.index.array;
                    for (let k = 0; k < gi.length; k++) idx.push(gi[k] + vo);
                } else {
                    for (let k = 0; k < p.count; k++) idx.push(vo + k);
                }
                vo += p.count;
                g.dispose();
                // occluder record for eclipses on Dune (centre + bounding radius)
                rocks.push({ x: cx, y: cy, z: cz, r: rmax, c: new THREE.Vector3() });
            }
            const bg = new THREE.BufferGeometry();
            bg.setAttribute('position', new THREE.BufferAttribute(new Float32Array(pos), 3));
            bg.setAttribute('normal', new THREE.BufferAttribute(new Float32Array(nor), 3));
            bg.setAttribute('color', new THREE.BufferAttribute(new Float32Array(col), 3));
            bg.setAttribute('aCen', new THREE.BufferAttribute(new Float32Array(cen), 3));
            bg.setAttribute('aAx', new THREE.BufferAttribute(new Float32Array(ax), 3));
            bg.setAttribute('aRot', new THREE.BufferAttribute(new Float32Array(rot), 2));
            bg.setIndex(idx);
            const mesh = new THREE.Mesh(bg, beltMat);
            mesh.frustumCulled = false;
            this.moonPlane.add(mesh);
            this.beltRings.push({ pts: mesh, sp: this.ORBIT_K / Math.pow(rd.r, 1.5), rocks });
        }

        // giantshine: the gas giant lights the player planet at night
        this.giantLight = new THREE.DirectionalLight(0xd8b48a, 0);
        this.scene.add(this.giantLight);

        this.scene.add(this.giantGroup);
        this.giantDir = new THREE.Vector3(0, 0.5, -1);
        this.orbitPhase = 1.2;
        this.yearPhase = 0.6;      // giant's slow orbit around the sun
        // Dune's spin axis: tilted against the ecliptic (= the ring plane),
        // which is what gives the seasons to the day/night circle
        this.spinAxis = this.ringN.clone().applyAxisAngle(this.ringE1, CFG.DUNE_AXIAL_TILT).normalize();
        this._helio = new THREE.Vector3();

        this._worldUp = new THREE.Vector3(0, 1, 0);
    }

    // ---- the rest of the star system: visible sun, other planets and the
    // two moons of Arrakis (Krelln and Arvon) --------------------------------
    _buildSkyBodies() {
        const scene = this.scene;
        // The Sun as a visible object: bright sphere + additive radial glow
        this.sunObj = new THREE.Mesh(new THREE.SphereGeometry(this.SUN_RADIUS * this.SKY_SCALE, 16, 12),
            new THREE.MeshBasicMaterial({ color: 0xfff8e2, fog: false }));
        this.sunObj.frustumCulled = false;
        scene.add(this.sunObj);
        const gc = document.createElement('canvas');
        gc.width = gc.height = 64;
        const g2 = gc.getContext('2d');
        const grad = g2.createRadialGradient(32, 32, 0, 32, 32, 32);
        grad.addColorStop(0.0, 'rgba(255,252,235,1)');
        grad.addColorStop(0.22, 'rgba(255,236,180,0.72)');
        grad.addColorStop(0.55, 'rgba(255,190,90,0.20)');
        grad.addColorStop(1.0, 'rgba(255,120,30,0)');
        g2.fillStyle = grad;
        g2.fillRect(0, 0, 64, 64);
        this.sunGlow = new THREE.Sprite(new THREE.SpriteMaterial({
            map: new THREE.CanvasTexture(gc), blending: THREE.AdditiveBlending,
            transparent: true, depthWrite: false, fog: false,
        }));
        const glowS = this.SUN_RADIUS * 1.9 * this.SKY_SCALE;
        this.sunGlow.scale.set(glowS, glowS, 1);
        this.sunGlow.frustumCulled = false;
        this.sunGlow.renderOrder = -80;
        scene.add(this.sunGlow);

        // planets orbiting the SINGLE sun (Kepler around MU_SUN). Order from
        // the star: Себан (1), Менарис (2), [Арракис/Дюна orbits Вен], Экстарис
        // (4, small gas giant), Вен (5, the huge gas giant rendered by
        // _buildGiant at GS_ORBIT), Ревона (6, icy edge).
        const pdefs = [
            { name: 'Себан',    a: 42000,  r: 2400, colA: 0x7a1c0c, colB: 0xffb43c, emis: 0.55, bands: 1.6, phase: 0.9, spin: 0.14, tilt: 0.20 },
            { name: 'Менарис',  a: 63000,  r: 2700, colA: 0xa87838, colB: 0xe8d8a8, emis: 0.08, bands: 1.1, phase: 2.6, spin: 0.10, tilt: 0.35 },
            { name: 'Экстарис', a: 81000,  r: 6000, colA: 0x2f6a72, colB: 0x9fd8c8, emis: 0.02, bands: 4.6, phase: 4.1, spin: 0.30, tilt: 0.45 },
            { name: 'Вен',      a: this.GS_ORBIT, r: this.GIANT_R, giant: true },
            { name: 'Ревона',   a: 367500, r: 1800, colA: 0x2f6f96, colB: 0xeaf7ff, emis: 0.04, bands: 1.4, phase: 5.4, spin: 0.08, tilt: 0.25 },
        ];
        this.planets = [];
        for (const d of pdefs) {
            const pl = {
                name: d.name, a: d.a, r: d.r, giant: !!d.giant, mesh: null,
                ang: d.phase || 0,
                sp: Math.sqrt(this.MU_SUN / (d.a * d.a * d.a)),
                spin: 0, spRate: d.spin || 0,
            };
            if (!d.giant) {
                const mat = new THREE.ShaderMaterial({
                    uniforms: {
                        uSunDir: this._uSunDir,
                        uColA: { value: new THREE.Color(d.colA) },
                        uColB: { value: new THREE.Color(d.colB) },
                        uBands: { value: d.bands },
                        uEmis: { value: d.emis },
                    },
                    vertexShader: PLANET_VERT,
                    fragmentShader: PLANET_FRAG,
                    fog: false,
                });
                const mesh = new THREE.Mesh(new THREE.SphereGeometry(d.r * this.SKY_SCALE, 14, 10), mat);
                mesh.frustumCulled = false;
                mesh.rotation.z = d.tilt || 0;
                scene.add(mesh);
                pl.mesh = mesh;
            }
            this.planets.push(pl);
        }

        // ---- the two moons of Arrakis (Dune) ------------------------------
        // They orbit Dune in its equatorial plane (normal = spinAxis), prograde.
        const muDune = CFG.G * this.DUNE_R * this.DUNE_R;
        let b1 = new THREE.Vector3(1, 0, 0).cross(this.spinAxis);
        if (b1.lengthSq() < 1e-4) b1.set(0, 0, 1);
        b1.normalize();
        const b2 = new THREE.Vector3().crossVectors(this.spinAxis, b1).normalize();
        this.duneMoonBasis = { b1, b2 };

        // procedural pixelated textures (128x64, nearest-filtered, PS1 look)
        const baseTex = (hex, seed, drawFn) => {
            const c = document.createElement('canvas');
            c.width = 128; c.height = 64;
            const ctx = c.getContext('2d');
            const img = ctx.createImageData(128, 64);
            const nz = new Noise(seed);
            const br = (hex >> 16) & 255, bg = (hex >> 8) & 255, bb = hex & 255;
            for (let y = 0; y < 64; y++) {
                for (let x = 0; x < 128; x++) {
                    const a = x / 128 * Math.PI * 2;
                    const ca = Math.cos(a), sa = Math.sin(a);
                    const n = nz.n3(ca * 1.21, sa * 1.21, y * 0.06 + 2.1) * 0.30
                            + nz.n3(ca * 3.22, sa * 3.22, y * 0.16) * 0.18;
                    const k = 0.78 + n;
                    const o = (y * 128 + x) * 4;
                    img.data[o] = Math.min(255, br * k);
                    img.data[o + 1] = Math.min(255, bg * k);
                    img.data[o + 2] = Math.min(255, bb * k);
                    img.data[o + 3] = 255;
                }
            }
            ctx.putImageData(img, 0, 0);
            drawFn(ctx);
            const tex = new THREE.CanvasTexture(c);
            tex.magFilter = tex.minFilter = THREE.NearestFilter;
            return tex;
        };

        // Креллн: dark spots forming a desert kangaroo-mouse (Muad'Dib)
        const drawKrelln = (ctx) => {
            ctx.save();
            ctx.translate(64, 35);
            ctx.rotate(-0.10);
            ctx.fillStyle = 'rgba(44, 36, 28, 0.88)';
            ctx.strokeStyle = 'rgba(44, 36, 28, 0.88)';
            ctx.lineCap = 'round';
            ctx.lineWidth = 3.2;
            ctx.beginPath(); ctx.moveTo(7, 6); ctx.quadraticCurveTo(28, 15, 37, -5); ctx.stroke();
            ctx.beginPath(); ctx.ellipse(0, 4, 9, 13, 0, 0, Math.PI * 2); ctx.fill();
            ctx.beginPath(); ctx.ellipse(-2, -11, 6.5, 6, 0, 0, Math.PI * 2); ctx.fill();
            ctx.beginPath(); ctx.ellipse(-8, -20, 3.2, 8, -0.35, 0, Math.PI * 2); ctx.fill();
            ctx.beginPath(); ctx.ellipse(3, -21, 3.2, 8, 0.35, 0, Math.PI * 2); ctx.fill();
            ctx.beginPath(); ctx.ellipse(-6, 15, 5.5, 3, 0.2, 0, Math.PI * 2); ctx.fill();
            ctx.beginPath(); ctx.ellipse(6, 15, 5.5, 3, -0.2, 0, Math.PI * 2); ctx.fill();
            ctx.beginPath(); ctx.ellipse(-6, -2, 2.2, 4.5, 0.3, 0, Math.PI * 2); ctx.fill();
            ctx.beginPath(); ctx.ellipse(4, -2, 2.2, 4.5, -0.3, 0, Math.PI * 2); ctx.fill();
            ctx.restore();
        };
        // Арвон: relief pattern of a human fist (knuckles, thumb, wrist)
        const drawArvon = (ctx) => {
            ctx.save();
            ctx.translate(64, 33);
            const dark = 'rgba(34, 28, 22, 0.62)';
            const light = 'rgba(255, 246, 224, 0.62)';
            const shapes = (dx, dy, fill) => {
                ctx.fillStyle = fill;
                ctx.fillRect(-9 + dx, 16 + dy, 18, 12);          // wrist
                ctx.beginPath(); ctx.ellipse(dx, 8 + dy, 15, 14, 0, 0, Math.PI * 2); ctx.fill();
                ctx.beginPath(); ctx.ellipse(-11 + dx, -10 + dy, 4.2, 9, -0.12, 0, Math.PI * 2); ctx.fill();
                ctx.beginPath(); ctx.ellipse(-4 + dx, -14 + dy, 4.2, 10, -0.04, 0, Math.PI * 2); ctx.fill();
                ctx.beginPath(); ctx.ellipse(3 + dx, -14 + dy, 4.2, 10, 0.04, 0, Math.PI * 2); ctx.fill();
                ctx.beginPath(); ctx.ellipse(10 + dx, -10 + dy, 4.0, 9, 0.12, 0, Math.PI * 2); ctx.fill();
                ctx.beginPath(); ctx.ellipse(-15 + dx, -1 + dy, 4.4, 9, -0.65, 0, Math.PI * 2); ctx.fill();
            };
            shapes(2.5, 3, dark);
            shapes(-0.7, -1.5, light);
            ctx.strokeStyle = 'rgba(48, 38, 28, 0.62)';
            ctx.lineWidth = 1.4;
            ctx.beginPath();
            ctx.moveTo(-8, -8); ctx.lineTo(-7, 5);
            ctx.moveTo(-1, -12); ctx.lineTo(-1, 4);
            ctx.moveTo(6, -9); ctx.lineTo(5, 5);
            ctx.stroke();
            ctx.restore();
        };

        const md = [
            { name: 'Креллн', orb: 4800, r: 225, hex: 0xc4b8a4, seed: 911, phase: 0.8, spin: 0.035, draw: drawKrelln },
            { name: 'Арвон',  orb: 7000, r: 180, hex: 0xb6aa96, seed: 912, phase: 3.5, spin: -0.028, draw: drawArvon },
        ];
        this.duneMoons = md.map((d) => {
            const mat = new THREE.ShaderMaterial({
                uniforms: {
                    uMap: { value: baseTex(d.hex, d.seed, d.draw) },
                    uSunDir: this._uSunDir,
                    uEmis: { value: 0.05 },
                },
                vertexShader: MOON_VERT,
                fragmentShader: MOON_FRAG,
                fog: false,
            });
            const mesh = new THREE.Mesh(new THREE.SphereGeometry(d.r * this.SKY_SCALE, 14, 10), mat);
            mesh.frustumCulled = false;
            scene.add(mesh);
            return {
                name: d.name, orb: d.orb, r: d.r, mesh,
                ang: d.phase, sp: Math.sqrt(muDune / (d.orb * d.orb * d.orb)),
                spin: 0, spRate: d.spin,
            };
        });

        this._pdir = new THREE.Vector3();
        this._mdir = new THREE.Vector3();
        this._mup = new THREE.Vector3();
        this._gVec = new THREE.Vector3();
        this._pVec = new THREE.Vector3();
        this._sVec = new THREE.Vector3();

        // ---- shadow casters for eclipses on Dune -------------------------
        // every moon/planet/giant is a sphere at its real position in the
        // heliocentric orbital plane; the Sun is the light source at the origin
        this._shadowBodies = [];
        const addShadowBody = (r) => {
            const b = { c: new THREE.Vector3(), r: r };
            this._shadowBodies.push(b);
            return b;
        };
        this._bodyGiant = addShadowBody(this.GIANT_R);
        for (const pl of this.planets) if (!pl.giant) pl.body = addShadowBody(pl.r);
        for (const m of this.moons) m.body = addShadowBody(m.mesh.geometry.parameters.radius);
        for (const m of this.duneMoons) m.body = addShadowBody(m.r);
        this._duneE1 = 0; this._duneE2 = 0;
        this._dunePos = new THREE.Vector3();
        this._sh = { n: new THREE.Vector3() };
        this._shadowMain = [];         // giant/planets/giant moons that can shade Dune
        this._shadowGiant = [];        // giant only (per-pixel map test, huge shadow)
        this._shadowSmall = [];        // planets/giant moons (rasterised shadow discs)
        this._beltActive = [];         // rocks currently near the sun-Dune line
        this._shadowAll = [];          // main + active belt rocks (single-point test)
    }

    // Stars sit beyond the farthest position any sky body can reach from the
    // rider (Ревона on the opposite side of the star from Dune). SKY_FAR is
    // the camera far plane the Game uses so the whole sky stays unclipped.
    _buildStars() {
        let maxA = 0;
        for (const p of this.planets) if (p.a > maxA) maxA = p.a;
        const reach = (maxA + this.GS_ORBIT + this.DUNE_ORBIT + this.DUNE_R + 2000) * this.SKY_SCALE;
        this.SKY_STAR_DIST = reach * 1.15;
        this.SKY_FAR = this.SKY_STAR_DIST * 1.25;
        const sg = new THREE.BufferGeometry();
        const sp = new Float32Array(600 * 3);
        const SR = this.SKY_STAR_DIST;
        for (let i = 0; i < 600; i++) {
            // uniform on the whole sphere: cos(theta) uniform in [-1, 1]
            const t = Math.random() * Math.PI * 2, p = Math.acos(Math.random() * 2 - 1);
            sp[i * 3] = Math.sin(p) * Math.cos(t) * SR;
            sp[i * 3 + 1] = Math.cos(p) * SR;
            sp[i * 3 + 2] = Math.sin(p) * Math.sin(t) * SR;
        }
        sg.setAttribute('position', new THREE.BufferAttribute(sp, 3));
        this.stars = new THREE.Points(sg, new THREE.PointsMaterial({
            color: 0xffffff, size: 2.2, sizeAttenuation: false,
            transparent: true, opacity: 0, fog: false,
        }));
        this.stars.frustumCulled = false;
        this.stars.renderOrder = -90;
        this.scene.add(this.stars);
    }

    // Refresh every occluder's heliocentric position (in the inertial frame
    // tied to ringE1/ringE2, before the daily sky rotation).
    _updateShadowBodies() {
        const E1 = this.ringE1, E2 = this.ringE2;
        const cy = Math.cos(this.yearPhase), sy = Math.sin(this.yearPhase);
        const co = Math.cos(this.orbitPhase), so = Math.sin(this.orbitPhase);
        const gA = this.GS_ORBIT * cy, gB = this.GS_ORBIT * sy;
        const dA = gA + this.DUNE_ORBIT * co, dB = gB + this.DUNE_ORBIT * so;
        this._duneE1 = dA; this._duneE2 = dB;
        this._dunePos.set(E1.x * dA + E2.x * dB, E1.y * dA + E2.y * dB, E1.z * dA + E2.z * dB);
        const setE = (out, a, b) => out.set(
            E1.x * a + E2.x * b, E1.y * a + E2.y * b, E1.z * a + E2.z * b);
        setE(this._bodyGiant.c, gA, gB);
        for (const pl of this.planets) {
            if (!pl.body) continue;
            setE(pl.body.c, pl.a * Math.cos(pl.ang), pl.a * Math.sin(pl.ang));
        }
        for (const m of this.moons) {
            if (!m.body) continue;
            // moonPlane = orbitQ: local X = ringE1, local Z = -ringE2
            setE(m.body.c, gA + m.orb * Math.cos(m.ang), gB - m.orb * Math.sin(m.ang));
        }
        const P = this._dunePos, b1 = this.duneMoonBasis.b1, b2 = this.duneMoonBasis.b2;
        for (const m of this.duneMoons) {
            const ca = Math.cos(m.ang), sa = Math.sin(m.ang);
            m.body.c.set(
                P.x + (b1.x * ca + b2.x * sa) * m.orb,
                P.y + (b1.y * ca + b2.y * sa) * m.orb,
                P.z + (b1.z * ca + b2.z * sa) * m.orb);
        }

        // Pre-filter every occluder by whether its shadow cone can touch
        // Dune at all (perpendicular distance to the sun->Dune line). This
        // drops almost everything outside an eclipse and keeps the per-pixel
        // shadow test cheap even with 242 belt rocks.
        const all = this._shadowAll, active = this._beltActive, main = this._shadowMain;
        const giantL = this._shadowGiant, smallL = this._shadowSmall;
        all.length = 0;
        active.length = 0;
        main.length = 0;
        giantL.length = 0;
        smallL.length = 0;
        const N = this.ringN;
        const pd = Math.sqrt(P.x * P.x + P.y * P.y + P.z * P.z) || 1;
        this._duneDist = pd;
        const uxP = -P.x / pd, uyP = -P.y / pd, uzP = -P.z / pd;   // Dune -> sun unit
        const asunC = Math.asin(Math.min(1, this.SUN_RADIUS / pd));
        const canHit = (cx, cy, cz, r) => {
            const vx = cx - P.x, vy = cy - P.y, vz = cz - P.z;
            const along = vx * uxP + vy * uyP + vz * uzP;
            if (along <= 0) return false;           // behind Dune, cannot cover the sun
            const perp2 = vx * vx + vy * vy + vz * vz - along * along;
            const lim = this.DUNE_R + r + along * asunC + 100;
            return perp2 <= lim * lim;
        };
        for (const b of this._shadowBodies) {
            if (canHit(b.c.x, b.c.y, b.c.z, b.r)) {
                main.push(b); all.push(b);
                if (b === this._bodyGiant) giantL.push(b); else smallL.push(b);
            }
        }
        // asteroid belt: each rock is an occluder sphere on its ring, rotating
        // with the ring mesh around the giant's axis (local Y of moonPlane)
        for (const br of this.beltRings) {
            const th = br.pts.rotation.y;
            const ct = Math.cos(th), st = Math.sin(th);
            for (const rk of br.rocks) {
                const xr = rk.x * ct + rk.z * st;
                const zr = -rk.x * st + rk.z * ct;
                const a = gA + xr, b = gB - zr, y = rk.y;
                const c = rk.c;
                c.set(E1.x * a + E2.x * b + N.x * y,
                      E1.y * a + E2.y * b + N.y * y,
                      E1.z * a + E2.z * b + N.z * y);
                if (!canHit(c.x, c.y, c.z, rk.r)) continue;
                active.push(rk);
                all.push(rk);
            }
        }
    }

    // Fraction (0..1) of the sun disc visible from the surface point whose
    // outward normal is `dir` in the Dune-fixed world frame. Every occluder
    // is a sphere; the sun is a disc of angular radius asin(SUN_RADIUS/dist).
    shadowAtDir(dir, list) {
        const n = this._sh.n;
        n.copy(dir).applyAxisAngle(this.spinAxis, -(this.daySpin || 0)); // world -> inertial
        const R = this.DUNE_R, P = this._dunePos;
        const Xx = P.x + R * n.x, Xy = P.y + R * n.y, Xz = P.z + R * n.z;
        const dS = Math.sqrt(Xx * Xx + Xy * Xy + Xz * Xz);
        if (dS <= this.SUN_RADIUS) return 0;
        const inv = 1 / dS;
        const ux = -Xx * inv, uy = -Xy * inv, uz = -Xz * inv;   // unit direction to the sun
        const sunA = this.SUN_RADIUS * inv;                     // ~angular radius of the sun
        let fac = 1;
        const bodies = list || this._shadowAll;
        for (let i = 0; i < bodies.length; i++) {
            const B = bodies[i];
            const vx = B.c.x - Xx, vy = B.c.y - Xy, vz = B.c.z - Xz;
            const along = vx * ux + vy * uy + vz * uz;
            if (along <= 0) continue;                           // behind the surface point
            const p2 = vx * vx + vy * vy + vz * vz - along * along;  // sq dist to sun ray
            const rho = along * sunA;                           // sun disc radius at the occluder
            const rB = B.r;
            const hi = rB + rho;
            if (p2 >= hi * hi) continue;                        // no overlap with the sun disc
            const p = Math.sqrt(p2 > 0 ? p2 : 0);
            let f;
            if (rB >= rho) {
                // occluder can cover the whole sun: 0 in umbra, 1 outside
                const lo = rB - rho;
                if (p <= lo) return 0;
                const t = (p - lo) / (2 * rho);
                f = t >= 1 ? 1 : t * t * (3 - 2 * t);
            } else {
                // smaller occluder: partial dip of the sun disc
                const q = rB / rho;
                if (p <= rho - rB) f = 1 - q * q;
                else {
                    const t = (p - (rho - rB)) / (2 * rB);
                    const cov = t >= 1 ? 0 : 1 - t * t * (3 - 2 * t);
                    f = 1 - cov * q * q;
                }
            }
            if (f < fac) fac = f;
        }
        return fac;
    }

    _sample(t) {
        const s = this.stops;
        let a = s[0], b = s[s.length - 1];
        for (let i = 0; i < s.length - 1; i++) {
            if (t >= s[i].h && t <= s[i + 1].h) { a = s[i]; b = s[i + 1]; break; }
        }
        const f = (t - a.h) / (b.h - a.h || 1);
        this._c.sky.setHex(a.sky).lerp(new THREE.Color(b.sky), f);
        this._c.fog.setHex(a.fog).lerp(new THREE.Color(b.fog), f);
        this._c.sun.setHex(a.sun).lerp(new THREE.Color(b.sun), f);
        const sunI = a.sunI + (b.sunI - a.sunI) * f;
        this._sunI = sunI;
        return { sunI, amb: a.amb + (b.amb - a.amb) * f };
    }

    update(dt, weather, upDir) {
        this.time = (this.time + dt * 24 / CFG.DAY_LENGTH) % 24;
        // Kepler: a lower orbit is a faster one
        // orbital motion straight from Kepler's third law
        this.orbitPhase = (this.orbitPhase + dt * this.ORBIT_K / Math.pow(this.DUNE_ORBIT, 1.5)) % (Math.PI * 2);
        this.yearPhase = (this.yearPhase + dt * Math.PI * 2 / this.T_GIANT) % (Math.PI * 2);
        // Jupiter's own axis is tilted against the ring / satellite plane: the
        // bands spin around a tilted axis while the rings and moons stay in the
        // orbital plane. Without this the whole system looked like a flat disc.
        // slow, stately rotation (was 0.05 rad/s — the bands raced across the sky)
        this.giantSpin = (this.giantSpin || 0) + dt * 0.03;
        const spinQ = this._giantSpinQ || (this._giantSpinQ = new THREE.Quaternion());
        spinQ.setFromAxisAngle(new THREE.Vector3(0, 1, 0), this.giantSpin);
        // the giant's axis is the orbital-plane normal, so its bands and storms
        // turn around the same equator the moons, belt and Dune orbit in
        this.giant.quaternion.copy(this.orbitQ).multiply(spinQ);
        for (const m of this.moons) m.ang += m.sp * dt;
        for (const br of this.beltRings) br.pts.rotation.y += br.sp * dt;
        // other planets around the sun and Dune's two moons (Kepler parents)
        for (const pl of this.planets) {
            if (!pl.mesh) continue;
            pl.ang = (pl.ang + pl.sp * dt) % (Math.PI * 2);
            pl.spin += pl.spRate * dt;
            pl.mesh.rotation.y = pl.spin;
        }
        for (const m of this.duneMoons) {
            m.ang = (m.ang + m.sp * dt) % (Math.PI * 2);
            m.spin += m.spRate * dt;
        }
        this._updateShadowBodies();
        // each asteroid tumbles around its own random axis (vertex shader)
        this._beltTime += dt;
        if (this.beltMat && this.beltMat.userData.shader) {
            this.beltMat.userData.shader.uniforms.uTime.value = this._beltTime;
        }

        // ---------------- one sun for the whole system --------------------
        // Everything is a direction as seen from Dune, inside the ecliptic
        // plane (= the giant's ring plane):
        //   giant  : GS_ORBIT from the sun, angle = yearPhase
        //   Dune   : DUNE_ORBIT from the giant, angle = orbitPhase
        // so Dune's heliocentric position — and with it the direction to the
        // sun — genuinely follows the giant's year instead of being a separate
        // cosmetic dial. Day and night then come from Dune's own rotation: the
        // surface turns once per day, so the apparent sun circles the spin axis.
        const cy = Math.cos(this.yearPhase), sy = Math.sin(this.yearPhase);
        const co = Math.cos(this.orbitPhase), so = Math.sin(this.orbitPhase);
        const a1 = this.GS_ORBIT * cy + this.DUNE_ORBIT * co;   // along ringE1
        const a2 = this.GS_ORBIT * sy + this.DUNE_ORBIT * so;   // along ringE2
        this._helio.copy(this.ringE1).multiplyScalar(-a1)
            .addScaledVector(this.ringE2, -a2).normalize();
        // The clock is LOCAL SOLAR TIME at the rider: the daily angle is
        // anchored so 12:00 puts the sun on his meridian, then time adds the
        // spin. In this Dune-fixed world frame the planet is what spins, so
        // the SAME daily angle below turns the whole inertial sky (sun, stars,
        // giant, moons, belt) around the spin axis — the sun stays fixed
        // relative to the stars, only the slow orbits move it.
        const up = upDir || this._worldUp;
        const upH = (this._upH || (this._upH = new THREE.Vector3()))
            .copy(up).addScaledVector(this.spinAxis, -up.dot(this.spinAxis));
        const sunH = (this._sunH || (this._sunH = new THREE.Vector3()))
            .copy(this._helio).addScaledVector(this.spinAxis, -this._helio.dot(this.spinAxis));
        let noonAng = 0;
        if (upH.lengthSq() > 1e-8 && sunH.lengthSq() > 1e-8) {
            upH.normalize(); sunH.normalize();
            const cr = (this._cr || (this._cr = new THREE.Vector3())).crossVectors(sunH, upH);
            noonAng = Math.atan2(cr.dot(this.spinAxis), sunH.dot(upH));
        }
        const spin = noonAng + ((this.time - 12) / 24) * Math.PI * 2;
        this.daySpin = spin;
        // global direction to the sun from Dune's centre, and the apparent
        // direction from the rider's surface point (parallax by DUNE_R): the
        // Sun, lighting and eclipse all use this same observer point
        this.sunDirC.copy(this._helio).applyAxisAngle(this.spinAxis, spin).normalize();
        const pdC = this._duneDist || 20000;
        this.sunDir.copy(this.sunDirC).multiplyScalar(pdC)
            .addScaledVector(up, -this.DUNE_R).normalize();
        // direction to the sun from the giant's own heliocentric position
        this.giantSunDir.set(
            -(this.ringE1.x * cy + this.ringE2.x * sy),
            -(this.ringE1.y * cy + this.ringE2.y * sy),
            -(this.ringE1.z * cy + this.ringE2.z * sy)
        ).normalize().applyAxisAngle(this.spinAxis, spin);
        // stars turn with the sun: both are fixed in inertial space, Dune spins
        this.stars.quaternion.setFromAxisAngle(this.spinAxis, spin);
        // world-space sun direction for body shaders (planets, Dune's moons)
        this._uSunDir.value.copy(this.sunDirC);

        // sun altitude over the LOCAL horizon (the radial), never world Y:
        // on a sphere the world Y says nothing about where you are standing
        const elev = this.sunDir.dot(up);
        const day = THREE.MathUtils.smoothstep(elev, -0.06, 0.16);
        const pal = this._sample(this.time);
        // High latitudes can have midnight sun / polar night: the clock
        // keyframes alone would give a dark "night" palette under a visible
        // sun (or daylight colours in polar night). Blend by real elevation.
        const forceDay = THREE.MathUtils.smoothstep(day, 0.55, 0.9);
        const forceNight = 1 - THREE.MathUtils.smoothstep(day, 0.08, 0.35);
        if (forceDay > 0) {
            const cSun = this._daySun || (this._daySun = new THREE.Color(0xfff2dc));
            const cFog = this._dayFog || (this._dayFog = new THREE.Color(0x906038));
            const cSky = this._daySky || (this._daySky = new THREE.Color(0x04060c));
            this._c.sun.lerp(cSun, forceDay);
            this._c.fog.lerp(cFog, forceDay);
            this._c.sky.lerp(cSky, forceDay);
        }
        if (forceNight > 0) {
            const nSun = this._nightSun || (this._nightSun = new THREE.Color(0x223044));
            const nFog = this._nightFog || (this._nightFog = new THREE.Color(0x0a0d18));
            const nSky = this._nightSky || (this._nightSky = new THREE.Color(0x02030a));
            this._c.sun.lerp(nSun, forceNight);
            this._c.fog.lerp(nFog, forceNight);
            this._c.sky.lerp(nSky, forceNight);
        }
        const ambPal = (pal.amb * (1 - forceNight) + 0.10 * forceNight) * (1 - forceDay)
            + 0.50 * forceDay;
        const sunIPal = Math.max(pal.sunI * (1 - forceNight), 1.15 * forceDay);
        this.nightFactor = 1 - day;
        this.sunAlt = elev;
        // solar eclipse at the rider: the giant, a planet or a moon covers the
        // sun disc -> direct sunlight drops
        this.eclipse = this.shadowAtDir(up);

        // ---- light budget: direct sun + reflected light from the giant/moons --
        // 1) the giant: its visible lit fraction from Dune comes from the true
        //    orbital positions (0 = night side toward Dune, 1 = fully lit)
        const fillNeed = day * (1 - this.eclipse);
        const giantLit = 0.5 * (1 - Math.cos(this.orbitPhase - this.yearPhase));
        const secG = this._secDir || (this._secDir = new THREE.Vector3());
        secG.copy(this.ringE1).multiplyScalar(-co).addScaledVector(this.ringE2, -so)
            .normalize().applyAxisAngle(this.spinAxis, spin);
        // 2) moons of the giant and of Dune: pick the brightest lit one as the
        //    fill direction (lit fraction x solid-angle weight r^2/d^2)
        const secB = this._secBest || (this._secBest = new THREE.Vector3());
        secB.set(0, 0, 0);
        const tmpM = this._mVec || (this._mVec = new THREE.Vector3());
        let bestW = 0, bestLit = 0;
        const considerMoon = (dx, dy, dz, rad) => {
            const len = Math.sqrt(dx * dx + dy * dy + dz * dz);
            if (len < 1e-3) return;
            const ux = dx / len, uy = dy / len, uz = dz / len;
            const lit = THREE.MathUtils.clamp(
                0.5 * (1 - (ux * this.sunDirC.x + uy * this.sunDirC.y + uz * this.sunDirC.z)), 0, 1);
            if (lit <= 0.001) return;
            const w = lit * (rad * rad) / (len * len);
            if (w > bestW) { bestW = w; bestLit = lit; secB.set(ux, uy, uz); }
        };
        for (const m of this.moons) {
            const ca = Math.cos(m.ang), sa = Math.sin(m.ang);
            tmpM.copy(this.ringE1).multiplyScalar(m.orb * ca)
                .addScaledVector(this.ringE2, -m.orb * sa)
                .applyAxisAngle(this.spinAxis, spin);
            const rad = m.mesh.geometry.parameters ? m.mesh.geometry.parameters.radius : 50;
            considerMoon(secG.x * this.DUNE_ORBIT + tmpM.x,
                         secG.y * this.DUNE_ORBIT + tmpM.y,
                         secG.z * this.DUNE_ORBIT + tmpM.z, rad);
        }
        for (const m of this.duneMoons) {
            const ca = Math.cos(m.ang), sa = Math.sin(m.ang);
            tmpM.copy(this.duneMoonBasis.b1).multiplyScalar(ca)
                .addScaledVector(this.duneMoonBasis.b2, sa)
                .applyAxisAngle(this.spinAxis, spin).multiplyScalar(m.orb);
            considerMoon(tmpM.x, tmpM.y, tmpM.z, m.r);
        }
        // reflected light only reaches the rider from bodies above his horizon
        const giantAbove = secG.dot(up) > 0.02;
        const moonAbove = bestW > 0 && secB.dot(up) > 0.02;
        const moonFill = Math.min(1, bestW / 4e-4) * (moonAbove ? 1 : 0);
        this._moonFill = moonFill;
        // reflected lights: strongest contribution when direct sun is eclipsed
        this.giantLight.intensity = Math.max(
            this.nightFactor * 0.45 * (0.35 + 0.65 * giantLit),
            fillNeed * 0.85 * giantLit * (giantAbove ? 1 : 0));
        if (moonAbove) this.moon.position.copy(secB).multiplyScalar(300);
        else this.moon.position.copy(this.sunDirC).multiplyScalar(-300);
        this.moon.intensity = this.nightFactor * 0.25 + fillNeed * 0.55 * moonFill * (0.4 + 0.6 * bestLit);

        this.sun.position.copy(this.sunDir).multiplyScalar(300);
        this.sun.color.copy(this._c.sun);
        this.sun.intensity = sunIPal * day * (0.08 + 0.92 * this.eclipse);

        this.hemi.intensity = ambPal * (0.55 + 0.45 * day);

        // the sky bodies are lit by the same sun, but they have to stay
        // readable at night (the giant is the whole point of the night sky)
        const selfLit = 0.10 + 0.32 * this.nightFactor;
        for (const m of this.moons) m.mesh.material.emissive.copy(this._c.sun).multiplyScalar(selfLit * 0.8);
        // animated giant weather: just uniform writes per frame
        this._giantTime = (this._giantTime || 0) + dt;
        const gu = this.giantMat.uniforms;
        // weather animation runs a little slower than real time too, so the
        // zonal jets and storm spirals drift instead of racing
        gu.uTime.value = this._giantTime * 0.6;
        gu.uSunDir.value.copy(this.giantSunDir);   // real light from the giant's heliocentric position
        gu.uSunCol.value.setRGB(1.0, 0.90, 0.74).multiplyScalar(0.62 + 0.38 * day);
        gu.uAmb.value.setRGB(0.10, 0.11, 0.15).multiplyScalar(0.55 + 0.45 * day);
        gu.uEmissive.value.copy(this._c.sun).multiplyScalar(selfLit);

        // weather blends fog toward storm orange and cuts visibility
        const storm = weather.stormFactor;
        // a solar eclipse darkens the sky/fog at the rider, but light reflected
        // from the lit giant / moons keeps it from going pitch black
        const fillSky = Math.min(1, giantLit * 0.75 + moonFill * 0.35);
        const eclDim = 1 - 0.45 * day * (1 - this.eclipse) * (1 - 0.6 * fillSky);
        const fogCol = this._c.fog.clone().lerp(new THREE.Color(0x5a2c14), storm * 0.75)
            .multiplyScalar(eclDim);
        const skyCol = this._c.sky.clone().lerp(new THREE.Color(0x140a06), storm * 0.8)
            .multiplyScalar(eclDim);
        this.fog.color.copy(fogCol);
        this.scene.background.copy(skyCol);
        const baseFar = 620 * (1 - storm * 0.75) * (1 - weather.hazeFactor * 0.35);
        this.fog.near = 40 + storm * 6;
        this.fog.far = Math.max(70, baseFar);
        this.fog.near = Math.min(this.fog.near, this.fog.far * 0.4);

        this.stars.material.opacity = Math.max(0.55, this.nightFactor - storm * 0.4);
    }

    updateVisuals(camera) {
        const cam = camera.position;
        const spin = this.daySpin || 0;
        const ax = this.spinAxis, k = this.SKY_SCALE;
        const ang = this.orbitPhase;
        const co = Math.cos(ang), so = Math.sin(ang);
        // true Dune -> giant vector in the daily-rotated world (|.| = DUNE_ORBIT)
        this._gVec.copy(this.ringE1).multiplyScalar(-this.DUNE_ORBIT * co)
            .addScaledVector(this.ringE2, -this.DUNE_ORBIT * so)
            .applyAxisAngle(ax, spin);
        // apparent direction from the camera (the same surface observer the
        // eclipse shadow uses); the whole sky is rendered at uniform scale k,
        // so angular sizes and occlusion match the shadow geometry exactly
        this.giantDir.copy(this._gVec).sub(cam).normalize();
        this._pVec.copy(this._gVec).sub(cam).multiplyScalar(k);
        this.giantGroup.position.copy(cam).add(this._pVec);
        this.giantGroup.quaternion.setFromAxisAngle(ax, spin);
        this.giantLight.position.copy(this.giantDir).multiplyScalar(100);
        for (const m of this.moons) {
            m.mesh.position.set(Math.cos(m.ang) * m.orb, 0, Math.sin(m.ang) * m.orb);
            // tidally locked: one axial rotation per orbit (one face to Ven),
            // so the cratered surface actually turns with the moon
            if (m.rot0 === undefined) m.rot0 = Math.random() * Math.PI * 2;
            m.mesh.rotation.y = Math.PI - m.ang + m.rot0;
        }

        this.stars.position.copy(cam);
        // the Sun: true scaled distance from the camera (parallax included)
        const pdC = this._duneDist || 20000;
        this._sVec.copy(this.sunDirC).multiplyScalar(pdC).sub(cam).multiplyScalar(k);
        this.sunObj.position.copy(cam).add(this._sVec);
        this.sunGlow.position.copy(this.sunObj.position);
        const alt = this.sunAlt === undefined ? this.sunDir.y : this.sunAlt;
        const sunUp = alt > -0.09;
        this.sunObj.visible = sunUp;
        this.sunGlow.visible = sunUp;

        // other planets: true heliocentric vector relative to Dune, camera
        // parallax, daily sky rotation, uniform scale
        const cy = Math.cos(this.yearPhase), sy = Math.sin(this.yearPhase);
        const dE1 = this.GS_ORBIT * cy + this.DUNE_ORBIT * co;
        const dE2 = this.GS_ORBIT * sy + this.DUNE_ORBIT * so;
        for (const pl of this.planets) {
            if (!pl.mesh) continue;
            const px = pl.a * Math.cos(pl.ang) - dE1;
            const py = pl.a * Math.sin(pl.ang) - dE2;
            this._pVec.copy(this.ringE1).multiplyScalar(px).addScaledVector(this.ringE2, py)
                .applyAxisAngle(ax, spin).sub(cam).multiplyScalar(k);
            pl.mesh.position.copy(cam).add(this._pVec);
        }

        // Dune's two moons: true orbit around Dune, scaled the same way. Hide
        // a moon only when its whole disc is below Dune's true spherical
        // horizon: the old flat tangent-plane test (dot > 0) cut the moon off
        // ~dip + angular radius early, so it popped out at the horizon.
        const camLen = cam.length();
        const upc = this._mup.copy(cam);
        if (camLen < 1) upc.set(0, 1, 0); else upc.divideScalar(camLen);
        const dip = camLen > this.DUNE_R
            ? Math.acos(Math.min(1, this.DUNE_R / camLen)) : 0;
        for (const m of this.duneMoons) {
            const ca = Math.cos(m.ang), sa = Math.sin(m.ang);
            this._mdir.copy(this.duneMoonBasis.b1).multiplyScalar(ca)
                .addScaledVector(this.duneMoonBasis.b2, sa)
                .applyAxisAngle(ax, spin).multiplyScalar(m.orb).sub(cam);
            const dist = this._mdir.length() || 1;
            const elev = Math.asin(THREE.MathUtils.clamp(this._mdir.dot(upc) / dist, -1, 1));
            const rho = Math.asin(Math.min(1, m.r / dist));
            const above = elev + rho > -dip;
            m.mesh.visible = above;
            if (above) {
                m.mesh.position.copy(cam).addScaledVector(this._mdir, k);
                m.mesh.rotation.y = m.spin;
            }
        }
    }

    clockString() {
        const h = Math.floor(this.time), m = Math.floor((this.time - h) * 60);
        return String(h).padStart(2, '0') + ':' + String(m).padStart(2, '0');
    }
}
