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

class Sky {
    constructor(scene) {
        this.scene = scene;
        this.time = CFG.START_HOUR;         // hours 0..24
        this.nightFactor = 0;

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

        // stars
        const sg = new THREE.BufferGeometry();
        const sp = new Float32Array(600 * 3);
        const SR = 2400;
        for (let i = 0; i < 600; i++) {
            const t = Math.random() * Math.PI * 2, p = Math.acos(Math.random() * 0.95);
            sp[i * 3] = Math.sin(p) * Math.cos(t) * 6000;
            sp[i * 3 + 1] = Math.cos(p) * 6000;
            sp[i * 3 + 2] = Math.sin(p) * Math.sin(t) * 6000;
        }
        sg.setAttribute('position', new THREE.BufferAttribute(sp, 3));
        this.stars = new THREE.Points(sg, new THREE.PointsMaterial({
            color: 0xffffff, size: 2.2, sizeAttenuation: false,
            transparent: true, opacity: 0, fog: false,
        }));
        this.stars.frustumCulled = false;
        this.stars.renderOrder = -90;
        scene.add(this.stars);

        // sun & moon discs
        const disc = (color, r) => {
            const m = new THREE.Mesh(new THREE.CircleGeometry(r, 16),
                new THREE.MeshBasicMaterial({ color, fog: false }));
            m.frustumCulled = false;
            scene.add(m);
            return m;
        };
        this.sunDisc = disc(0xffd070, 26);
        this.moonDisc = disc(0xdfe6ff, 16);

        this.sunDir = new THREE.Vector3(0, 1, 0);
        this._buildDome();
        this._buildGiant();
        this._sunI = 1;
        // color keyframes over the day
        this.stops = [
            { h: 0,    sky: 0x070a16, fog: 0x0a0d18, sun: 0x223044, sunI: 0, amb: 0.10 },
            { h: 5,    sky: 0x141a30, fog: 0x161a2c, sun: 0x30405c, sunI: 0, amb: 0.14 },
            { h: 6.5,  sky: 0x6a5a8c, fog: 0x9a5a3c, sun: 0xff9a50, sunI: 0.45, amb: 0.28 },
            { h: 8,    sky: 0x9ec2e8, fog: 0xd8a868, sun: 0xffd9a0, sunI: 0.95, amb: 0.5 },
            { h: 13,   sky: 0xa8cdf0, fog: 0xe0b47c, sun: 0xfff2dc, sunI: 1.15, amb: 0.55 },
            { h: 17.5, sky: 0xa8927e, fog: 0xd89058, sun: 0xffb060, sunI: 0.85, amb: 0.45 },
            { h: 19,   sky: 0x7a4a58, fog: 0x8a4a34, sun: 0xff7a38, sunI: 0.4, amb: 0.28 },
            { h: 20.5, sky: 0x1a1834, fog: 0x141020, sun: 0x30405c, sunI: 0, amb: 0.14 },
            { h: 24,   sky: 0x070a16, fog: 0x0b1020, sun: 0x223044, sunI: 0, amb: 0.10 },
        ];
        this._c = { sky: new THREE.Color(), fog: new THREE.Color(), sun: new THREE.Color() };
    }

    // the gas giant this planet orbits on a low orbit: it hangs HUGE in the
    // sky, rings tilted, with several moons circling in the ring plane
    // sky dome: per-vertex atmospheric scattering, planet far below
    _buildDome() {
        const geo = new THREE.SphereGeometry(3500, 36, 18);
        const mat = new THREE.ShaderMaterial({
            side: THREE.BackSide,
            depthWrite: false,
            uniforms: {
                uSunDir: { value: new THREE.Vector3(0, 1, 0) },
                uSunI: { value: 22.0 },
                uDayF: { value: 1.0 },
            },
            vertexShader: `
                uniform vec3 uSunDir;
                uniform float uSunI;
                varying vec3 vColor;
                varying vec3 vDir;
                ` + ATMOS_GLSL + `
                void main() {
                    vec3 wp = (modelMatrix * vec4(position, 1.0)).xyz;
                    vec3 rd = normalize(wp - cameraPosition);
                    vec3 r0 = cameraPosition;
                    vColor = atmosphere(rd, r0, uSunDir, uSunI,
                        2600.0, 3050.0,
                        vec3(2.75e-3, 6.5e-3, 1.12e-2), 4e-3,
                        140.0, 40.0, 0.758);
                    vDir = rd;
                    gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
                }
            `,
            fragmentShader: `
                varying vec3 vColor;
                varying vec3 vDir;
                uniform float uDayF;
                uniform vec3 uSunDir;
                void main() {
                    vec3 c = vColor;
                    // analytic horizon haze fixes the undersampled dark band
                    // and adds warm twilight glow around the sun's azimuth
                    float hor = (1.0 - smoothstep(0.0, 0.05, abs(vDir.y))) * 0.7;
                    vec3 sh = normalize(vec3(uSunDir.x, 0.0, uSunDir.z));
                    float az = pow(max(dot(normalize(vec3(vDir.x, 0.0, vDir.z)), sh), 0.0), 6.0);
                    vec3 warm = mix(vec3(0.25, 0.12, 0.08), vec3(1.0, 0.62, 0.3), uDayF);
                    vec3 pale = mix(vec3(0.07, 0.07, 0.12), vec3(0.93, 0.7, 0.42), uDayF);
                    vec3 haze = mix(pale, warm, az);
                    c = mix(c, haze, hor * 0.75);
                    gl_FragColor = vec4(c, 1.0);
                }
            `,
        });
        this.dome = new THREE.Mesh(geo, mat);
        this.dome.frustumCulled = false;
        this.dome.renderOrder = -100;
        this.scene.add(this.dome);
    }

    _buildGiant() {
        const c = document.createElement('canvas');
        c.width = 128; c.height = 64;
        const ctx = c.getContext('2d');
        const img = ctx.createImageData(128, 64);
        const nz = new Noise(555);
        const pal = [[0.78, 0.62, 0.42], [0.88, 0.76, 0.55], [0.62, 0.44, 0.30], [0.83, 0.68, 0.48]];
        for (let y = 0; y < 64; y++) {
            const band = Math.sin(y * 0.45 + nz.n1(y * 0.3) * 2.2);
            const p = pal[Math.abs(Math.floor(band * 1.99 + 2)) % 4];
            for (let x = 0; x < 128; x++) {
                const w = 0.85 + nz.n2(x * 0.08, y * 0.2) * 0.3;
                img.data[(y * 128 + x) * 4] = Math.min(255, p[0] * 255 * w);
                img.data[(y * 128 + x) * 4 + 1] = Math.min(255, p[1] * 255 * w);
                img.data[(y * 128 + x) * 4 + 2] = Math.min(255, p[2] * 255 * w);
                img.data[(y * 128 + x) * 4 + 3] = 255;
            }
        }
        ctx.putImageData(img, 0, 0);
        const tex = new THREE.CanvasTexture(c);
        tex.magFilter = tex.minFilter = THREE.NearestFilter;

        this.giantGroup = new THREE.Group();
        this.giant = new THREE.Mesh(new THREE.SphereGeometry(3400, 18, 12),
            new THREE.MeshLambertMaterial({ map: tex, fog: false }));
        this.giant.frustumCulled = false;
        this.giantGroup.add(this.giant);

        // rings: flat bands of vertex-colored quads
        const NB = 9, SEG = 30, r0 = 4400, r1 = 7200;
        const pos = [], col = [];
        const bandCol = [[0.85, 0.72, 0.5], [0.6, 0.45, 0.32], [0.75, 0.62, 0.45], [0.5, 0.4, 0.3]];
        for (let b = 0; b < NB; b++) {
            const ra = r0 + (r1 - r0) * b / NB, rb = r0 + (r1 - r0) * (b + 1) / NB;
            const cc = bandCol[b % 4];
            const dim = 0.55 + 0.45 * Math.sin(b * 2.1);
            for (let sg = 0; sg < SEG; sg++) {
                const a0 = sg / SEG * Math.PI * 2, a1 = (sg + 1) / SEG * Math.PI * 2;
                const push = (r, a) => pos.push(Math.cos(a) * r, 0, Math.sin(a) * r);
                const ca = cc.map(v => v * dim);
                push(ra, a0); push(rb, a0); push(ra, a1);
                push(ra, a1); push(rb, a0); push(rb, a1);
                for (let k = 0; k < 6; k++) col.push(ca[0], ca[1], ca[2]);
            }
        }
        const rg = new THREE.BufferGeometry();
        rg.setAttribute('position', new THREE.BufferAttribute(new Float32Array(pos), 3));
        rg.setAttribute('color', new THREE.BufferAttribute(new Float32Array(col), 3));
        this.rings = new THREE.Mesh(rg, new THREE.MeshLambertMaterial({
            vertexColors: true, transparent: true, opacity: 0.85,
            fog: false, side: THREE.DoubleSide,
        }));
        this.rings.frustumCulled = false;
        this.rings.rotation.set(-0.55, 0.3, 0.15);
        this.giantGroup.add(this.rings);

        // moons sharing the ring plane
        this.moonPlane = new THREE.Group();
        this.moonPlane.rotation.copy(this.rings.rotation);
        this.giantGroup.add(this.moonPlane);
        this.moons = [];
        // Kepler's third law: angular speed ~ orb^-1.5 (inner moons faster)
        const KEPLER_K = 2600;
        const mdefs = [
            { r: 90,  orb: 5200, col: 0xd8c8a8 },
            { r: 60,  orb: 6300, col: 0xb8a890 },
            { r: 130, orb: 7400, col: 0xc8b090 },
            { r: 50,  orb: 4800, col: 0xa89878 },
        ];
        for (let i = 0; i < mdefs.length; i++) {
            const d = mdefs[i];
            const moon = new THREE.Mesh(new THREE.SphereGeometry(d.r, 8, 6),
                new THREE.MeshLambertMaterial({ color: d.col, fog: false }));
            moon.frustumCulled = false;
            this.moonPlane.add(moon);
            this.moons.push({ mesh: moon, orb: d.orb, sp: KEPLER_K / Math.pow(d.orb, 1.5),
                              ang: Math.random() * 6.28 });
        }
        // ring plane basis in world space (planet orbits inside this plane)
        this.ringN = new THREE.Vector3(0, 1, 0).applyQuaternion(this.moonPlane.quaternion).normalize();
        this.ringE1 = new THREE.Vector3(1, 0, 0).applyQuaternion(this.moonPlane.quaternion)
            .addScaledVector(this.ringN, -new THREE.Vector3(1, 0, 0).applyQuaternion(this.moonPlane.quaternion).dot(this.ringN))
            .normalize();
        this.ringE2 = new THREE.Vector3().crossVectors(this.ringN, this.ringE1).normalize();

        // asteroid belt circling the GIANT in the ring plane:
        // 4 sub-rings with Kepler differential rotation (inner faster)
        this.beltRings = [];
        const ringDefs = [
            { n: 260, r: 4800, sp: 2600 / Math.pow(4800, 1.5) },
            { n: 240, r: 5500, sp: 2600 / Math.pow(5500, 1.5) },
            { n: 220, r: 6300, sp: 2600 / Math.pow(6300, 1.5) },
            { n: 180, r: 7000, sp: 2600 / Math.pow(7000, 1.5) },
        ];
        for (const rd of ringDefs) {
            const ap = new Float32Array(rd.n * 3);
            for (let i = 0; i < rd.n; i++) {
                const aa = Math.random() * Math.PI * 2;
                const rr = rd.r * (0.92 + Math.random() * 0.16);
                const hh = (Math.random() - 0.5) * 220;
                ap[i * 3] = Math.cos(aa) * rr;
                ap[i * 3 + 1] = hh;
                ap[i * 3 + 2] = Math.sin(aa) * rr;
            }
            const ag = new THREE.BufferGeometry();
            ag.setAttribute('position', new THREE.BufferAttribute(ap, 3));
            const pts = new THREE.Points(ag, new THREE.ShaderMaterial({
                transparent: true, depthWrite: false, fog: false,
                uniforms: { uPx: { value: 900 } },
                vertexShader: `
                    uniform float uPx;
                    void main() {
                        vec4 mv = modelViewMatrix * vec4(position, 1.0);
                        float dist = max(1.0, -mv.z);
                        gl_PointSize = clamp(uPx * 55.0 / dist, 2.0, 11.0);
                        gl_Position = projectionMatrix * mv;
                    }
                `,
                fragmentShader: `
                    void main() {
                        vec2 c = gl_PointCoord - vec2(0.5);
                        float d = length(c) * 2.0;
                        float a = smoothstep(1.0, 0.55, d) * 0.9;
                        if (a < 0.05) discard;
                        gl_FragColor = vec4(0.72, 0.66, 0.53, a);
                    }
                `,
            }));
            pts.frustumCulled = false;
            this.moonPlane.add(pts);
            this.beltRings.push({ pts, sp: rd.sp });
        }

        // giantshine: the gas giant lights the player planet at night
        this.giantLight = new THREE.DirectionalLight(0xd8b48a, 0);
        this.scene.add(this.giantLight);

        this.scene.add(this.giantGroup);
        this.giantDir = new THREE.Vector3(0, 0.5, -1);
        this.orbitPhase = 1.2;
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

    update(dt, weather) {
        this.time = (this.time + dt * 24 / CFG.DAY_LENGTH) % 24;
        this.orbitPhase = (this.orbitPhase + dt * Math.PI * 2 / 1800) % (Math.PI * 2);
        this.giant.rotation.y += dt * 0.03;
        for (const m of this.moons) m.ang += m.sp * dt;
        for (const br of this.beltRings) br.pts.rotation.y += br.sp * dt;
        this.giantLight.intensity = this.nightFactor * 0.45;
        const th = (this.time / 24) * Math.PI * 2 - Math.PI / 2;
        this.sunDir.set(Math.cos(th), Math.sin(th), 0.35).normalize();
        const elev = Math.max(0, this.sunDir.y);
        const pal = this._sample(this.time);
        this.nightFactor = 1 - THREE.MathUtils.clamp(elev * 4 + pal.sunI, 0, 1);

        this.sun.position.copy(this.sunDir).multiplyScalar(300);
        this.sun.color.copy(this._c.sun);
        this.sun.intensity = pal.sunI;
        const dayF = THREE.MathUtils.clamp(elev * 4 + 0.12, 0.02, 1);
        this.dome.material.uniforms.uSunDir.value.copy(this.sunDir);
        this.dome.material.uniforms.uSunI.value = 1.5 + 20.5 * dayF;
        this.dome.material.uniforms.uDayF.value = THREE.MathUtils.clamp(elev * 3.5 + 0.1, 0.03, 1);
        this.moon.position.copy(this.sunDir).multiplyScalar(-300);
        this.moon.position.y = Math.abs(this.moon.position.y);
        this.moon.intensity = this.nightFactor * 0.25;
        this.hemi.intensity = pal.amb;

        // weather blends fog toward storm orange and cuts visibility
        const storm = weather.stormFactor;
        const fogCol = this._c.fog.clone().lerp(new THREE.Color(0xc07840), storm * 0.8);
        const skyCol = this._c.sky.clone().lerp(new THREE.Color(0xb06030), storm * 0.85);
        this.fog.color.copy(fogCol);
        this.scene.background.copy(skyCol);
        const baseFar = 900 * (1 - storm * 0.75) * (1 - weather.hazeFactor * 0.35);
        this.fog.near = 40 + storm * 6;
        this.fog.far = Math.max(70, baseFar);
        this.fog.near = Math.min(this.fog.near, this.fog.far * 0.4);

        this.stars.material.opacity = Math.max(0, this.nightFactor - storm * 0.8) * 0.9;
    }

    updateVisuals(camera) {
        this.dome.position.copy(camera.position);
        const ang = this.orbitPhase;
        this.giantDir.copy(this.ringE1).multiplyScalar(Math.cos(ang))
            .addScaledVector(this.ringE2, Math.sin(ang)).normalize();
        this.giantGroup.position.copy(camera.position).addScaledVector(this.giantDir, 8000);
        this.giantLight.position.copy(this.giantDir).multiplyScalar(100);
        for (const m of this.moons) {
            m.mesh.position.set(Math.cos(m.ang) * m.orb, 0, Math.sin(m.ang) * m.orb);
        }

        this.stars.position.copy(camera.position);
        this.sunDisc.position.copy(camera.position).addScaledVector(this.sunDir, 4000);
        this.sunDisc.lookAt(camera.position);
        this.moonDisc.position.copy(camera.position).addScaledVector(this.sunDir, -4000);
        this.moonDisc.lookAt(camera.position);
        const sunUp = this.sunDir.y > -0.05;
        const moonUp = this.sunDir.y < 0.05;
        this.sunDisc.visible = sunUp;
        this.moonDisc.visible = moonUp;
    }

    clockString() {
        const h = Math.floor(this.time), m = Math.floor((this.time - h) * 60);
        return String(h).padStart(2, '0') + ':' + String(m).padStart(2, '0');
    }
}
