// Sand FX: wheel spray + wind-blown dust over the whole visible area.
// Particles are drawn with a custom point shader that takes a PER-PARTICLE
// WORLD SIZE, so dust 300 m away is still a couple of pixels instead of a
// sub-pixel dot: the wind is visible everywhere, not just around the bike.
class SandFX {
    constructor(scene, terrain, opts) {
        opts = opts || {};
        this.terrain = terrain;
        this.ambient = opts.ambient !== false;   // spawn wind-blown dust
        this.onDie = opts.onDie || null;         // callback (x,y,z) when a grain lands
        const mist = !!opts.mist;
        this.MAX = opts.max || 4200;
        this.pos = new Float32Array(this.MAX * 3);
        this.vel = new Float32Array(this.MAX * 3);
        this.size = new Float32Array(this.MAX);
        this.life = new Float32Array(this.MAX);
        for (let i = 0; i < this.MAX; i++) this.pos[i * 3 + 1] = -9999;
        const g = new THREE.BufferGeometry();
        g.setAttribute('position', new THREE.BufferAttribute(this.pos, 3));
        g.setAttribute('aSize', new THREE.BufferAttribute(this.size, 1));
        this.material = new THREE.ShaderMaterial({
            uniforms: {
                uColor: { value: new THREE.Color(opts.color !== undefined ? opts.color : 0xf6e3b8) },
                uScale: { value: 320 },
                uOpacity: { value: opts.opacity !== undefined ? opts.opacity : 0.55 },
            },
            vertexShader: `
                attribute float aSize;
                uniform float uScale;
                varying float vFade;
                void main() {
                    vec4 mv = modelViewMatrix * vec4(position, 1.0);
                    gl_Position = projectionMatrix * mv;
                    float d = max(-mv.z, 1.0);
                    // PIXELS, not blobs — and each pixel gets SMALLER the
                    // farther it is: 3 px up close, 1 px out at the horizon.
                    float nearF = 1.0 - smoothstep(25.0, 300.0, d);
                    float kw = 0.55 + 0.45 * clamp(aSize / 4.0, 0.0, 1.0);
                    gl_PointSize = clamp(${mist ? '2.0 + 5.5' : '1.0 + 2.4'} * nearF * kw + ${mist ? '1.6' : '0.0'}, 1.0, ${mist ? '7.0' : '3.4'});
                    vFade = 1.0 - smoothstep(${mist ? '220.0' : '90.0'}, ${mist ? '950.0' : '340.0'}, d);
                }`,
            fragmentShader: `
                uniform vec3 uColor;
                uniform float uOpacity;
                varying float vFade;
                void main() {
                    // square pixels (no round mask) — same look as the stars
                    gl_FragColor = vec4(uColor, uOpacity * vFade);
                }`,
            transparent: true,
            depthWrite: false,
        });
        this.points = new THREE.Points(g, this.material);
        this.points.frustumCulled = false;
        this.points.renderOrder = 5;
        scene.add(this.points);
        this.cursor = 0;
        this.dustTimer = 0;
        this._spawned = false;
        this._wasAlive = false;
        this._active = [];
        this._d = new THREE.Vector3();
        this._a1 = new THREE.Vector3();
        this._a2 = new THREE.Vector3();
        this._e1 = new THREE.Vector3(); this._e2 = new THREE.Vector3();
        this._dir = new THREE.Vector3();
    }

    // point size scale from the render target height and the camera fov
    setScale(h, fovDeg) {
        const f = 1 / Math.tan((fovDeg * Math.PI / 180) / 2);
        this.material.uniforms.uScale.value = h * 0.5 * f;
    }

    spawn(x, y, z, vx, vy, vz, life, size) {
        const i = this.cursor; this.cursor = (this.cursor + 1) % this.MAX;
        if (this.life[i] <= 0) this._active.push(i);
        this.pos[i * 3] = x; this.pos[i * 3 + 1] = y; this.pos[i * 3 + 2] = z;
        this.vel[i * 3] = vx; this.vel[i * 3 + 1] = vy; this.vel[i * 3 + 2] = vz;
        this.life[i] = life;
        this.size[i] = size;
        this._spawned = true;
    }

    // Sand kicked up by a wheel, built in the contact-patch frame:
    //  n            — surface normal at the contact point (the local "up")
    //  vx,vy,vz     — TANGENTIAL wheel velocity at the contact
    //  count, kick, back — particles, normal kick speed, how hard they are
    //                      thrown opposite the tyre travel
    wheel(x, y, z, vx, vy, vz, nx, ny, nz, count, kick = 3.2, back = 0.3) {
        let tx = -nz, ty = 0, tz = nx;
        if (Math.abs(nx) + Math.abs(nz) < 0.2) { tx = 0; ty = nz; tz = -ny; }
        const tl = Math.hypot(tx, ty, tz) || 1;
        tx /= tl; ty /= tl; tz /= tl;
        const bx = ny * tz - nz * ty, by = nz * tx - nx * tz, bz = nx * ty - ny * tx;
        for (let k = 0; k < count; k++) {
            const a = Math.random() * Math.PI * 2, sp = Math.random() * 2.4;
            const ca = Math.cos(a) * sp, sa = Math.sin(a) * sp;
            const upv = kick * (0.4 + Math.random() * 0.9);
            this.spawn(
                x + (tx * ca + bx * sa) * 0.06,
                y + (ty * ca + by * sa) * 0.06,
                z + (tz * ca + bz * sa) * 0.06,
                tx * ca + bx * sa - vx * back + nx * upv,
                ty * ca + by * sa - vy * back + ny * upv,
                tz * ca + bz * sa - vz * back + nz * upv,
                0.6 + Math.random() * 0.8,
                0.22 + Math.random() * 0.35
            );
        }
    }

    // radial burst (spice blow, worm eruption): n particles thrown along the
    // surface normal `n` with a spread, sized in metres
    burst(x, y, z, nx, ny, nz, n, speed, life, size) {
        for (let k = 0; k < n; k++) {
            const a = Math.random() * Math.PI * 2, sp = Math.random() * speed;
            // tangent basis around n
            let tx = -nz, ty = 0, tz = nx;
            if (Math.abs(nx) + Math.abs(nz) < 0.2) { tx = 0; ty = nz; tz = -ny; }
            const tl = Math.hypot(tx, ty, tz) || 1;
            tx /= tl; ty /= tl; tz /= tl;
            const bx = ny * tz - nz * ty, by = nz * tx - nx * tz, bz = nx * ty - ny * tx;
            const ca = Math.cos(a) * sp, sa = Math.sin(a) * sp;
            const up = speed * (0.35 + Math.random() * 0.9);
            this.spawn(
                x + tx * ca * 0.08 + bx * sa * 0.08,
                y + ty * ca * 0.08 + by * sa * 0.08,
                z + tz * ca * 0.08 + bz * sa * 0.08,
                tx * ca * 0.5 + bx * sa * 0.5 + nx * up,
                ty * ca * 0.5 + by * sa * 0.5 + ny * up,
                tz * ca * 0.5 + bz * sa * 0.5 + nz * up,
                life * (0.6 + Math.random() * 0.8),
                size * (0.6 + Math.random() * 0.9)
            );
        }
    }

    update(dt, wind, camera, storm) {
        if (!this.ambient) return this._integrate(dt, wind, storm);
        // ---- ambient dust, all over the visible area ----------------------
        // Spawned in a wide shell around the camera (out to the fog distance),
        // hugging the ground, with a size that makes it readable far away.
        const far = 340;
        const rad = this._dir.copy(camera.position).normalize();
        const e1 = this._e1.set(0, 1, 0).cross(rad);
        if (e1.lengthSq() < 1e-6) e1.set(1, 0, 0).cross(rad);
        e1.normalize();
        const e2 = this._e2.crossVectors(rad, e1).normalize();
        const R = this.terrain.R;
        const angMax = far / R;
        this.dustTimer -= dt;
        const rate = 0.022 + storm * 0.04;
        if (this.dustTimer <= 0) {
            this.dustTimer = rate;
            const n = 22 + Math.floor(storm * 120);
            for (let k = 0; k < n; k++) {
                const az = Math.random() * Math.PI * 2;
                const dist = Math.sqrt(Math.random()) * angMax;
                const cAz = Math.cos(az), sAz = Math.sin(az);
                const cD = Math.cos(dist), sD = Math.sin(dist);
                // scalar tangent basis, no per-particle allocations
                const tx = e1.x * cAz + e2.x * sAz;
                const ty = e1.y * cAz + e2.y * sAz;
                const tz = e1.z * cAz + e2.z * sAz;
                const d = this._a1.set(rad.x * cD + tx * sD,
                    rad.y * cD + ty * sD, rad.z * cD + tz * sD).normalize();
                const gy = this.terrain.radiusAt(d);
                const lift = gy + 0.3 + Math.pow(Math.random(), 2) * (7 + storm * 26);
                const sz = 1.1 + Math.random() * 4.2;
                const sp = 0.55 + Math.random() * 0.7;
                this.spawn(d.x * lift, d.y * lift, d.z * lift,
                    wind.x * sp, wind.y * sp + 0.25 + Math.random() * 0.7, wind.z * sp,
                    2.0 + Math.random() * 2.6, sz);
            }
        }
        this._integrate(dt, wind, storm);
    }

    _integrate(dt, wind, storm) {
        // Skip the whole 4200-slot loop + GPU uploads for empty systems: the
        // game runs several SandFX instances and most are idle most frames.
        const list = this._active;
        if (!this._spawned && list.length === 0) return;
        const p = this.pos, v = this.vel, L = this.life, S = this.size;
        const d = this._d;
        const wx = wind.x, wy = wind.y, wz = wind.z;
        let w = 0;
        for (let k = 0; k < list.length; k++) {
            const i = list[k];
            if (L[i] <= 0) continue;
            L[i] -= dt;
            if (L[i] <= 0) {
                if (this.onDie) this.onDie(p[i * 3], p[i * 3 + 1], p[i * 3 + 2]);
                p[i * 3 + 1] = -9999; S[i] = 0; continue;
            }
            const i3 = i * 3;
            const x = p[i3], y = p[i3 + 1], z = p[i3 + 2];
            const len = Math.sqrt(x * x + y * y + z * z) || 1;
            const il = 1 / len;
            const ux = x * il, uy = y * il, uz = z * il;
            v[i3] -= ux * 3.0 * dt;
            v[i3 + 1] -= uy * 3.0 * dt;
            v[i3 + 2] -= uz * 3.0 * dt;
            const alt = len - this.terrain.radiusAt(d.set(ux, uy, uz));
            const near = alt < 6 ? 1 - alt / 6 : 0;
            const wd = wx * ux + wy * uy + wz * uz;
            const fk = (2.5 + 6.0 * storm) * near * dt;
            v[i3] += (wx - ux * wd) * fk;
            v[i3 + 1] += (wy - uy * wd) * fk;
            v[i3 + 2] += (wz - uz * wd) * fk;
            const nx = x + v[i3] * dt, ny = y + v[i3 + 1] * dt, nz = z + v[i3 + 2] * dt;
            p[i3] = nx; p[i3 + 1] = ny; p[i3 + 2] = nz;
            if (nx * nx + ny * ny + nz * nz < 1) {
                L[i] = 0; p[i3 + 1] = -9999; S[i] = 0; continue;
            }
            const dl = Math.sqrt(nx * nx + ny * ny + nz * nz) || 1;
            if (dl - this.terrain.radiusAt(d.set(nx / dl, ny / dl, nz / dl)) < -0.6) {
                if (this.onDie) this.onDie(nx, ny, nz);
                L[i] = 0; p[i3 + 1] = -9999; S[i] = 0; continue;
            }
            list[w++] = i;
        }
        list.length = w;
        this._wasAlive = w > 0;
        this._spawned = false;
        this.points.geometry.attributes.position.needsUpdate = true;
        this.points.geometry.attributes.aSize.needsUpdate = true;
    }
}
