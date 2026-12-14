// Sand particle FX: wheel spray and ambient wind-blown dust.
class SandFX {
    constructor(scene, terrain) {
        this.terrain = terrain;
        this.MAX = 2200;
        this.pos = new Float32Array(this.MAX * 3);
        this.vel = new Float32Array(this.MAX * 3);
        this.life = new Float32Array(this.MAX);
        for (let i = 0; i < this.MAX; i++) this.pos[i * 3 + 1] = -9999;
        const g = new THREE.BufferGeometry();
        g.setAttribute('position', new THREE.BufferAttribute(this.pos, 3));
        this.points = new THREE.Points(g, new THREE.PointsMaterial({
            color: 0xd9b26a, size: 0.28, transparent: true, opacity: 0.5,
            depthWrite: false, sizeAttenuation: true,
        }));
        this.points.frustumCulled = false;
        scene.add(this.points);
        this.cursor = 0;
        this.dustTimer = 0;
    }

    spawn(x, y, z, vx, vy, vz, life) {
        const i = this.cursor; this.cursor = (this.cursor + 1) % this.MAX;
        this.pos[i * 3] = x; this.pos[i * 3 + 1] = y; this.pos[i * 3 + 2] = z;
        this.vel[i * 3] = vx; this.vel[i * 3 + 1] = vy; this.vel[i * 3 + 2] = vz;
        this.life[i] = life;
    }

    // Sand kicked up by a wheel. The spray is built in the CONTACT-PATCH frame:
    //  n          — surface normal at the contact point (the local "up")
    //  vx,vy,vz   — TANGENTIAL wheel velocity at the contact
    //  n, kick, back — particle count, normal kick speed, how hard the spray is
    //                  thrown opposite the tyre travel
    // t/b are a tangent basis of that patch, so the scatter stays on the surface
    // everywhere on the planet instead of always using world X/Z and world +Y.
    wheel(x, y, z, vx, vy, vz, nx, ny, nz, count, kick = 3.2, back = 0.3) {
        // tangent basis of the contact patch
        let tx = -nz, ty = 0, tz = nx;
        if (Math.abs(nx) + Math.abs(nz) < 0.2) { tx = 0; ty = nz; tz = -ny; }
        const tl = Math.hypot(tx, ty, tz) || 1;
        tx /= tl; ty /= tl; tz /= tl;
        const bx = ny * tz - nz * ty, by = nz * tx - nx * tz, bz = nx * ty - ny * tx;
        for (let k = 0; k < count; k++) {
            const a = Math.random() * Math.PI * 2, sp = Math.random() * 2.4;
            const ca = Math.cos(a) * sp, sa = Math.sin(a) * sp;
            const upv = kick * (0.4 + Math.random() * 0.9);
            const sc = 0.35 + Math.random() * 0.25;
            this.spawn(
                x + (tx * ca + bx * sa) * 0.06,
                y + (ty * ca + by * sa) * 0.06,
                z + (tz * ca + bz * sa) * 0.06,
                tx * ca + bx * sa - vx * back + nx * upv,
                ty * ca + by * sa - vy * back + ny * upv,
                tz * ca + bz * sa - vz * back + nz * upv,
                0.6 + Math.random() * 0.8 * sc
            );
        }
    }

    update(dt, wind, camera, storm) {
        // ambient dust carried by the wind near the camera (the incoming wind is
        // the local tangent wind, so the dust always blows along the ground)
        this.dustTimer -= dt;
        const rate = 0.02 + storm * 0.16;
        if (this.dustTimer <= 0) {
            this.dustTimer = rate;
            const n = 4 + Math.floor(storm * 40);
            for (let k = 0; k < n; k++) {
                const ang = Math.random() * Math.PI * 2;
                const dist = 6 + Math.random() * 34;
                const x = camera.position.x + Math.cos(ang) * dist - wind.x * 0.5;
                const z = camera.position.z + Math.sin(ang) * dist - wind.z * 0.5;
                const y0 = camera.position.y;
                const len0 = Math.hypot(x, y0, z) || 1;
                const gy = this.terrain.radiusAtXYZ(x, y0, z);
                const lift = gy + 0.15 + Math.random() * 2.4;
                this.spawn(x / len0 * lift, y0 / len0 * lift, z / len0 * lift,
                    wind.x * (0.5 + Math.random() * 0.5), 0.4 + Math.random(), wind.z * (0.5 + Math.random() * 0.5),
                    1.6 + Math.random() * 1.6);
            }
        }
        // integrate
        const p = this.pos, v = this.vel, L = this.life;
        for (let i = 0; i < this.MAX; i++) {
            if (L[i] <= 0) continue;
            L[i] -= dt;
            if (L[i] <= 0) { p[i * 3 + 1] = -9999; continue; }
            const i3 = i * 3;
            // radial sand gravity (toward planet center) + wind drag
            const il = 1 / (Math.hypot(p[i3], p[i3 + 1], p[i3 + 2]) || 1);
            const ux = p[i3] * il, uy = p[i3 + 1] * il, uz = p[i3 + 2] * il;
            v[i3]     -= ux * 3.0 * dt;
            v[i3 + 1] -= uy * 3.0 * dt;
            v[i3 + 2] -= uz * 3.0 * dt;
            const alt = 1 / il - this.terrain.radiusAtXYZ(p[i3], p[i3 + 1], p[i3 + 2]);
            const near = Math.max(0, 1 - alt / 4);
            // wind along the local surface (tangent projection)
            const wd = wind.x * ux + wind.y * uy + wind.z * uz;
            const k = 2.5 * near * dt;
            v[i3]     += (wind.x - ux * wd) * k;
            v[i3 + 1] += (wind.y - uy * wd) * k;
            v[i3 + 2] += (wind.z - uz * wd) * k;
            p[i3] += v[i3] * dt; p[i3 + 1] += v[i3 + 1] * dt; p[i3 + 2] += v[i3 + 2] * dt;
            if (1 / il - this.terrain.radiusAtXYZ(p[i3], p[i3 + 1], p[i3 + 2]) < -0.4) {
                L[i] = 0; p[i3 + 1] = -9999;
            }
        }
        this.points.geometry.attributes.position.needsUpdate = true;
    }
}
