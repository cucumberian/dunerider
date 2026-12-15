// Motocross bike: spring suspension on deformable sand, traction, wheelies,
// flips in the air, crashes. Simplified rigid body with 2 suspension wheels.
const WORLD_UP = new THREE.Vector3(0, 1, 0);
// ---- lateral rider/bike balance model --------------------------------------
const RIDER_SHIFT_MAX = 0.6;    // max lateral rider COG shift, m
const LEAN_H = 0.7;             // effective bike+rider COG height, m
const GRIP_MU = 1.05;           // tyre lateral friction coefficient on sand
const LONG_MU = 1.05;           // longitudinal traction coefficient (sand/dirt)
const BAL_KP = 1.5, BAL_KD = 0.6;
const LEAN_TURN_MAX = 1.0;      // max lean-demand from cornering, rad
const BAL_DAMP = 3.2;           // roll-rate damping from tyres / rider
const LEAN_TIP = 1.2;           // absolute lean beyond which it goes down
const IMPACT_ABSORB = 0.035;    // speed fraction lost per m/s of normal impact
const SAND_CLIMB_LOSS = 0.75;   // extra uphill rolling loss in deep sand

function normAngle(a) {
    while (a > Math.PI) a -= Math.PI * 2;
    while (a < -Math.PI) a += Math.PI * 2;
    return a;
}

class Bike {
    constructor(scene, terrain) {
        this.terrain = terrain;
        this.rayHerd = null;            // set by the game: solid sand-ray bodies
        this._onRay = false;            // legacy alias of _onStruct
        this._onStruct = false;         // standing on a solid support structure
        this._stepOnStruct = false;
        this._nearStruct = false;
        this.wheelVel = 0;            // rear wheel rim speed, m/s (engine/brake driven)
        this.frontWheelVel = 0;       // front wheel rolls with the surface
        this.wheelSlip = 0;
        this._platVel = new THREE.Vector3();
        this._surfD = new THREE.Vector3();
        this.inCave = false; this._wasInCave = false;
        this._cq = {}; this._cqW = [{}, {}];
        this._caveN = new THREE.Vector3();
        this.pos = new THREE.Vector3(0, 3, 300);
        this.vel = new THREE.Vector3();
        this.pitch = 0; this.roll = 0;
        this.lean = 0; this.leanRate = 0;   // physical roll about the contact line
        this.riderSide = 0;                 // -1..1 lateral rider weight shift
        this._impact = 0;                   // hardest ground hit this frame, m/s
        this._impactDir = new THREE.Vector3();
        this._instab = 0;                   // accumulated loss-of-balance 0..1
        this._crashHint = 0;                // side to fall to when it gives up
        this._fallTimer = 0;                // seconds spent wobbling above threshold
        this._landLock = 0;                 // brief reduced auto-balance after touchdown
        this.pitchRate = 0; this.yawRate = 0;
        this.up = new THREE.Vector3(0, 1, 0);
        this.contacts = [false, false];     // front, rear
        this.lens = [CFG.SUS_REST, CFG.SUS_REST];
        this.prevLens = [CFG.SUS_REST, CFG.SUS_REST];
        this.springF = 0;
        this.groundTime = 0;
        this.sink = 0;
        // tricks
        this.air = false; this.airTime = 0; this.rotAcc = 0;
        this.wheelieTime = 0; this.wheelieAwarded = false;
        this.stoppieTime = 0;
        // crash
        this.crashed = false; this.crashTimer = 0;
        this.events = [];
        this.speedKmh = 0;
        this._gp = 0;                 // smoothed target pitch (kills voxel-step noise)
        this._tv = new THREE.Vector3();
        this._tv2 = new THREE.Vector3();
        this._rs1 = new THREE.Vector3();
        this._rs2 = new THREE.Vector3();
        this._airRad = new THREE.Vector3();
        this._airVH = new THREE.Vector3();
        this._airLand = new THREE.Vector3();
        this._airN = new THREE.Vector3();
        this._airHd = new THREE.Vector3();
        this._airSide = new THREE.Vector3();
        this._airPitchTarget = 0;
        this._airProx = 0;
        this._slopeF = 0;
        this._slopeR = 0;
        this.weightShift = 0;   // rider C.o.G. offset, +1 back / -1 forward
        this.boostVis = 0;      // smoothed Shift-boost amount (for the flame FX)
        this.boostFuel = 1;     // 0..1 boost tank: drains while boosting, recharges
        this.boosting = false;
        this.crashDir = 1;      // which way the bike topples when it goes down
        // C.o.G. in the chassis frame: ~0.62 m above the contact patch and a
        // little behind the axle midpoint (rider + engine, a dirt bike is rear
        // heavy). Landing checks use this point, not the chassis origin.
        this.COG_H = 0.62; this.COG_F = -0.06;
        this._airCog = new THREE.Vector3();
        this._land = { f: new THREE.Vector3(), r: new THREE.Vector3(), mid: new THREE.Vector3(),
                       ax: new THREE.Vector3(), lat: new THREE.Vector3(),
                       wp: new THREE.Vector3(), wd: new THREE.Vector3() };
        this._lastRight = new THREE.Vector3(1, 0, 0);
        this._lastFwd = new THREE.Vector3(0, 0, 1);
        this.stuckTime = 0;
        this.groundSm = [0, 0];       // stair-smoothed ground under each wheel
        this.wheelGy = [0, 0];
        this._frontContact = new THREE.Vector3(); this._rearContact = new THREE.Vector3();
        this._sn = new THREE.Vector3();   // surface normal at the contact patch
        this.springVec = new THREE.Vector3();  // suspension force in world space
        this._nG = new THREE.Vector3();        // ground normal under the chassis
        this._cg = this._cg || new THREE.Vector3();
        this._gndSm = 0;              // smoothed ground under the bike center
        this._tmp = { n: new THREE.Vector3(), n0: new THREE.Vector3(), rad: new THREE.Vector3(), w: new THREE.Vector3(), right: new THREE.Vector3(), fwd: new THREE.Vector3(),
                      fwdP: new THREE.Vector3(), off: new THREE.Vector3(), w: new THREE.Vector3(),
                      wp: new THREE.Vector3(), wd: new THREE.Vector3(), nW: new THREE.Vector3(),
                      up0: new THREE.Vector3(), upAx: new THREE.Vector3(),
                      velH: new THREE.Vector3(), side: new THREE.Vector3(),
                      cor: new THREE.Vector3(), cen: new THREE.Vector3() };
        this._buildMesh(scene);
    }

    _buildMesh(scene) {
        const g = this.group = new THREE.Group();
        // low-poly but much richer motocross bike: wheels with rims/spokes/
        // knobs/brake discs, twin forks, swingarm + chain, finned engine with
        // exhaust, radiator, fenders, number plates, tail, plus an articulated
        // rider (helmet + visor, shoulder/hip pivots for the animations).
        const M = {
            body: new THREE.MeshLambertMaterial({ color: 0xd06820 }),
            bodyDk: new THREE.MeshLambertMaterial({ color: 0xa44e16 }),
            dark: new THREE.MeshLambertMaterial({ color: 0x24262c }),
            tire: new THREE.MeshLambertMaterial({ color: 0x18181c }),
            rim: new THREE.MeshLambertMaterial({ color: 0xa2a8b0 }),
            metal: new THREE.MeshLambertMaterial({ color: 0x7a8088 }),
            engine: new THREE.MeshLambertMaterial({ color: 0x4a4f58 }),
            chrome: new THREE.MeshLambertMaterial({ color: 0xc6cbd3 }),
            seat: new THREE.MeshLambertMaterial({ color: 0x1b1815 }),
            suit: new THREE.MeshLambertMaterial({ color: 0x8a7a52 }),
            suit2: new THREE.MeshLambertMaterial({ color: 0x6d6042 }),
            skin: new THREE.MeshLambertMaterial({ color: 0xc8a078 }),
            helmet: new THREE.MeshLambertMaterial({ color: 0xd9d3c5 }),
            visor: new THREE.MeshLambertMaterial({ color: 0x18283a }),
            boot: new THREE.MeshLambertMaterial({ color: 0x2a2622 }),
            lamp: new THREE.MeshLambertMaterial({ color: 0xfff4cc }),
            plate: new THREE.MeshLambertMaterial({ color: 0xe8e2d0 }),
        };
        const box = (parent, w, h, d, mat, x, y, z, rx = 0, ry = 0, rz = 0) => {
            const m = new THREE.Mesh(new THREE.BoxGeometry(w, h, d), mat);
            m.position.set(x, y, z); m.rotation.set(rx, ry, rz);
            parent.add(m); return m;
        };
        const cyl = (parent, rt, rb, h, mat, x, y, z, rx = 0, ry = 0, rz = 0, seg = 10) => {
            const m = new THREE.Mesh(new THREE.CylinderGeometry(rt, rb, h, seg), mat);
            m.position.set(x, y, z); m.rotation.set(rx, ry, rz);
            parent.add(m); return m;
        };
        const sph = (parent, r, mat, x, y, z, sx = 1, sy = 1, sz = 1, seg = 8) => {
            const m = new THREE.Mesh(new THREE.SphereGeometry(r, seg, Math.max(4, seg - 2)), mat);
            m.position.set(x, y, z); m.scale.set(sx, sy, sz);
            parent.add(m); return m;
        };
        // cylinder between two points (forks, swingarm, exhaust, frame tubes)
        const tube = (parent, p1, p2, r, mat, seg = 8) => {
            const a = new THREE.Vector3(p1[0], p1[1], p1[2]);
            const b = new THREE.Vector3(p2[0], p2[1], p2[2]);
            const d = b.clone().sub(a);
            const m = new THREE.Mesh(new THREE.CylinderGeometry(r, r, d.length(), seg), mat);
            m.position.copy(a).add(b).multiplyScalar(0.5);
            m.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), d.normalize());
            parent.add(m); return m;
        };
        // ---- wheels ---------------------------------------------------------
        const makeWheel = (R, W, rear) => {
            const w = new THREE.Group();
            // tyre
            cyl(w, R, R, W, M.tire, 0, 0, 0, 0, 0, Math.PI / 2, 14);
            // knobs around the tread
            const kn = rear ? 9 : 8;
            for (let k = 0; k < kn; k++) {
                const a = (k / kn) * Math.PI * 2;
                box(w, W + 0.02, 0.075, 0.075, M.tire, 0, Math.cos(a) * (R - 0.01), Math.sin(a) * (R - 0.01), a);
            }
            // rim + hub
            cyl(w, R * 0.62, R * 0.62, W * 0.86, M.rim, 0, 0, 0, 0, 0, Math.PI / 2, 12);
            cyl(w, 0.085, 0.085, W * 1.06, M.metal, 0, 0, 0, 0, 0, Math.PI / 2, 8);
            // spokes
            for (let k = 0; k < 3; k++) {
                box(w, 0.022, R * 1.18, 0.022, M.metal, 0, 0, 0, (k / 3) * Math.PI);
            }
            if (rear) {
                cyl(w, R * 0.4, R * 0.4, 0.03, M.metal, W * 0.62, 0, 0, 0, 0, Math.PI / 2, 10);
            } else {
                cyl(w, R * 0.48, R * 0.48, 0.025, M.chrome, -W * 0.62, 0, 0, 0, 0, Math.PI / 2, 12);
                box(w, 0.05, 0.10, 0.06, M.body, -W * 0.68, 0, 0);       // caliper
            }
            return w;
        };
        this.wheelF = makeWheel(CFG.WHEEL_R, 0.15, false);
        this.wheelF.position.set(0, -CFG.SUS_REST, CFG.WHEELBASE / 2);
        this.wheelF.rotation.order = 'YXZ';   // steer (Y) first, then spin (X)
        g.add(this.wheelF);
        this.wheelR = makeWheel(CFG.WHEEL_R * 1.06, 0.24, true);
        this.wheelR.position.set(0, -CFG.SUS_REST, -CFG.WHEELBASE / 2);
        g.add(this.wheelR);

        // ---- chassis --------------------------------------------------------
        const c = this.chassis = new THREE.Group();
        g.add(c);
        const WB = CFG.WHEELBASE;
        // frame spars + steering head
        tube(c, [0, 0.34, 0.30], [0, 0.62, -0.30], 0.055, M.metal);
        tube(c, [0, 0.80, 0.36], [0, 0.98, 0.44], 0.05, M.dark);
        box(c, 0.09, 0.12, 0.5, M.metal, 0, 0.30, -0.32, -0.12);
        // fuel tank: main body + top ridge + shrouds
        box(c, 0.40, 0.26, 0.56, M.body, 0, 0.76, 0.20, 0.06);
        box(c, 0.24, 0.10, 0.50, M.body, 0, 0.90, 0.18, 0.08);
        box(c, 0.07, 0.34, 0.40, M.bodyDk, -0.20, 0.66, 0.42, 0.12, 0, 0.05);
        box(c, 0.07, 0.34, 0.40, M.bodyDk, 0.20, 0.66, 0.42, 0.12, 0, -0.05);
        box(c, 0.30, 0.06, 0.22, M.chrome, 0, 0.90, 0.44, 0.35);       // filler cap
        // seat + tail
        box(c, 0.30, 0.11, 0.60, M.seat, 0, 0.86, -0.42, -0.04);
        box(c, 0.24, 0.13, 0.30, M.body, 0, 0.88, -0.82, -0.18);
        box(c, 0.20, 0.05, 0.34, M.dark, 0, 0.76, -1.00, -0.35);       // rear fender
        // side number plates
        box(c, 0.03, 0.26, 0.34, M.plate, -0.20, 0.66, -0.62, 0, 0, 0.12);
        box(c, 0.03, 0.26, 0.34, M.plate, 0.20, 0.66, -0.62, 0, 0, -0.12);
        // front number plate + headlight
        box(c, 0.26, 0.24, 0.03, M.plate, 0, 0.94, 0.63, -0.32);
        cyl(c, 0.11, 0.11, 0.09, M.lamp, 0, 0.80, 0.66, Math.PI / 2, 0, 0, 10);
        cyl(c, 0.12, 0.06, 0.10, M.dark, 0, 0.80, 0.60, -Math.PI / 2, 0, 0, 10);
        // radiators
        box(c, 0.34, 0.24, 0.05, M.metal, 0, 0.60, 0.52, 0.22);
        // engine: crankcase, cylinder, head, skid plate
        cyl(c, 0.17, 0.17, 0.34, M.engine, 0, 0.26, 0.04, 0, 0, Math.PI / 2, 10);
        box(c, 0.24, 0.30, 0.24, M.engine, 0, 0.46, 0.18, -0.22);
        box(c, 0.28, 0.08, 0.28, M.metal, 0, 0.62, 0.24, -0.22);
        box(c, 0.06, 0.10, 0.06, M.chrome, 0, 0.68, 0.20, -0.22);      // spark plug
        box(c, 0.26, 0.04, 0.44, M.metal, 0, 0.06, 0.18, 0.08);        // skid plate
        // exhaust: header down the right side, then a long muffler
        tube(c, [0.13, 0.60, 0.30], [0.18, 0.36, 0.52], 0.035, M.chrome, 6);
        tube(c, [0.18, 0.36, 0.52], [0.20, 0.32, 0.10], 0.035, M.chrome, 6);
        tube(c, [0.20, 0.32, 0.10], [0.20, 0.36, -0.50], 0.04, M.chrome, 6);
        cyl(c, 0.075, 0.065, 0.56, M.chrome, 0.20, 0.38, -0.78, Math.PI / 2, 0, 0, 8);
        cyl(c, 0.045, 0.07, 0.10, M.dark, 0.20, 0.38, -1.07, Math.PI / 2, 0, 0, 8);
        // Rear suspension: the swingarm and the chain are AIMED every frame from
        // their pivot to the real rear axle (which moves with the suspension),
        // otherwise they hang in the air while the wheel travels.
        const unitCyl = (r, mat, seg = 6) => {
            const m = new THREE.Mesh(new THREE.CylinderGeometry(r, r, 1, seg), mat);
            c.add(m); return m;
        };
        // Rear linkage kinematics: the swingarm is a RIGID arm of fixed length
        // that rotates about its pivot, so the rear axle travels on an ARC.
        // (Earlier it was stretched to reach the wheel — that looked like the
        // damper extending all the time.)
        this._rearPivot = { y: 0.02, z: -0.28 };
        {
            const dy0 = -CFG.SUS_REST - this._rearPivot.y;
            const dz0 = -WB / 2 - this._rearPivot.z;
            const L = Math.hypot(dy0, dz0);
            this._rearArm = { L, dy0, dz0, delta: Math.atan2(-dz0, dy0), f: 0.42 };
            // shock rest geometry: frame mount -> point on the swingarm
            const top = { y: 0.62, z: -0.34 };
            const by = this._rearPivot.y + 0.42 * dy0;
            const bz = this._rearPivot.z + 0.42 * dz0;
            this._shockTop = top;
            this._shockRest = Math.hypot(by - top.y, bz - top.z);
        }
        this._swingArms = [unitCyl(0.032, M.metal), unitCyl(0.032, M.metal)];
        this._chain = new THREE.Mesh(new THREE.BoxGeometry(0.035, 1, 0.05), M.dark);
        c.add(this._chain);
        this._shock = new THREE.Mesh(new THREE.CylinderGeometry(0.045, 0.045, 1, 6), M.chrome);
        c.add(this._shock);
        this._spring = new THREE.Mesh(new THREE.CylinderGeometry(0.062, 0.062, 1, 8), M.body);
        c.add(this._spring);
        // footpegs
        box(c, 0.46, 0.04, 0.06, M.metal, 0, 0.10, -0.10);
        // ONE fork axis (steering head -> front axle at rest). Both the fixed
        // upper tubes and the chrome sliders lie exactly on it — with two
        // separately placed segments the fork had a visible kink at the joint.
        const FT = { y: 0.88, z: 0.40 };            // top of the fork
        const FA = { y: -CFG.SUS_REST, z: WB / 2 }; // front axle at rest
        {
            const dy = FA.y - FT.y, dz = FA.z - FT.z;
            const dl = Math.hypot(dy, dz) || 1e-4;
            this._forkAxis = { y: dy / dl, z: dz / dl, len: dl, top: FT };
        }
        const FD = this._forkAxis;
        this._forkTops = [-0.12, 0.12];
        this._forkSliders = [];
        for (const sx of [-0.12, 0.12]) {
            // upper tube: top -> 62% down the axis (fixed to the frame)
            tube(c, [sx, FT.y, FT.z],
                    [sx, FT.y + FD.y * FD.len * 0.62, FT.z + FD.z * FD.len * 0.62], 0.032, M.dark, 6);
            const sl = new THREE.Mesh(new THREE.CylinderGeometry(0.042, 0.042, 1, 6), M.chrome);
            c.add(sl);
            this._forkSliders.push(sl);
        }
        // fork brace: small block perpendicular to the axis at the slider top
        const braceY = FT.y + FD.y * FD.len * 0.62, braceZ = FT.z + FD.z * FD.len * 0.62;
        box(c, 0.28, 0.05, 0.10, M.metal, 0, braceY, braceZ, Math.atan2(FD.z, FD.y));
        // front fender (moves with the lower fork legs)
        this._frontFender = [
            box(c, 0.19, 0.04, 0.46, M.body, 0, 0.05, 1.02, 0.16),
            box(c, 0.19, 0.06, 0.14, M.body, 0, 0.14, 0.80, 0.55),
        ];
        for (const f of this._frontFender) {
            f.userData.by = f.position.y; f.userData.bz = f.position.z;
        }
        // boost flame at the muffler tip (shown while Shift is held)
        this._boostFlame = new THREE.Mesh(new THREE.ConeGeometry(0.085, 0.6, 6),
            new THREE.MeshBasicMaterial({ color: 0xffb24a, transparent: true, opacity: 0.75 }));
        this._boostFlame.position.set(0.20, 0.38, -1.40);
        this._boostFlame.rotation.x = -Math.PI / 2;   // cone points backwards
        this._boostFlame.visible = false;
        c.add(this._boostFlame);

        // handlebar group (steers with the input)
        this.bar = new THREE.Group();
        this.bar.position.set(0, 1.02, 0.46);
        g.add(this.bar);
        cyl(this.bar, 0.022, 0.022, 0.72, M.dark, 0, 0, 0, 0, 0, Math.PI / 2, 6);
        cyl(this.bar, 0.032, 0.032, 0.14, M.body, -0.34, 0, 0, 0, 0, Math.PI / 2, 6);
        cyl(this.bar, 0.032, 0.032, 0.14, M.body, 0.34, 0, 0, 0, 0, Math.PI / 2, 6);
        box(this.bar, 0.10, 0.14, 0.08, M.metal, 0, 0, 0.02);         // clamp
        box(this.bar, 0.14, 0.02, 0.03, M.chrome, -0.28, -0.03, 0.07);
        box(this.bar, 0.14, 0.02, 0.03, M.chrome, 0.28, -0.03, 0.07);

        // ---- rider (articulated: torso/head/shoulder/hip pivots) ------------
        this.rider = new THREE.Group();
        this.rider.position.set(0, 0.78, -0.20);
        g.add(this.rider);
        const torso = this.riderTorso = new THREE.Group();
        torso.position.set(0, 0.02, 0.02);
        torso.rotation.x = 0.35;
        this.rider.add(torso);
        box(torso, 0.34, 0.44, 0.24, M.suit, 0, 0.22, 0);
        box(torso, 0.28, 0.26, 0.06, M.suit2, 0, 0.28, 0.13);          // chest protector
        box(torso, 0.40, 0.11, 0.20, M.suit, 0, 0.44, 0);              // shoulders
        box(torso, 0.30, 0.10, 0.22, M.boot, 0, -0.02, 0);             // waist
        const head = this.riderHead = new THREE.Group();
        head.position.set(0, 0.56, 0.04);
        torso.add(head);
        sph(head, 0.155, M.helmet, 0, 0.02, 0, 1, 1.05, 1.08, 8);
        box(head, 0.20, 0.09, 0.10, M.visor, 0, 0.02, 0.11);
        box(head, 0.24, 0.03, 0.16, M.helmet, 0, 0.10, 0.12, 0.22);    // peak
        // arms: pivot at the shoulder, reach forward to the bar
        const mkArm = (sx) => {
            const a = new THREE.Group();
            a.position.set(sx * 0.22, 0.44, 0.02);
            a.rotation.x = -0.95;
            torso.add(a);
            box(a, 0.09, 0.30, 0.09, M.suit, 0, -0.15, 0);
            box(a, 0.08, 0.28, 0.08, M.suit2, 0, -0.36, 0.02);
            box(a, 0.09, 0.10, 0.11, M.boot, 0, -0.52, 0.03);          // glove
            return a;
        };
        this.riderArmL = mkArm(-1); this.riderArmR = mkArm(1);
        // legs: pivot at the hip, knees forward, boots on the pegs
        const mkLeg = (sx) => {
            const l = new THREE.Group();
            l.position.set(sx * 0.17, -0.02, 0.02);
            l.rotation.x = -0.7;
            this.rider.add(l);
            box(l, 0.13, 0.34, 0.15, M.suit, 0, -0.17, 0);
            sph(l, 0.075, M.boot, 0, -0.34, 0.03, 1, 1, 1, 6);         // knee
            box(l, 0.11, 0.30, 0.12, M.suit2, 0, -0.48, 0.02);
            box(l, 0.12, 0.11, 0.26, M.boot, 0, -0.66, 0.06);          // boot
            return l;
        };
        this.riderLegL = mkLeg(-1); this.riderLegR = mkLeg(1);

        // headlight (night): a strong, wide beam aimed at the track ahead
        this.light = new THREE.SpotLight(0xfff1d6, 0, 150, 0.62, 0.6, 1.0);
        this.light.position.set(0, 0.82, 0.78);
        g.add(this.light);
        this.lightTarget = new THREE.Object3D();
        this.lightTarget.position.set(0, -1.25, 27);
        g.add(this.lightTarget);
        this.light.target = this.lightTarget;
        // soft warm pool on the sand directly under the bike (night only)
        this.bellyLight = new THREE.PointLight(0xffd8a0, 0, 20, 1.0);
        this.bellyLight.position.set(0, 0.05, 0);
        g.add(this.bellyLight);
        this._lampMat = M.lamp;
        scene.add(g);
        this.wheelRot = 0; this.wheelRotF = 0; this.wheelRotR = 0;
        const hd = new THREE.Vector3(1, 0, 0).cross(this.terrain.spawnDir).normalize();
        this.place(this.terrain.spawnDir, hd);
    }

    // point a unit-length (+Y) segment mesh from a to b
    _aim(mesh, ax, ay, az, bx, by, bz) {
        const dx = bx - ax, dy = by - ay, dz = bz - az;
        const len = Math.hypot(dx, dy, dz) || 1e-4;
        mesh.position.set((ax + bx) * 0.5, (ay + by) * 0.5, (az + bz) * 0.5);
        if (!this._aimA) { this._aimA = new THREE.Vector3(); this._aimB = new THREE.Vector3(); }
        this._aimA.set(0, 1, 0);
        this._aimB.set(dx / len, dy / len, dz / len);
        mesh.quaternion.setFromUnitVectors(this._aimA, this._aimB);
        mesh.scale.set(1, len, 1);
    }

    // put the bike on the ground at a spot (spawn / respawn)
    place(dir, heading) {
        const r = this.terrain.radiusAt(dir) + CFG.WHEEL_R + CFG.SUS_REST + 0.3;
        this.pos.copy(dir).multiplyScalar(r);
        this.vel.set(0, 0, 0);
        this.up.copy(dir).normalize();
        this.heading = heading
            ? heading.clone().addScaledVector(dir, -heading.dot(dir)).normalize()
            : new THREE.Vector3(1, 0, 0).cross(dir).normalize();
        this.pitch = 0; this.roll = 0;
        this.wheelVel = 0; this.frontWheelVel = 0; this.wheelSlip = 0;
        this.lean = 0; this.leanRate = 0; this.riderSide = 0;
        this._impact = 0;
        this._instab = 0; this._crashHint = 0; this._fallTimer = 0; this._landLock = 0;
        this._steerVisSm = 0;
        this.pitchRate = 0; this.yawRate = 0;
        this.crashed = false; this.crashTimer = 0;
        this.air = false; this.airTime = 0; this.rotAcc = 0;
        this.wheelieTime = 0; this.stoppieTime = 0; this.wheelieAwarded = false;
        this.groundTime = 0.3;
        this._noCrash = 0.7;      // grace period after a spawn: no landing crash
        // the smoothed up-axis target must be reset too, otherwise the chassis
        // keeps chasing the slope it had BEFORE the respawn: the up axis swings
        // tens of degrees, the heading is re-projected with it and the bike sets
        // off in a completely different direction
        this._upT = this._upT || new THREE.Vector3();
        this._upT.copy(this.up);
        this._gp = 0; this._slopeF = 0; this._slopeR = 0;
        this._leanOver = 0;
        this.sink = 0; this.weightShift = 0; this._wsVis = 0;
        this.stuckTime = 0;
        // Start both wheels on the SAME ground the chassis was placed on. When
        // they were seeded from their own probe points, a spawn next to a cliff
        // left the smoothed ground 15 m below the bike: no contact, no throttle,
        // bike frozen in place. The wheels converge on their real ground within
        // ~50 ms anyway.
        const gHere = this.terrain.radiusAt(dir);
        for (let i = 0; i < 2; i++) {
            this.groundSm[i] = gHere;
            this.wheelGy[i] = gHere;
        }
        this._gndSm = gHere;
        this.lens[0] = this.lens[1] = CFG.SUS_REST;
        this.prevLens[0] = this.prevLens[1] = CFG.SUS_REST;
    }

    setHeadlight(night) {
        const k = typeof night === 'number' ? THREE.MathUtils.clamp(night, 0, 1) : (night ? 1 : 0);
        this.light.intensity = 6.5 * k;
        if (this.bellyLight) this.bellyLight.intensity = 3.5 * k;
        if (this._lampMat) this._lampMat.emissive.setRGB(0.9 * k, 0.84 * k, 0.66 * k);
    }

    // Forward = heading re-projected onto the plane of the current up axis.
    // `heading` drifts off the tangent plane whenever `up` follows a slope, and
    // before this projection the drive/suspension probes pointed INTO the
    // ground on every climb (the bike could not climb, and it accelerated past
    // its own top speed without traction).
    fwdFlat(out) {
        out.copy(this.heading).addScaledVector(this.up, -this.heading.dot(this.up));
        if (out.lengthSq() < 1e-6) out.copy(this.heading);
        return out.normalize();
    }

    // ---- support surface: terrain + solid sand-ray backs --------------------
    // Same radial height-field interface as the planet, so suspension, landing,
    // slopes and crashes automatically treat a ray's back as ridable ground.
    // Any solid structure (sand ray, rock, platform...) can register itself
    // in terrain.supports and provide the same radial support interface:
    //   supportRadius(dir, refR, baseR) -> radius
    //   supportNormal(dir, refR, baseR, out) -> bool
    //   supportPlatformVel(dir, refR, baseR, out) -> bool (surface velocity)
    // The bike then treats every support surface uniformly.
    _supRef(refR) {
        // +2 m reach: a flapping wing can rise above the chassis between
        // frames; the suspension must still see it and push the bike up
        // instead of dropping contact and switching to flight stabilisation.
        return (refR !== undefined ? refR : this.pos.length()) + 2.0;
    }
    _bestSupport(dir, ref, baseR) {
        const sups = this.terrain.supports;
        if (!sups || !sups.length) return null;
        let best = baseR, H = null;
        for (let i = 0; i < sups.length; i++) {
            const S = sups[i];
            if (!S || typeof S.supportRadius !== 'function') continue;
            const r = S.supportRadius(dir, ref, baseR);
            if (r > best + 0.001) { best = r; H = S; }
        }
        return H ? { r: best, H } : null;
    }
    _surfR(dir, refR) {
        const base = this.terrain.radiusAt(dir);
        const hit = this._bestSupport(dir, this._supRef(refR), base);
        return hit ? hit.r : base;
    }
    _surfRXYZ(x, y, z, refR) {
        const len = Math.hypot(x, y, z) || 1;
        const d = this._surfD;
        d.set(x / len, y / len, z / len);
        const base = this.terrain.radiusAt(d);
        const ref = (refR !== undefined ? refR : len) + 2.0;
        const hit = this._bestSupport(d, ref, base);
        return hit ? hit.r : base;
    }
    _surfN(dir, out, refR) {
        const base = this.terrain.radiusAt(dir);
        const ref = this._supRef(refR);
        const hit = this._bestSupport(dir, ref, base);
        if (hit && typeof hit.H.supportNormal === 'function' && hit.H.supportNormal(dir, ref, base, out)) return out;
        return this.terrain.normalAt(dir, out);
    }
    _surfNXYZ(x, y, z, out, refR) {
        const len = Math.hypot(x, y, z) || 1;
        const d = this._surfD;
        d.set(x / len, y / len, z / len);
        const base = this.terrain.radiusAt(d);
        const ref = (refR !== undefined ? refR : len) + 2.0;
        const hit = this._bestSupport(d, ref, base);
        if (hit && typeof hit.H.supportNormal === 'function' && hit.H.supportNormal(d, ref, base, out)) return out;
        return this.terrain.normalAtXYZ(x, y, z, out);
    }
    _surfVelAt(dir, refR, out) {
        out.set(0, 0, 0);
        const base = this.terrain.radiusAt(dir);
        const ref = this._supRef(refR);
        const hit = this._bestSupport(dir, ref, base);
        if (!hit) return false;
        if (typeof hit.H.supportPlatformVel === 'function') hit.H.supportPlatformVel(dir, ref, base, out);
        return true;
    }

    _step(h, input, weather, sandFX, t) {
        const T = this._tmp, terrain = this.terrain;
        this._stepOnRay = false;
        this._stepOnStruct = false;
        this._nearStruct = false;
        this._platVel.set(0, 0, 0);
        const caves = terrain.caves || null;
        let inCave = false;
        if (caves) {
            const qc0 = caves.query(this.pos, this._cq);
            inCave = qc0.air > -1.2;
        }
        this.inCave = inCave;
        // true Newtonian gravity of the planet: g = G0 * (R / r)^2.
        // Escape velocity ~ sqrt(2*g*R) ≈ 650 km/h — unreachable, so the
        // bike physically cannot leave; air density thins exponentially.
        const rNow = this.pos.length();
        if (this._noCrash > 0) this._noCrash = Math.max(0, this._noCrash - h);
        const gEff = CFG.G * (terrain.R / rNow) * (terrain.R / rNow);
        const altNow = rNow - this._surfRXYZ(this.pos.x, this.pos.y, this.pos.z, rNow);
        // gravity always points to the planet centre (inside a loop `up` is
        // the wall normal, not the vertical!)
        this.vel.addScaledVector(this.pos, -gEff * h / rNow);
        if (this._wasInCave && !inCave) {
            const gReset = this._surfRXYZ(this.pos.x, this.pos.y, this.pos.z, rNow);
            this._gndSm = gReset;
            this.groundSm[0] = gReset; this.groundSm[1] = gReset;
        }
        // Dune-fixed frame is rotating: in this frame the inertial sky turns
        // by +omega around Dune's axis, so the standard rotating-frame terms
        // are  a_cor = +2 omega (axis x v)  and  a_cf = +omega^2 r_perp
        // (centrifugal, pushing away from the spin axis).
        if (this.rotAxis && this.rotOmega) {
            const ax = this.rotAxis, om = this.rotOmega;
            T.cor.crossVectors(ax, this.vel).multiplyScalar(2 * om * h);
            this.vel.add(T.cor);
            const ar = ax.x * this.pos.x + ax.y * this.pos.y + ax.z * this.pos.z;
            T.cen.set(this.pos.x - ax.x * ar, this.pos.y - ax.y * ar, this.pos.z - ax.z * ar)
                .multiplyScalar(om * om * h);
            this.vel.add(T.cen);
        }
        const airRho = Math.exp(-Math.max(0, altNow) / 300);
        if (airRho < 1) {
            const vh = this.vel.length();
            const drag = 0.0015 * (1 - airRho) * vh * vh;
            if (vh > 0.1) this.vel.addScaledVector(this.vel, -drag * h / vh);
        }

        const fwdFlat = this.fwdFlat(T.fwd);
        const right = T.right.copy(this.up).cross(fwdFlat);
        if (right.lengthSq() < 0.09) {
            right.copy(this._lastRight.lengthSq() > 0.5 ? this._lastRight
                       : T.n0.set(1, 0, 0).cross(this.up));
        }
        right.normalize();
        this._lastRight.copy(right);
        const fwd = T.fwd.copy(right).cross(this.up).normalize();
        this._lastFwd.copy(fwd);
        const fwdP = T.fwdP.copy(fwd).multiplyScalar(Math.cos(this.pitch))
            .addScaledVector(this.up, Math.sin(this.pitch));

        // slope authority: how well this terrain can be climbed (freeride:
        // everything is rideable, steep rock just slows you down).
        // NOTE: measured against the local RADIAL, not the world Y axis — on a
        // sphere the Y component of the surface normal says nothing about the
        // slope, it only encodes latitude (that made traction depend on where
        // on the planet you were riding).
        const radial = T.rad.copy(this.pos).normalize();
        this._surfNXYZ(this.pos.x, this.pos.y, this.pos.z, T.n0, rNow);
        const slopeAuth = inCave ? 1 : THREE.MathUtils.clamp(T.n0.dot(radial) * 1.7, 0.18, 1);

        // suspension raycasts
        this.prevLens[0] = this.lens[0]; this.prevLens[1] = this.lens[1];
        this.springF = 0;
        this.springVec.set(0, 0, 0);
        this._caveN.set(0, 0, 0);
        let contacts = 0;
        let landedThisStep = false;
        for (let i = 0; i < 2; i++) {
            const sgn = i === 0 ? 1 : -1;   // 0=front, 1=rear
            // Wheel offsets follow the PITCHED chassis axis (fwdP) and the
            // suspension length is measured from the WHEEL's own position:
            // `pos·wdir` ignored the pitch completely (a radial offset of the
            // wheel does not change the projection onto the radial), so the
            // chassis pitch had no influence on wheel load — the frame rested
            // on the front spring alone and the rear wheel hung 20 cm above the
            // ground with no drive at all.
            const wp = T.wp.copy(this.pos).addScaledVector(fwdP, CFG.WHEELBASE / 2 * sgn);
            let gn, len, contact;
            if (inCave) {
                // circular tunnel wall: air distance + inward normal from the cave SDF
                const q = caves.query(wp, this._cqW[i]);
                const air = q.air;
                gn = T.nW.set(q.nx, q.ny, q.nz);
                if (gn.lengthSq() < 1e-8) gn.copy(this.up);
                len = THREE.MathUtils.clamp(air - CFG.WHEEL_R, 0, CFG.SUS_MAX);
                this.lens[i] = len;
                this.wheelGy[i] = 0;
                const comp = CFG.SUS_REST - len;
                contact = comp > 0.002 || (this.contacts[i] && comp > -0.05);
                this.contacts[i] = contact;
                if (contact) {
                    contacts++;
                    this._caveN.add(gn);
                    const cv = (this.prevLens[i] - len) / h;
                    let f = CFG.SUS_K * comp + CFG.SUS_C * cv;
                    f = THREE.MathUtils.clamp(f, 0, 16000);
                    this.springF += f;
                    this.springVec.addScaledVector(gn, f);
                    T.w.copy(wp).addScaledVector(gn, -air);
                    const store = i === 1 ? this._rearContact : this._frontContact;
                    if (store) store.copy(T.w);
                }
            } else {
            const wdir = T.wd.copy(wp).normalize();
            const baseGy = terrain.radiusAt(wdir);
            const gyRaw = this._surfR(wdir, this.pos.length());
            if (gyRaw > baseGy + 0.05) {
                this._stepOnStruct = true;
                if (wp.length() - gyRaw < CFG.WHEEL_R + CFG.SUS_MAX + 1.2) this._nearStruct = true;
            }
            // clearance is measured along the SURFACE NORMAL under this wheel,
            // not along the radial: on a slope the radial measure of the two
            // wheels differs from their real clearance, which kept lifting one
            // wheel off the ground (rear wheel in the air = no drive)
            this._surfN(wdir, T.nW);
            const gn = T.nW;
            // Ground under the wheel follows the raw surface field with a short
            // time low-pass instead of a climb-rate limiter: saddle-to-wall
            // steps of a few dm (and any spawn on a cliff) are absorbed in
            // ~50 ms at any speed, so the wheel can no longer hover above the
            // terrain and lose contact (which killed the throttle).
            if (gyRaw < this.groundSm[i]) {
                this.groundSm[i] = gyRaw;                 // ground falls away: follow it
            } else {
                this.groundSm[i] += (gyRaw - this.groundSm[i]) * Math.min(1, 18 * h);
            }
            const gy = this.groundSm[i];
            this.wheelGy[i] = gy;
            let len = gn.dot(wp) - gn.dot(wdir) * gy - CFG.WHEEL_R;
            len = THREE.MathUtils.clamp(len, 0, CFG.SUS_MAX);
            this.lens[i] = len;
            const comp = CFG.SUS_REST - len;
            // sticky contact: hysteresis stops flicker on block edges
            const wasContact = this.contacts[i];
            const contact = comp > 0.002 || (this.contacts[i] && comp > -0.05);
            this.contacts[i] = contact;
            if (contact) {
                contacts++;
                // First touch after flight is inelastic on sand: absorb part
                // of the closing speed (not a rubber ball). Done once per step.
                if (!wasContact && !landedThisStep) {
                    landedThisStep = true;
                    const closing = -this.vel.dot(gn);
                    if (closing > 0.5) {
                        const absorb = Math.min(0.45,
                            closing * 0.03 * (0.6 + this.sink * 1.5));
                        if (absorb > 0) this.vel.multiplyScalar(1 - absorb);
                    }
                }
                const cv = (this.prevLens[i] - len) / h;
                let f = CFG.SUS_K * comp + CFG.SUS_C * cv;
                // Rebound damping: when the suspension is EXTENDING (cv<0)
                // the spring would otherwise return the stored compression
                // energy and launch the bike like a ball. Sand + damper eat
                // most of it; static support (cv≈0) still gets full force.
                if (cv < 0) f *= 0.30;
                f = THREE.MathUtils.clamp(f, 0, 16000);
                this.springF += f;
                // the force acts along THIS wheel's surface normal
                this.springVec.addScaledVector(gn, f);
                // Pitch torque from the suspension: an upward force at the front
                // axle lifts the nose, at the rear it drops it. Kept small — the
                // grounded pitch target is the surface slope (see below); this
                // is just the bump liveliness on top of it.
                this.pitchRate += (i === 1 ? -f : f) * (CFG.WHEELBASE / 2) / 900 * h * 0.8;
                // record contact point for FX
                // record the contact point for FX: exactly under the wheel, on
                // the surface (no more "R*0.4 inside the ground" guesswork)
                T.w.copy(wdir).multiplyScalar(gy + 0.04);
                const store = i === 1 ? this._rearContact : this._frontContact;
                if (store) store.copy(T.w); else if (i === 1) this._rearContact = T.w.clone();
                else this._frontContact = T.w.clone();
            }
        }
            }
        const anyContact = contacts > 0;
        if (anyContact) this.groundTime = 0.3; else this.groundTime -= h;

        // snapshot the up axis: the heading has to turn WITH it, otherwise the
        // course slides sideways every time the surface normal changes (which
        // made the bike ride off a perfectly straight uphill ramp)
        const upBefore = T.up0.copy(this.up);

        // Stance frame. ONE source of truth: the up axis is the surface normal
        // under the bike (smoothed in time), never a hand-built 4-probe normal.
        // Mixing a 4-probe normal into `up` while the pitch came from the wheel
        // heights double-counted the slope: the heading ended up 4 deg below the
        // tangent plane, the two wheels were measured at different clearances and
        // one of them always hovered (rear wheel airborne = no drive).
        // Probe offsets are METERS of arc, so they are scaled by 1/R: adding 1.2
        // onto a unit vector is 1.2 RADIANS (~3.1 km of arc), which had inflated
        // every slope ~1300x.
        if (inCave) {
            // Inside a tunnel the chassis up follows the wall normal ONLY
            // while a wheel actually touches it, and only if that normal does
            // not oppose the current up. Earlier, in mid-air the bike snapped
            // its up to the nearest SDF wall — near the ceiling that normal
            // points down, so it spontaneously flipped upside-down "toward
            // the ceiling" and steered around. In flight the attitude is the
            // rider's/ballistic; no wall normal is imposed.
            let alignN = false, upRate = 14;
            if (contacts > 0 && this._caveN.lengthSq() > 1e-6) {
                T.n.copy(this._caveN).normalize();
                if (T.n.dot(this.up) > 0.15) alignN = true;
            } else if (contacts === 0) {
                // Free flight: gravity pulls "up" back toward radial outward
                // (the planet centre is down). This makes the bike fall onto
                // the tunnel floor instead of keeping the old wall/ceiling
                // attitude and standing upside down on the next surface.
                T.n.copy(this.pos).normalize();
                alignN = true; upRate = 2.2;
            }
            if (alignN) {
                this._upT = this._upT || new THREE.Vector3().copy(this.up);
                this._upT.lerp(T.n, Math.min(1, upRate * h)).normalize();
                this.up.lerp(this._upT, Math.min(1, upRate * 1.15 * h)).normalize();
            }
            this._slopeF += (0 - this._slopeF) * Math.min(1, 8 * h);
            this._slopeR += (0 - this._slopeR) * Math.min(1, 8 * h);
        } else if (anyContact && !this.crashed) {
            this._surfNXYZ(this.pos.x, this.pos.y, this.pos.z, T.n, this.pos.length());
            this._upT = this._upT || new THREE.Vector3().copy(this.up);
            this._upT.lerp(T.n, Math.min(1, 9 * h)).normalize();
            this.up.lerp(this._upT, Math.min(1, 12 * h)).normalize();
            // slope along/perpendicular to the heading, for traction only
            if (contacts === 2 && this.vel.dot(this.up) < 1) {
                const invR = 1 / terrain.R;
                const rad = T.n0.copy(this.pos).normalize();
                const pr = this._tv.copy(rad);
                const sF = this._surfR(this._tv2.copy(pr).addScaledVector(fwdFlat, 1.2 * invR).normalize(), this.pos.length());
                const sB = this._surfR(this._tv2.copy(pr).addScaledVector(fwdFlat, -1.2 * invR).normalize(), this.pos.length());
                const rgt = T.right;
                const sR = this._surfR(this._tv2.copy(pr).addScaledVector(rgt, 0.8 * invR).normalize(), this.pos.length());
                const sL = this._surfR(this._tv2.copy(pr).addScaledVector(rgt, -0.8 * invR).normalize(), this.pos.length());
                const slopeF = (sF - sB) / 2.4, slopeR = (sR - sL) / 1.6;
                this._slopeF += (slopeF - this._slopeF) * Math.min(1, 8 * h);
                this._slopeR += (slopeR - this._slopeR) * Math.min(1, 8 * h);
            }
        } else if (contacts === 0 && !this.crashed && this.vel.dot(this.up) > -3) {
            // in flight the bike gently levels out toward the planet radial
            T.n0.copy(this.pos).normalize();
            this.up.lerp(T.n0, Math.min(1, 1.6 * h)).normalize();
        }

        // carry the heading along with the frame rotation
        {
            const dUp = upBefore.angleTo(this.up);
            if (dUp > 1e-5) {
                const ax = T.upAx.crossVectors(upBefore, this.up);
                if (ax.lengthSq() > 1e-10) {
                    this.heading.applyAxisAngle(ax.normalize(), dUp);
                }
            }
            this.heading.addScaledVector(this.up, -this.heading.dot(this.up));
            if (this.heading.lengthSq() < 1e-8) this.heading.copy(T.right);
            this.heading.normalize();
        }

        // slope along heading (from smoothed wheel heights), low-passed so
        // voxel steps don't jerk the pitch target around
        if (anyContact && this._stepOnStruct) {
            const rdir = T.n0.copy(this.pos).normalize();
            if (this._surfVelAt(rdir, this.pos.length(), this._platVel))
                this._platVel.addScaledVector(this.up, -this._platVel.dot(this.up));
        }
        const gpRaw = inCave ? 0 : Math.atan2(this.wheelGy[0] - this.wheelGy[1], CFG.WHEELBASE);
        this._gp += (gpRaw - this._gp) * Math.min(1, 6 * h);
        const groundPitch = this._gp;
        // With both wheels down the chassis angle is set by the CLEARANCES, not
        // by the radial height difference: on a curved or undulating dune those
        // disagree, the rear wheel ended up 10-15 cm off the ground half the
        // time and the bike lost drive on every climb. Pitching until the two
        // suspensions have the same length IS the kinematic solution.
        const levelPitch = this.pitch + (this.lens[1] - this.lens[0]) / CFG.WHEELBASE;
        // Both wheels down: level the clearances. Only the FRONT down (placed on
        // a slope, or the rear lost contact on a crest): rotate the nose up until
        // the rear comes down, otherwise the rear never regains contact and the
        // bike has no drive at all. Rear only (a deliberate wheelie): leave the
        // attitude to the slope.
        const ridePitch = inCave ? 0
            : ((contacts === 2 || (this.contacts[0] && !this.contacts[1]))
                ? THREE.MathUtils.clamp(levelPitch, groundPitch - 0.9, groundPitch + 0.9)
                : groundPitch);

        if (this.crashed) {
            this.crashTimer -= h;
            // Don't freeze on the crash frame: the bike keeps sliding on the
            // sand with friction (gravity/slope still acts on it), so the
            // player sees it topple onto its side and skid to a stop.
            const spdC = this.vel.length();
            if (spdC > 0.01) {
                const dec = Math.min(spdC,
                    (2.4 + 1.0 * this.sink) * h);
                this.vel.multiplyScalar((spdC - dec) / spdC);
            }
            // topple onto the side with a little wobble on impact
            const rollT = this.crashDir * (1.45 + Math.sin(this.crashTimer * 9) * 0.06);
            this.roll += (rollT - this.roll) * 6 * h;
            this.pitch += (groundPitch - this.pitch) * 4 * h;
            this.lean = -this.roll;      // camera leans with the fallen bike
            if (this.crashTimer <= 0 && (spdC < 2.5 || this.crashTimer < -3.0)) {
                this.crashed = false; this.roll = 0;
                this.lean = 0; this.leanRate = 0; this.riderSide = 0;
                this._leanOver = 0;
                this.pitchRate = 0;
                if (inCave && caves) {
                    // In a tunnel: stand the bike back up on the FLOOR of the
                    // tube (the wall facing the planet centre). The nearest
                    // segment axis point gives the local tunnel axis; the floor
                    // is one tunnel radius toward the planet from it, with the
                    // wall normal pointing back into the tube (= up).
                    const q0 = caves.query(this.pos, this._cq);
                    const A = this._rs1.set(q0.cx, q0.cy, q0.cz);
                    if (A.lengthSq() < 1) A.copy(this.pos);
                    const rd = this._rs2.copy(A).normalize();
                    const qA = caves.query(A, this._cq);
                    let rad = qA.air;
                    if (!(rad > 1.5) || !isFinite(rad)) rad = 8;
                    const restAir = CFG.WHEEL_R + CFG.SUS_REST + 0.12;
                    this.pos.copy(A).addScaledVector(rd, -(rad - restAir));
                    this.up.copy(rd);
                    this._upT = this._upT || new THREE.Vector3();
                    this._upT.copy(rd);
                    this.heading.addScaledVector(this.up, -this.heading.dot(this.up));
                    if (this.heading.lengthSq() < 1e-6) {
                        this.heading.copy(this._rs1.set(1, 0, 0).cross(this.up));
                        if (this.heading.lengthSq() < 1e-6) this.heading.set(0, 0, 1).cross(this.up);
                    }
                    this.heading.normalize();
                    this.pitch = 0; this.roll = 0; this.lean = 0; this.leanRate = 0;
                    this.riderSide = 0; this.pitchRate = 0; this.rotAcc = 0; this.yawRate = 0;
                    this.weightShift = 0; this._wsVis = 0;
                    this.vel.set(0, 0, 0);
                    this.springF = 0; this.springVec.set(0, 0, 0);
                    this.sink = 0; this.air = false; this.airTime = 0;
                    this._leanOver = 0; this._impact = 0; this._instab = 0;
                    this._crashHint = 0; this._fallTimer = 0; this._landLock = 0;
                    this.groundTime = 0.3; this._noCrash = 1.0;
                    this.contacts = [true, true];
                    this.lens[0] = this.lens[1] = CFG.SUS_REST;
                    this.prevLens[0] = this.prevLens[1] = CFG.SUS_REST;
                    this.wheelGy[0] = this.wheelGy[1] = 0;
                } else {
                // Right the bike on the surface under it, then place it in a
                // STABLE pose: snapped onto the sand (not left hovering where
                // the crash threw it), with the COG/lean already at the
                // gravity-upright equilibrium for this slope and the pitch
                // matching the local wheel slope. Otherwise it stood "normal
                // to the slope" in mid-air or on a side slope and could not
                // drive away.
                terrain.normalAtXYZ(this.pos.x, this.pos.y, this.pos.z, T.n);
                this.up.copy(T.n);
                this._upT = this._upT || new THREE.Vector3();
                this._upT.copy(T.n);
                const pd2 = this._tv.copy(this.pos).normalize();
                const gy2 = this._surfR(pd2, this.pos.length());
                const alt2 = this.pos.length();
                const minR = gy2 + CFG.WHEEL_R + CFG.SUS_REST + 0.12;
                if (Math.abs(alt2 - minR) > 0.2) this.pos.multiplyScalar(minR / alt2);
                // heading in the new tangent plane
                this.heading.addScaledVector(this.up, -this.heading.dot(this.up));
                if (this.heading.lengthSq() < 1e-8) {
                    this.heading.copy(this._rs1.set(1, 0, 0).cross(this.up));
                    if (this.heading.lengthSq() < 1e-8) this.heading.set(0, 0, 1);
                }
                this.heading.normalize();
                const up = this.up, hd = this.heading;
                const gdot = pd2.dot(up);
                const gx = pd2.x - up.x * gdot, gyG = pd2.y - up.y * gdot,
                      gz = pd2.z - up.z * gdot;
                const gLen = Math.hypot(gx, gyG, gz);
                // If the bike came to rest pointing steeply uphill, turn it
                // downhill along the slope: otherwise a standing start on
                // loose sand cannot pull away.
                if (gLen > 0.05) {
                    const uphill = (gx * hd.x + gyG * hd.y + gz * hd.z) / gLen;
                    if (uphill > 0.45) {
                        this.heading.set(-gx / gLen, -gyG / gLen, -gz / gLen);
                        this.heading.addScaledVector(up, -this.heading.dot(up)).normalize();
                    }
                }
                // stable side lean: gravity-upright = lean into the side slope
                const side2 = this._rs2.crossVectors(up, hd).normalize();
                const gSide = gx * side2.x + gyG * side2.y + gz * side2.z;
                this.lean = Math.atan2(gSide, Math.max(0.2, gdot));
                this.roll = -this.lean;
                const vAhead = this.vel.dot(hd);
                this.vel.set(0, 0, 0);
                void vAhead;
                // pitch along the real local slope under the wheels
                const aW = CFG.WHEELBASE * 0.5 / terrain.R;
                const fDir = this._rs1.copy(up).multiplyScalar(Math.cos(aW))
                    .addScaledVector(hd, Math.sin(aW)).normalize();
                const rDir = this._rs2.copy(up).multiplyScalar(Math.cos(aW))
                    .addScaledVector(hd, -Math.sin(aW)).normalize();
                const slopeP = Math.atan2(this._surfR(fDir) - this._surfR(rDir), CFG.WHEELBASE);
                this.pitch = slopeP; this._gp = slopeP;
                // Seat the chassis so BOTH wheel probes are at (at least) rest
                // suspension length. On a steep slope the front/rear ground
                // radii differ a lot; seating flush pre-compresses a spring and
                // it launches the bike the next frame. Lift along the surface
                // normal until the most-compressed wheel is at rest.
                const fwdP2 = this._rs1.copy(hd).multiplyScalar(Math.cos(this.pitch))
                    .addScaledVector(this.up, Math.sin(this.pitch)).normalize();
                const seatLen = CFG.SUS_REST - 0.05;   // slight preload = contact
                for (let it = 0; it < 6; it++) {
                    let minLen = 1e9;
                    for (let k = 0; k < 2; k++) {
                        const wp = this._rs2.copy(this.pos)
                            .addScaledVector(fwdP2, CFG.WHEELBASE * 0.5 * (k === 0 ? 1 : -1));
                        const wd = wp.clone().normalize();
                        // the next physics step starts with groundSm = gy2
                        const len = this.up.dot(wp) - this.up.dot(wd) * gy2 - CFG.WHEEL_R;
                        if (len < minLen) minLen = len;
                    }
                    if (Math.abs(minLen - seatLen) < 0.015) break;
                    this.pos.addScaledVector(this.up, seatLen - minLen);
                }
                const pd3 = this._tv.copy(this.pos).normalize();
                const gy3 = this._surfR(pd3, this.pos.length());
                this._gndSm = gy3;
                for (let w2 = 0; w2 < 2; w2++) {
                    this.groundSm[w2] = gy2;
                    this.wheelGy[w2] = gy2;
                    this.lens[w2] = seatLen;
                    this.prevLens[w2] = seatLen;
                }
                void gy3;
                this.springF = 0; this.springVec.set(0, 0, 0);
                this.sink = 0; this.air = false; this.airTime = 0;
                this.yawRate = 0; this.weightShift = 0; this._wsVis = 0;
                this._leanOver = 0; this._impact = 0;
                this._instab = 0; this._crashHint = 0; this._fallTimer = 0;
                this._landLock = 0;
                this.groundTime = 0.3;
                this._noCrash = 1.0;   // don't re-count the settling touch as a crash
                }
            }
        } else {
            // Pitch control. On the ground the chassis pitch is a KINEMATIC
            // constraint: it has to lie along the surface under the two wheels
            // (that is what the tyres and the suspension do), so it is a
            // critically damped spring toward groundPitch instead of an
            // accumulation of suspension-force torques. Those torques used an
            // arbitrary inertia and kept flipping the bike into a wheelie or
            // into the ground on any slope.
            const lean = input.lean;
            if (anyContact) {
                // wheelie/stoppie: lean tilts the target away from the surface
                // slope, clamped so the nose can never bury itself
                const hiLim = this.contacts[1] ? 1.15 : 0.55;
                const target = inCave ? 0
                    : THREE.MathUtils.clamp(ridePitch + lean * 0.55,
                        ridePitch - 0.5, ridePitch + hiLim);
                this.pitchRate += ((target - this.pitch) * 55 - this.pitchRate * 11) * h;
            } else {
                // In flight the pitch rate has to decay: it used to be
                // integrated forever, so whatever the takeoff kick left behind
                // kept rotating the bike for the whole jump ("it keeps spinning
                // in the air"). Now the rotation comes from the rider moving
                // his weight (Shift = back = nose up / backflip, Space = forward
                // = nose down / frontflip) and dies out when he comes back to
                // neutral.
                // Rotation is driven ONLY by the rider moving his weight: no
                // angle budget, no artificial "one flip per jump" limit. While
                // CapsLock/Space is held the CoG offset torque keeps spinning
                // the bike; release and the mild damping lets it settle.
                this.pitchRate += this.weightShift * 9.5 * h;
                this.pitchRate -= this.pitchRate * (lean !== 0 ? 0.5 : 2.4) * h;
                // Pitch is 100% the rider's: no automatic alignment to the
                // landing slope. Rotation in flight comes only from the body
                // weight shift (CapsLock / Space); release and it damps.
                this.pitchRate = THREE.MathUtils.clamp(this.pitchRate, -8.5, 8.5);
                this.rotAcc += this.pitchRate * h;
                // landing assist: level out gently when descending near the ground
                const alt = this.pos.length()
                    - this._surfRXYZ(this.pos.x, this.pos.y, this.pos.z, this.pos.length())
                    - CFG.WHEEL_R - CFG.SUS_MAX;
                if (!inCave && alt < 1.2 && this.vel.dot(this.up) < 0) {
                    const miss = normAngle(this._gp - this.pitch);
                    // very weak assist only when practically level: the rider
                    // has to prepare the touchdown attitude himself
                    if (Math.abs(miss) < 0.5) this.pitchRate += miss * 0.4 * h;
                }
            }
            this.pitch += this.pitchRate * h;
            if (anyContact) {
                // Landing/griding: fold the accumulated rotation onto the turn
                // nearest to the surface, so a completed backflip (2*pi) lands
                // perfectly level instead of hanging upside down at a clamped
                // 166 deg and toppling sideways. On the ground the pitch is
                // finally clamped to a sane riding range.
                this.pitch = groundPitch + normAngle(this.pitch - groundPitch);
                this.pitch = THREE.MathUtils.clamp(this.pitch, -1.1, 2.9);
            } else {
                this.pitchRate = THREE.MathUtils.clamp(this.pitchRate, -9, 9);
                if (Math.abs(this.pitch) > Math.PI * 4) this.pitch = normAngle(this.pitch);
            }

            // ground normal force / friction budget for this step
            const gLat = CFG.G * (terrain.R / rNow) * (terrain.R / rNow);
            const slopeSide = this._slopeR || 0;
            const slopeAng = Math.atan(slopeSide);
            const vFwdNow = this.vel.dot(fwdFlat);
            // In a tunnel, tyre friction is proportional to the REAL normal
            // load (suspension force / weight). On the tunnel floor at rest
            // that is ~1 g; on a side wall or ceiling with no load it is ~0,
            // so gravity slides the bike down instead of gluing it there.
            // Traction comes from the REAL normal load: the suspension force
            // divided by weight. On a slope that is ~mg·cosθ, so gravity's
            // component along the slope fights the engine and steep sand can
            // not be climbed "glued"; in flips/airborne the load is zero.
            const normalAcc = Math.max(0, this.springF) / CFG.MASS;
            const loadF = anyContact ? Math.min(2.0, normalAcc / Math.max(0.1, gLat)) : 0;
            const sandGrip = (!inCave && this.sink > 0.5) ? 0.7 : 1.0;
            // wheel contact alignment in BOTH planes: rolling lean and pitch
            // tilt the tyre onto its edge, so only the projected part of the
            // normal load is usable as grip on slopes.
            const contactAlign = inCave ? 1
                : Math.max(0.05, Math.cos(this.lean) * Math.cos(this.pitch));
            const gripSurf = loadF * (inCave ? 1 : weather.gripMul() * sandGrip * contactAlign);
            const aMaxLat = GRIP_MU * gLat * gripSurf;

            // steering
            const speed = this.vel.length();
            // In the air there is no tyre to limit the heading: the rider can
            // yaw the bike around the vertical freely, independent of speed.
            // Only on the ground do speed/7, steerAuth and the friction limit
            // apply.
            const dirF = anyContact ? (this.vel.dot(fwdFlat) >= 0 ? 1 : -1) : 1;
            const speedAuth = anyContact ? Math.min(1, speed / 7) : 1;
            const steerAuth = anyContact
                ? (this.contacts[1] && !this.contacts[0] ? 0.55 : 1) : 1;
            let targetYawRate = -input.steer * 2.1 * speedAuth * steerAuth * dirF /
                (1 + speed * 0.015);
            // tyres can only supply mu*N of lateral force: the corner radius
            // at speed is limited by a_lat = v * yawRate <= mu*g. Excess
            // steering saturates instead of demanding impossible grip.
            if (anyContact) {
                const maxYaw = aMaxLat / Math.max(6, Math.abs(vFwdNow));
                targetYawRate = THREE.MathUtils.clamp(targetYawRate, -maxYaw, maxYaw);
            }
            const yawK = anyContact ? 6 : 10;
            this.yawRate += (targetYawRate - this.yawRate) * Math.min(1, yawK * h);
            this.heading.applyAxisAngle(this.up, this.yawRate * h);
            // keep the heading in the tangent plane of the up axis
            this.heading.addScaledVector(this.up, -this.heading.dot(this.up)).normalize();
            // lateral force budget (friction / traction circle) for this step
            const aDemand = vFwdNow * this.yawRate;
            const latUse = Math.min(1, Math.abs(aDemand) / Math.max(0.01, aMaxLat));
            // traction circle: whatever the tyres spend cornering is not
            // available for drive/braking
            const longGrip = Math.max(0.3, Math.sqrt(Math.max(0, 1 - latUse * latUse)));

            // engine + brake act on the WHEEL; tyre slip against the
            // support surface is the only force that pushes the chassis.
            // The wheel has its own (small) rotational inertia: engine torque
            // revs it with the gas, tyre force reacts back on it, the brake
            // locks it. This works identically on terrain, tunnel or a
            // moving structure (no special cases).
            const WHEEL_EQ = 0.25;      // wheel+drivetrain equivalent mass / bike mass
            const n = T.n; this._surfNXYZ(this.pos.x, this.pos.y, this.pos.z, n, this.pos.length());
            const vRelF = this.vel.dot(fwdFlat) - this._platVel.dot(fwdFlat);
            let wheelV = this.wheelVel || 0;
            const engineOn = input.throttle > 0 && vRelF < CFG.TOP_SPEED;
            // boost tank logic
            if (this.boostFuel <= 0) this._boostLock = true;
            if (this._boostLock && this.boostFuel > CFG.BOOST_MIN * 2.5) this._boostLock = false;
            const canBoost = input.boost > 0 && !this._boostLock && this.contacts[1]
                && this.boostFuel > 0 && vRelF < CFG.BOOST_SPEED && wheelV < CFG.BOOST_SPEED;
            let drive = 0;
            if (engineOn && wheelV < CFG.TOP_SPEED) {
                drive += CFG.ENGINE_ACC * input.throttle;
                if (this.pitch > 0.5) drive *= 0.45;    // wheelie: less drive
            }
            if (canBoost) {
                let bd = CFG.BOOST_ACC;
                if (this.pitch > 0.5) bd *= 0.5;
                drive += bd;
                this.boostFuel = Math.max(0, this.boostFuel - CFG.BOOST_DRAIN * h);
                this.boosting = true;
            } else {
                this.boosting = false;
                const rate = input.boost ? 0.4 : 1;
                this.boostFuel = Math.min(1, this.boostFuel + CFG.BOOST_RECHARGE * rate * h);
            }
            const braking = input.brake > 0;
            // longitudinal tyre force from the CURRENT slip
            let aTire = 0;
            if (anyContact) {
                const slip = wheelV - vRelF;
                const aMaxLong = LONG_MU * gLat * gripSurf * longGrip;
                aTire = THREE.MathUtils.clamp(slip * 4, -aMaxLong, aMaxLong);
                this.vel.addScaledVector(fwdP, aTire * h);
                this.wheelSlip = slip;
            } else {
                this.wheelSlip = 0;
            }
            // wheel angular dynamics
            if (braking) {
                // brake torque on the light wheel: locks it almost at once;
                // once locked it cannot spin backwards
                const bdec = (CFG.BRAKE_ACC / WHEEL_EQ) * input.brake * longGrip * h;
                wheelV = wheelV > 0 ? Math.max(0, wheelV - bdec) : Math.min(0, wheelV + bdec);
                if (anyContact && Math.abs(wheelV) < 0.3) wheelV = 0;
            } else if (input.throttle > 0 || canBoost || input.boost > 0) {
                // throttle held even at the rev limiter: the wheel stays
                // driven (no artificial free-roll back to road speed)
                wheelV += (drive - aTire) * h / WHEEL_EQ;
            } else if (anyContact) {
                // free-rolling wheel follows the surface-relative speed
                wheelV += (vRelF - wheelV) * Math.min(1, 12 * h);
            } else {
                // in flight the rear wheel spins down slowly (engine free revs)
                wheelV += (0 - wheelV) * Math.min(1, 0.7 * h);
            }
            const wCap = Math.max(CFG.BOOST_SPEED, CFG.TOP_SPEED) * 1.12;
            wheelV = THREE.MathUtils.clamp(wheelV, -wCap, wCap);
            this.wheelVel = wheelV;
            // front wheel: free rolling (lock it under braking when grounded)
            if (braking && anyContact) {
                const fdec = (CFG.BRAKE_ACC / WHEEL_EQ) * input.brake * h;
                this.frontWheelVel = this.frontWheelVel > 0
                    ? Math.max(0, this.frontWheelVel - fdec)
                    : Math.min(0, this.frontWheelVel + fdec);
            } else if (anyContact) {
                this.frontWheelVel += (vRelF - this.frontWheelVel) * Math.min(1, 12 * h);
            } else {
                this.frontWheelVel += (0 - this.frontWheelVel) * Math.min(1, 0.5 * h);
            }
            const velH = T.velH.copy(this.vel).addScaledVector(this.up, -this.vel.dot(this.up));
            const vLen = velH.length();
            // drag: aero + rolling + sinking into soft sand. Climbing through
            // sand is much less efficient than rolling on the flat: the tyres
            // plough a berm, so uphills cost extra energy proportional to the
            // slope and how deep the bike is sunk (also reduces the launch
            // when hitting a ramp).
            if (vLen > 0.02) {
                const uphill = Math.max(0, this._slopeF || 0);
                // ploughing loss scales with speed (static start still has
                // torque to pull away; once rolling the berm costs energy)
                const climbSpeed = Math.min(1, vLen / 4);
                const sandClimb = (anyContact && !inCave)
                    ? CFG.G * uphill * SAND_CLIMB_LOSS * (0.55 + this.sink * 1.6) * climbSpeed : 0;
                const dragA = 0.0029 * vLen * vLen
                    + (anyContact && !inCave ? CFG.SAND_DRAG * this.sink * (0.4 + weather.stormFactor) : 0)
                    + sandClimb;
                const dec = Math.min(dragA * h, vLen);
                this.vel.addScaledVector(velH.normalize(), -dec);
            }
            // lateral grip (drift when braking into a turn). Only while a
            // tyre touches the ground: in the air there is nothing to grip,
            // so the velocity vector must stay ballistic. The force is capped
            // by the friction circle (mu * N), so a turn too fast for the
            // tyre simply slides wide instead of gripping infinitely.
            const side = T.side.copy(this.up).cross(fwd).normalize();
            let latG = anyContact ? CFG.LAT_GRIP * (inCave ? 1 : weather.gripMul()) : 0;
            if (input.brake > 0.4 && Math.abs(input.steer) > 0.3) latG *= 0.3;
            if (!this.contacts[1]) latG *= 0.55;
            const vSide = this.vel.dot(side);
            this._drift = vSide / Math.max(1, this.vel.length());
            let aLat = 0;
            if (latG > 0) {
                // tyre lateral acceleration in m/s^2, capped by mu*g
                const want = -vSide * latG;
                aLat = THREE.MathUtils.clamp(want, -aMaxLat, aMaxLat);
                const dv = aLat * h;
                this.vel.addScaledVector(side, dv);
                // any excess side-slip beyond the grip limit stays in the
                // velocity (bike slides wide, it does not snap to the heading)
            }

            // ---- lateral balance: inverted pendulum + rider weight shift ----
            // equilibrium lean relative to the surface normal:
            //   leanEq = atan(side slope) + atan(aLat / g)
            // (side slope tilts the normal downhill; aLat is the centripetal
            // acceleration the tyres are actually delivering).
            // The rider shifts his body sideways (riderSide, -1..1 of
            // RIDER_SHIFT_MAX) to move the COG over the contact patch; if the
            // required shift saturates and the lean exceeds LEAN_TIP the bike
            // goes down sideways. Manual Q/E weight shift is added in main.js.
            // cornering lean demand is capped (excess lateral acceleration
            // just slides the tyre wide); side slope lean is NOT capped — a
            // slope steeper than the rider's lean limit tips the bike over.
            // The rider can lean at most to the bike's lean budget: cornering
            // lean demand uses only what remains after the side-slope angle.
            // On a steady slope traverse this keeps leanEq inside the stable
            // envelope, so normal riding is never accumulated as a fall.
            const leanRoom = Math.max(0, LEAN_TIP * 0.90 - Math.abs(slopeAng));
            const turnCap = Math.min(LEAN_TURN_MAX, leanRoom);
            const turnNeed = THREE.MathUtils.clamp(
                Math.atan2(aLat, gLat), -turnCap, turnCap);
            const leanEq = slopeAng + turnNeed;
            const manualSide = (typeof window !== 'undefined' && window._riderSide) || 0;
            // Closed-loop rider + chassis roll dynamics, in the spirit of the
            // classic counterweight motorcycle model (gyrobike):
            //   gravity/centrifugal drive the roll toward leanEq,
            //   the rider's lateral COG shift d contributes
            //   +(g/H) * (d/H) * cos(lean) to the roll acceleration
            //   (moving body left tips the bike left; opposite to the error
            //   restores balance), within RIDER_SHIFT_MAX.
            // leanEq = side-slope angle + cornering lean from real tyre aLat.
            const leanErr = leanEq - this.lean;
            // auto weight shift: opposite the roll error (and its rate) to
            // keep the COG over the contact line; manual Q/E adds to it.
            const autoShift = THREE.MathUtils.clamp(
                leanErr * LEAN_H / RIDER_SHIFT_MAX - this.leanRate * 0.10, -1, 1);
            const wantSide = THREE.MathUtils.clamp(autoShift + manualSide, -1, 1);
            this.riderSide += (wantSide - this.riderSide) * Math.min(1, 12 * h);
            const targetLean = leanEq;
            if (this._landLock > 0) this._landLock = Math.max(0, this._landLock - h);
            // Low-speed foot dab: a rider puts a boot down / paddles to keep
            // the bike up when nearly stopped. It stiffens the balance and
            // widens the recoverable lean envelope; it does not help at speed.
            const planted = anyContact || (this._nearStruct && this._stepOnStruct && this.groundTime > 0);
            const footDown = anyContact && this.vel.length() < 5.0 && !this.crashed;
            const touching = this._landLock > 0 && !footDown;
            let leanRateAcc;
            if (planted) {
                // right after touchdown the rider is absorbing the hit, not
                // magically correcting the roll: auto-balance is much weaker
                // for a moment, so the attitude prepared in flight matters.
                const K = footDown ? 22.0 : (touching ? 6.0 : 12.0);
                const C = footDown ? 11.0 : (touching ? 3.5 : 7.0);
                // rider weight shift as a real lateral torque about the
                // contact patch (saturates at the shift limit)
                const shiftTorque = (gLat / LEAN_H)
                    * (this.riderSide * RIDER_SHIFT_MAX / LEAN_H) * Math.cos(this.lean);
                leanRateAcc = K * (targetLean - this.lean) - C * this.leanRate + shiftTorque;
            } else {
                // In flight the bike does NOT straighten vertically. The
                // rider prepares the attitude for the PREDICTED LANDING POINT:
                // exact radial ballistic time (not "velocity · up" — the
                // chassis can be rolled/pitched), iterated against the real
                // support height at the landing spot (terrain OR a structure
                // like a sand ray), then the landing surface normal is
                // evaluated and expressed in the bike's transported frame
                // (yaw + pitch), so landing longitudinally vs transversely
                // relative to the slope gives the correct lean demand.
                this.riderSide += (manualSide - this.riderSide) * Math.min(1, 4 * h);
                const rAir = this.pos.length();
                const gAir = CFG.G * (terrain.R / rAir) * (terrain.R / rAir);
                const radA = this._airRad.copy(this.pos).normalize();
                const vRad = this.vel.dot(radA);
                const vH = this._airVH.copy(this.vel).addScaledVector(radA, -vRad);
                const vhLen = vH.length();
                const vhDir = vhLen > 0.1
                    ? (this._airVhDir || (this._airVhDir = new THREE.Vector3())).copy(vH).multiplyScalar(1 / vhLen)
                    : null;
                const land = this._airLand.copy(radA);
                let tAir = 0.2, landSurf = rAir - (CFG.WHEEL_R + CFG.SUS_REST);
                for (let it = 0; it < 3; it++) {
                    if (vhDir) {
                        const arc = Math.min(0.8, vhLen * tAir / terrain.R);
                        land.copy(radA).multiplyScalar(Math.cos(arc))
                            .addScaledVector(vhDir, Math.sin(arc)).normalize();
                    } else land.copy(radA);
                    landSurf = this._surfR(land, rAir + 4);
                    const drop = rAir - (landSurf + CFG.WHEEL_R + CFG.SUS_REST);
                    const disc = vRad * vRad + 2 * gAir * drop;
                    if (disc <= 0) { tAir = 0.06; break; }
                    tAir = THREE.MathUtils.clamp((vRad + Math.sqrt(disc)) / gAir, 0.04, 3.0);
                }
                // landing point surface normal (includes solid structures)
                const lp = this._airLandPos || (this._airLandPos = new THREE.Vector3());
                lp.copy(land).multiplyScalar(landSurf);
                const nLand = this._airN || (this._airN = new THREE.Vector3());
                this._surfNXYZ(lp.x, lp.y, lp.z, nLand, rAir + 4);
                // transport the bike's CURRENT orientation to the landing
                // point: heading, pitched wheelbase axis (pitch) and up
                const qT = this._airQ || (this._airQ = new THREE.Quaternion());
                qT.setFromUnitVectors(radA, land);
                const fwdT = this._airFwdT || (this._airFwdT = new THREE.Vector3());
                fwdT.copy(fwdP).applyQuaternion(qT);
                fwdT.addScaledVector(land, -fwdT.dot(land));
                if (fwdT.lengthSq() < 1e-5) {
                    fwdT.copy(this.heading).applyQuaternion(qT);
                    fwdT.addScaledVector(land, -fwdT.dot(land));
                }
                if (fwdT.lengthSq() < 1e-6) fwdT.copy(this._rs1.set(1, 0, 0).cross(land));
                fwdT.normalize();
                // Use the SAME slope convention as the grounded physics
                // (_slopeR): right = surface-normal × heading, sample the
                // support height ±0.8 m along that right vector at the
                // predicted landing spot. This guarantees the flight lean
                // target has the same sign as the ground equilibrium (the
                // normal-based formula gave the opposite sign on many slopes).
                const fwdS = this._airFwdS || (this._airFwdS = new THREE.Vector3());
                fwdS.copy(fwdT).addScaledVector(nLand, -fwdT.dot(nLand));
                if (fwdS.lengthSq() < 1e-6) fwdS.copy(this.heading).addScaledVector(nLand, -this.heading.dot(nLand));
                if (fwdS.lengthSq() < 1e-6) fwdS.copy(this._rs1.set(1, 0, 0).cross(nLand));
                fwdS.normalize();
                const sideL = this._airSide.crossVectors(nLand, fwdS).normalize();
                const rLand = landSurf + CFG.WHEEL_R + CFG.SUS_REST;
                const epsL = 0.8 / terrain.R;
                const cE2 = Math.cos(epsL), sE2 = Math.sin(epsL);
                const dR2 = this._rs1.copy(land).multiplyScalar(cE2)
                    .addScaledVector(sideL, sE2).normalize();
                const hR2 = this._surfR(dR2, rLand);
                const dL2 = this._rs1.copy(land).multiplyScalar(cE2)
                    .addScaledVector(sideL, -sE2).normalize();
                const hL2 = this._surfR(dL2, rLand);
                const slopeLand = Math.atan((hR2 - hL2) / 1.6);
                // how longitudinal the touchdown is (wheelbase vs ground track)
                let longK = 1;
                if (vhDir) {
                    const velL = this._airVelL || (this._airVelL = new THREE.Vector3());
                    velL.copy(vhDir).applyQuaternion(qT);
                    velL.addScaledVector(land, -velL.dot(land));
                    if (velL.lengthSq() > 1e-6) longK = Math.abs(fwdT.dot(velL.normalize()));
                }
                // lateral roll only is automatic; pitch stays with the rider.
                // Sideways touchdown reduces automatic roll authority so the
                // rider does not get a fake "upright" target when the bike is
                // actually landing across the slope.
                const airTarget = slopeLand * (0.35 + 0.65 * longK) + manualSide * 0.35;
                leanRateAcc = 14.0 * (airTarget - this.lean) - 6.5 * this.leanRate;
            }
            this.leanRate = THREE.MathUtils.clamp(this.leanRate + leanRateAcc * h, -6, 6);
            this.lean += this.leanRate * h;
            this.roll = -this.lean;             // visual convention (roll>0 = -side)
            if (anyContact && !this.crashed) {
                // Continuous loss-of-balance instead of a hard threshold:
                // from 85% of the lean limit upward the instability builds
                // proportionally; if the rider/centrifugal balance recovers
                // (lean returns inside the envelope, bike slides/rolls out),
                // it decays. When the integral reaches 1 the bike goes down.
                const soft = footDown ? LEAN_TIP * 1.00 : LEAN_TIP * 0.95;
                const tipEff = footDown ? LEAN_TIP * 1.35 : LEAN_TIP;
                const spanL = tipEff - soft;
                const pWrapped = Math.abs(normAngle(this.pitch));
                const pBad = pWrapped > 1.3 ? 1 : 0;
                const eBal = Math.max(0,
                    (Math.abs(this.lean) - soft) / spanL,
                    (Math.abs(targetLean) - soft) / spanL,
                    pBad);
                if (eBal > 0) {
                    this._instab += eBal * 2.0 * h;
                    this._crashHint = (pBad && Math.abs(this.lean) < 0.35)
                        ? (this.roll >= 0 ? -1 : 1) : (this.lean > 0 ? -1 : 1);
                } else {
                    this._instab = Math.max(0, this._instab - 1.2 * h);
                }
                // Delayed fall: the bike is allowed to wobble / slide /
                // recover. Only if the instability stays above the wobble
                // band for ~0.6 s does it actually go down.
                if (this._instab >= 0.8) {
                    this._fallTimer += h;
                    if (this._fallTimer >= 0.6) {
                        this._instab = 0; this._fallTimer = 0;
                        const dir = this._crashHint || (this.lean > 0 ? -1 : 1);
                        this.crashed = true; this.crashTimer = 1.4;
                        this.crashDir = dir;
                        this.vel.multiplyScalar(0.25);
                        this.events.push({ type: 'crash', topple: dir, side: true,
                                           lean: this.lean, harsh: false, instab: 1,
                                           delayed: true });
                    }
                } else {
                    this._fallTimer = Math.max(0, this._fallTimer - 1.5 * h);
                }
            } else if (!anyContact) {
                // Bouncing / momentarily airborne must NOT reset a real loss
                // of balance: keep the wobble timer running while instability
                // is high, otherwise an upside-down bike could "survive" by
                // skipping contacts. Only genuine recovery lowers it.
                this._instab = Math.max(0, this._instab - 0.35 * h);
                if (this._instab >= 0.8) {
                    this._fallTimer += h;
                    if (this._fallTimer >= 0.6) {
                        this._instab = 0; this._fallTimer = 0;
                        const dir = this._crashHint || (this.lean > 0 ? -1 : 1);
                        this.crashed = true; this.crashTimer = 1.4;
                        this.crashDir = dir;
                        this.vel.multiplyScalar(0.25);
                        this.events.push({ type: 'crash', topple: dir, side: true,
                                           lean: this.lean, harsh: false, instab: 1,
                                           delayed: true });
                    }
                } else {
                    this._fallTimer = Math.max(0, this._fallTimer - 1.5 * h);
                }
            }

            // storm wind pushes the bike along the local surface (weather.windLocal
            // is already the tangent wind under the rider)
            const wv = weather.windLocal || weather.wind;
            const wd2 = wv.x * this.up.x + wv.y * this.up.y + wv.z * this.up.z;
            const wk = weather.stormFactor * 0.05 * h;
            this.vel.x += (wv.x - this.up.x * wd2) * wk;
            this.vel.y += (wv.y - this.up.y * wd2) * wk;
            this.vel.z += (wv.z - this.up.z * wd2) * wk;

            // Static hold on sand: with no rider input a parked bike must not
            // creep downhill or get blown away by the storm wind. Fine sand /
            // tyres hold it while the tangent speed is small; once moving
            // faster than walking pace normal rolling physics takes over.
            if (anyContact && this._stepOnStruct) {
                // support surface tangential coupling (static friction of the
                // tyres against a moving structure; terrain has zero velocity
                // and uses the sand static hold below)
                const rel = T.velH.copy(this.vel).sub(this._platVel);
                rel.addScaledVector(this.up, -rel.dot(this.up));
                const rs = rel.length();
                if (rs > 1e-4) {
                    const driving = input.throttle > 0 || input.boost > 0;
                    const brakingP = input.brake > 0;
                    let k = driving ? 1.2 : (brakingP ? 2.5 : 10);
                    const parkedP = !driving && !brakingP && !input.hop;
                    if (parkedP && rs < 2.5) k = Math.max(k, (CFG.G + 2.5) / Math.max(rs, 0.4));
                    this.vel.addScaledVector(rel, -Math.min(1, k * h));
                }
            }
            if (anyContact && !this._stepOnStruct && !input.throttle && !input.brake && !input.boost && !input.hop) {
                // resting sand friction only holds on gentle ground: on a
                // steeper slope gravity's downhill component exceeds static
                // friction and the bike slides/rolls down on its own.
                // Measure the slope directly from the support normal vs the
                // planet radial (never from contact-gated _slopeF/_slopeR,
                // which could stay 0 when only one wheel touched).
                const sn = this._slopeN || (this._slopeN = new THREE.Vector3());
                this._surfNXYZ(this.pos.x, this.pos.y, this.pos.z, sn, this.pos.length());
                const invRr = 1 / Math.max(1, this.pos.length());
                const nd = Math.max(0.05, (sn.x * this.pos.x + sn.y * this.pos.y + sn.z * this.pos.z) * invRr);
                const slopeMag = Math.sqrt(Math.max(0, 1 - nd * nd)) / nd;
                if (slopeMag < 0.30) {
                    const vt = T.velH.copy(this.vel)
                        .addScaledVector(this.up, -this.vel.dot(this.up));
                    const vs = vt.length();
                    if (vs > 1e-4 && vs < 2.5) {
                        if (vs < 0.4) this.vel.addScaledVector(vt, -1);   // truly stopped
                        else this.vel.addScaledVector(vt, -Math.min(vs, (CFG.G + 2.5) * h) / vs);
                    }
                }
            }
            // hop: a real bunny-hop pop, not a tiny twitch. Rider extends
            // legs / unloads the suspension: stronger at speed, with a slight
            // nose-up kick so the bike jumps like a dirt bike (not a vertical
            // elevator). Still one impulse per F press (edge-detected input).
            if (input.hop && this.groundTime > 0) {
                const hspd = this.vel.length();
                this.vel.addScaledVector(this.up, 5.8 + Math.min(1.4, hspd * 0.03));
                this.pitchRate += 0.9;
                this.groundTime = 0;
                input.hop = false;
            }
        }

        // Rider weight shift: the rider throws his body back/forward and the
        // bike answers. In the air this is the ONLY pitch control (no ground to
        // push against), on the ground it preloads the wheelie/stoppie. The
        // value also drives the rider animation in _updateMesh.
        const wsTarget = input.lean;
        this.weightShift += (wsTarget - this.weightShift) * Math.min(1, 7 * h);
        this.boostVis += ((this.boosting ? 1 : 0) - this.boostVis) * Math.min(1, 10 * h);

        // suspension force, applied along the contact normals: pushing along
        // the chassis up-axis meant that against a steep wall the suspension
        // shoved the bike away from it instead of holding it on the surface
        this.vel.addScaledVector(this.springVec, h / CFG.MASS);

        // integrate
        this.pos.addScaledVector(this.vel, h);

        if (!inCave) {
        // ground following: same rule as the wheels — the ground may rise
        // faster than a hard clamp (that made the bike ride on invisible
        // stilts), but a short low-pass keeps steps from teleporting it.
        const pd = this._tv.copy(this.pos).normalize();
        const gRaw = this._surfR(pd, this.pos.length());
        const alt = this.pos.length();
        if (gRaw < this._gndSm) this._gndSm = gRaw;
        else this._gndSm += (gRaw - this._gndSm) * Math.min(1, 20 * h);
        // hard floor: the chassis cannot sink below the fully compressed
        // suspension — at full travel the axle sits WHEEL_R above the ground.
        // The old ground+0.22 floor left a 0.28 m dead zone below the bump
        // stop where the clamped lens reported cv = 0, so the fully compressed
        // spring kept pushing undamped and launched the bike back into the air.
        const floorR = Math.max(this._gndSm, gRaw) + CFG.WHEEL_R;
        if (alt < floorR) {
            const lift = floorR - alt;
            this.pos.multiplyScalar(floorR / alt);
            // Climbing costs energy: the ground constraint lifts the chassis
            // without changing velocity, which used to create free potential
            // energy and rocket the bike up slopes. Remove the equivalent
            // kinetic energy (m·g·Δh) on every constrained lift.
            if (lift > 1e-5) {
                const sp2 = this.vel.lengthSq();
                if (sp2 > 1e-6) {
                    const keep = Math.max(0, sp2 - 2 * gEff * lift);
                    this.vel.multiplyScalar(Math.sqrt(keep / sp2));
                }
            }
            // Resolve the impact against the REAL surface normal, not the
            // chassis up-axis: on a steep or vertical face the old code
            // reflected the (horizontal) inward velocity and the bike bounced
            // off a wall it should have slid down.
            const nG = T.nW;
            this._surfNXYZ(this.pos.x, this.pos.y, this.pos.z, nG, this.pos.length());
            const vn = this.vel.dot(nG);          // < 0 = moving into the surface
            if (vn < 0) {
                const impact = -vn;
                // inelastic on soft sand: kill the normal part, then absorb
                // PART of the remaining kinetic energy into the sand and
                // suspension. Hitting a rising slope at speed used to keep
                // nearly all tangential speed and rocket up it; now a hard
                // impact scrubs speed proportionally (energy -> deformation
                // of sand + damper heat), while gentle contacts lose almost
                // nothing.
                this.vel.addScaledVector(nG, -vn);
                const absorb = Math.min(0.55, impact * IMPACT_ABSORB * (0.6 + this.sink * 1.5));
                if (absorb > 0) this.vel.multiplyScalar(1 - absorb);
                // remember a hard hit so the sand heightfield itself deforms
                if (impact > 3) {
                    this._impact = Math.max(this._impact, impact);
                    this._impactDir.copy(this.pos).normalize();
                }
                // sand friction on the contact: steep faces slide, flat
                // landings scrub the tangential speed
                const vn2 = this.vel.dot(nG);
                const tx = this.vel.x - nG.x * vn2, ty = this.vel.y - nG.y * vn2,
                      tz = this.vel.z - nG.z * vn2;
                const tl = Math.hypot(tx, ty, tz);
                if (tl > 0.01) {
                    const scrub = Math.min(1, 1.6 * h);
                    this.vel.x -= tx * scrub;
                    this.vel.y -= ty * scrub;
                    this.vel.z -= tz * scrub;
                }
            }
        }

        } else {
            // cave chassis collision: sphere of radius ~0.5 m against the SDF
            const qc = caves.query(this.pos, this._cq);
            if (qc.air < 0.5) {
                T.nW.set(qc.nx, qc.ny, qc.nz);
                this.pos.addScaledVector(T.nW, 0.5 - qc.air);
                const vn = this.vel.dot(T.nW);
                if (vn < 0) {
                    this.vel.addScaledVector(T.nW, -vn);
                    this.vel.multiplyScalar(0.97);
                }
            }
        }

        // sink factor for drag / spray
        let sinkAcc = 0, cnt = 0;
        for (let i = 0; i < 2; i++) if (this.contacts[i]) { sinkAcc += (CFG.SUS_REST - this.lens[i]) / CFG.SUS_REST; cnt++; }
        this.sink += ((cnt ? sinkAcc / cnt : 0) - this.sink) * Math.min(1, 10 * h);

        // stuck rescue: buried or pinned against a slope with throttle applied
        if (!this.crashed && !inCave && anyContact && input.throttle > 0 && this.vel.length() < 0.8) {
            this.stuckTime += h;
            if (this.stuckTime > 2) {
                this.stuckTime = 0;
                this.pos.addScaledVector(this.up, 1.6);
                this._gndSm = this._surfRXYZ(this.pos.x, this.pos.y, this.pos.z, this.pos.length());
                this.vel.copy(fwdFlat).multiplyScalar(2);
                this.pitch = groundPitch; this.roll = 0; this.pitchRate = 0;
            }
        } else {
            this.stuckTime = 0;
        }

        // trick bookkeeping: grounded means groundTime > 0 (hysteresis,
        // so momentary contact flicker doesn't count as landing)
        if (this.groundTime <= 0) {
            if (!this.air) {
                this.air = true; this.airTime = 0; this.rotAcc = 0;
                this._flipBase = this.pitch;    // attitude when the wheels left
            }
            this.airTime += h;
            // world position of the centre of gravity, taken in the AIR attitude
            // (it is what decides whether the touchdown is balanced or not)
            this._airCog.copy(this.pos)
                .addScaledVector(this.up, this.COG_H)
                .addScaledVector(fwdP, this.COG_F);
            this._airPitch = this.pitch;
            this._airPitchRate = this.pitchRate;
        } else if (this.air) {
            this.air = false;
            if (inCave) {
                this.pitchRate = 0; this.rotAcc = 0;
                // a flip or a sideways landing on the tunnel wall is a fall:
                // the rider goes down, then rights the bike on the tube floor
                const pW = Math.abs(normAngle(this.pitch));
                const badAtt = pW > 1.25 || Math.abs(this.lean) > LEAN_TIP * 0.95;
                if (!this.crashed && this._noCrash <= 0 && badAtt) {
                    this.crashed = true; this.crashTimer = 1.4;
                    this.crashDir = this.lean >= 0 ? -1 : 1;
                    this.vel.multiplyScalar(0.25);
                    this._instab = 0; this._fallTimer = 0;
                    this.events.push({ type: 'crash', topple: this.crashDir,
                                       side: Math.abs(this.lean) > 0.8, harsh: true, instab: 1 });
                }
            } else {
            // --- balance on touchdown --------------------------------------
            // The bike stays up only while its centre of gravity is above the
            // contact patch. Where the C.o.G. lands relative to the two wheel
            // contacts decides everything: past a wheel it loops out or noses
            // over, off to the side it falls over. Rotation speed counts too —
            // a bike still rotating when it touches down keeps going over.
            const L2 = this._land;
            // contact points must be sampled NOW: the stored ones are from the
            // take-off frame, which is dozens of metres away after a jump
            for (let k = 0; k < 2; k++) {
                const wd = L2.wd.copy(L2.wp.copy(this.pos)
                    .addScaledVector(fwdP, CFG.WHEELBASE * 0.5 * (k === 0 ? 1 : -1))).normalize();
                (k === 0 ? L2.f : L2.r).copy(wd).multiplyScalar(this._surfR(wd, this.pos.length()));
            }
            L2.ax.copy(L2.f).sub(L2.r);
            const span = L2.ax.length();
            // COG at the instant of touchdown in the CURRENT frame. Using the
            // previous frame's _airCog (computed with the older, more tilted
            // air `up`) shifted it laterally by up*COG_H on a side slope and
            // made every small landing on a slope topple, even though the
            // same slope is perfectly rideable with the wheels down.
            const cog = this._cg.copy(this.pos)
                .addScaledVector(this.up, this.COG_H)
                .addScaledVector(fwdP, this.COG_F);
            let eLand = 0, hint = 0;     // continuous instability impulse
            // Local slope at the actual touchdown points (front vs rear wheel
            // contact radii), not the time-smoothed _gp: grazing a hill along
            // its tangent should use the hill's real slope.
            const gpLand = Math.atan2(L2.f.length() - L2.r.length(), Math.max(1, span));
            // Touchdown severity: normal speed into the surface and the angle
            // of the flight path relative to the slope. A shallow, tangential
            // contact on a hill is a skim, not a crash.
            const vnLand = this.vel.dot(this.up);        // < 0 = descending
            const vTanLand = Math.sqrt(Math.max(0,
                this.vel.lengthSq() - vnLand * vnLand));
            const descentAng = Math.atan2(Math.max(0, -vnLand), Math.max(0.5, vTanLand));
            const glancing = (-vnLand) < 2.2 || descentAng < 0.22;
            let over = 0, sPos = 0.5, latOff = 0, sideNeed = 0;
            if (span > 0.5) {
                L2.ax.multiplyScalar(1 / span);
                L2.mid.copy(L2.f).add(L2.r).multiplyScalar(0.5);
                // residual rotation at touchdown, ~0.25 s of it still acting
                over = normAngle((this._airPitch || 0) - gpLand)
                    + (this._airPitchRate || 0) * 0.25;
                const along = cog.dot(L2.ax) - L2.r.dot(L2.ax);
                sPos = along / span + Math.sin(over) * this.COG_H / span;
                // Lateral balance is measured across the axle in the frame of
                // the current surface normal, NOT along the old horizontal
                // right vector.
                L2.lat.crossVectors(this.up, L2.ax).normalize();
                latOff = this.vel.dot(L2.lat);
                const slipAng = Math.atan2(Math.abs(latOff),
                    Math.max(4, Math.abs(this.vel.dot(L2.ax))));
                sideNeed = Math.abs(Math.atan(this._slopeR || 0))
                    + slipAng + Math.abs(this.lean) * 0.5;
                this._landS = sPos; this._landL = latOff; this._landOver = over;
                // Continuous instability impulse from the touchdown: grows
                // smoothly past soft margins instead of a hard boolean. Mild
                // excess decays on the next frames (the bike rolls/slides
                // out, rider catches it); a real loss of support accumulates
                // past 1 and goes down.
                const severity = Math.min(1, 0.35 + (-vnLand) / 12);
                if (glancing) {
                    const eOver = Math.max(0, (Math.abs(over) - 1.25) / 0.5);
                    const eSide = Math.max(0, (Math.abs(latOff) - 12) / 8);
                    eLand = Math.max(eOver, eSide) * 0.6;
                    hint = eOver >= eSide ? (over > 0 ? 1 : -1) : (latOff > 0 ? 1 : -1);
                } else {
                    // COG distance outside the support [0,1] of the wheelbase;
                    // generous margins so a small hop / rough-but-fine landing
                    // adds only a tiny impulse that decays, not a fall.
                    const outFore = Math.max(0, 0.02 - sPos) + Math.max(0, sPos - 0.98);
                    const eFore = Math.max(0, (outFore - 0.04) / 0.12);
                    const eSide = Math.max(0, (sideNeed - 1.15) / 0.5);
                    const eOver = Math.max(0, (Math.abs(over) - 1.1) / 0.5);
                    eLand = Math.max(eFore, eSide, eOver) * severity;
                    hint = eFore >= eSide ? (sPos < 0.5 ? -1 : 1) : (latOff > 0 ? 1 : -1);
                }
                // micro-hops barely touch the ground; don't let them start a
                // fall at all
                if (this.airTime < 0.2) eLand *= Math.max(0, this.airTime / 0.2);
            }
            const mismatch = Math.abs(normAngle(this.pitch - gpLand));
            const harsh = !glancing && this.airTime > 0.5
                && mismatch > 1.05 && this.vel.length() > 9;
            if (harsh) {
                const eHarsh = Math.min(2, (mismatch - 1.05) / 0.5)
                    * Math.min(1, 0.55 + (-vnLand) / 10);
                if (eHarsh > eLand) { eLand = eHarsh; hint = Math.random() < 0.5 ? -1 : 1; }
            }
            if (this.airTime > 0.25) this._landLock = 0.2;
            if (eLand > 0 && this._noCrash <= 0) {
                this._instab = Math.max(this._instab, eLand);
                this._crashHint = hint || this._crashHint;
                // no instant crash here: the delayed wobble check (0.6 s)
                // runs in the following ground frames, so a bike that slides
                // or rolls out of a rough touchdown stays up.
            }
            if (!this.crashed && this.airTime > 0.3)
                this.events.push({ type: 'land', airTime: this.airTime, rot: this.rotAcc });
            this.pitchRate = 0;
            this.rotAcc = 0;
            }
        }
        // wheelies / stoppies
        if (!this.crashed && !inCave && anyContact) {
            if (this.contacts[1] && !this.contacts[0] && this.pitch > 0.15 && this.vel.length() > 4) {
                this.wheelieTime += h;
                if (this.wheelieTime > 1.2 && !this.wheelieAwarded) {
                    this.wheelieAwarded = true;
                    this.events.push({ type: 'wheelie', time: this.wheelieTime });
                }
            } else if (this.contacts[0] && !this.contacts[1] && this.pitch < -0.12) {
                this.stoppieTime += h;
                if (this.stoppieTime > 1.0 && !this.wheelieAwarded) {
                    this.wheelieAwarded = true;
                    this.events.push({ type: 'stoppie', time: this.stoppieTime });
                }
            } else {
                this.wheelieTime = 0; this.stoppieTime = 0; this.wheelieAwarded = false;
            }
        }
        this._wasInCave = inCave;
        this._onStruct = this._stepOnStruct;
        this._onRay = this._onStruct;
    }

    update(dt, input, weather, sandFX) {
        const sub = 3, h = dt / sub;
        for (let s = 0; s < sub; s++) this._step(h, input, weather, sandFX);
        // Speed shown to the rider / used for wheel spin is relative to the
        // surface under him: standing parked on a gliding sand ray means the
        // wheels do NOT roll even though the ray carries the bike at ~10 m/s.
        const rv = this._relVel || (this._relVel = new THREE.Vector3());
        rv.copy(this.vel);
        if (this._onStruct) rv.sub(this._platVel);
        this.speedKmh = rv.length() * 3.6;
        this._updateMesh(dt);
        if (this._impact > 3) this._impactDeform(sandFX);
        if (sandFX && !this.inCave && !this._onStruct && (!this.crashed || this.vel.length() > 0.5)) this._wheelFX(dt, input, sandFX);
    }

    // A hard impact digs a crater with a pushed-up sand collar in the
    // deformable height field, and throws a burst of sand particles. This is
    // the "voxel" side of the energy loss: the kinetic energy absorbed by the
    // hit is visible as displaced sand (chunk meshes rebuild because
    // deformSand marks them dirty).
    _impactDeform(sandFX) {
        const impact = this._impact, d = this._impactDir;
        this._impact = 0;
        const terrain = this.terrain;
        if (!terrain || !terrain.deformSand) return;
        if (this._onStruct) return;     // solid structure: no sand crater below
        // radius scales with the terrain cell so the crater is always
        // sampled by at least one grid corner (coarse LOD included)
        const cellArc = (terrain.R * Math.PI / 2) / (terrain.N - 1);
        const r = Math.min(16, Math.max(7, cellArc * 1.45, 3 + impact * 0.3));
        const depth = Math.min(2.5, (impact - 2) * 0.16) * (0.6 + this.sink * 0.8);
        const collar = depth * 0.45;
        terrain.deformSand(d, r, (ox, oy, oz, ang) => {
            const q = ang / r;
            if (q < 0.45) return -depth * (1 - (q / 0.45) * (q / 0.45));
            if (q < 1) return collar * Math.exp(-Math.pow((q - 0.7) / 0.25, 2));
            return 0;
        });
        // also scuff the loose aeolian sand layer
        terrain.carveXYZ(d.x * this.pos.length(), d.y * this.pos.length(),
                         d.z * this.pos.length(), Math.min(2.5, impact * 0.12));
        if (sandFX) {
            const n = Math.min(42, Math.floor(impact * 3));
            if (n > 0) {
                const p = this.pos, up = d;
                sandFX.burst(p.x, p.y, p.z, up.x, up.y, up.z,
                    n, Math.min(26, impact * 0.9), 1.2, 1.1);
            }
        }
    }

    // Sand spray + carved tracks from the REAL wheel-ground contact patches.
    // The physics probe uses the smoothed radial ground; the visible wheel is
    // shifted by the fork/swingarm travel and the chassis pitch/roll, so
    // spraying from the probe looked like sand came out of thin air. Here the
    // patch is the world point directly under each rendered wheel, dropped
    // onto the current sand surface.
    _wheelFX(dt, input, sandFX) {
        const terrain = this.terrain;
        const spd = this.vel.length();
        if (spd < 0.2) return;
        const nS = this._sn;
        const pt = this._tv || (this._tv = new THREE.Vector3());
        const dir = this._tv2 || (this._tv2 = new THREE.Vector3());
        for (let i = 0; i < 2; i++) {
            if (!this.contacts[i]) continue;
            const w = i === 1 ? this.wheelR : this.wheelF;
            const rad = i === 1 ? CFG.WHEEL_R * 1.06 : CFG.WHEEL_R;
            // wheelF/wheelR spin about X; the patch is directly under the axle
            // at the bottom of the tyre, in chassis (group) local coordinates
            // transform by the bike group's own pose (scene root is identity):
            // avoids updating the whole ~100-mesh hierarchy every frame
            pt.set(0, w.position.y - rad, w.position.z)
                .applyQuaternion(this.group.quaternion).add(this.group.position);
            dir.copy(pt).normalize();
            const gy = terrain.radiusAt(dir);
            pt.copy(dir).multiplyScalar(gy + 0.04);
            const store = i === 1 ? this._rearContact : this._frontContact;
            if (store) store.copy(pt); else if (i === 1) this._rearContact = pt.clone();
            else this._frontContact = pt.clone();
            terrain.normalAtXYZ(pt.x, pt.y, pt.z, nS);
            const vN = this.vel.dot(nS);
            const vtx = this.vel.x - nS.x * vN;
            const vty = this.vel.y - nS.y * vN;
            const vtz = this.vel.z - nS.z * vN;
            const intensity = this.sink * spd * (i === 1 ? (0.5 + input.throttle) : 0.4)
                * (1 + (this.boostVis || 0) * 1.5);
            const n = Math.min(30, Math.floor(intensity * 2.2 * 2.5));
            if (n > 0) {
                sandFX.wheel(pt.x, pt.y, pt.z, vtx, vty, vtz,
                    nS.x, nS.y, nS.z, n,
                    (i === 1 ? 2.4 : 1.5) + this.sink * 2.2,
                    i === 1 ? 0.3 + 0.35 * input.throttle : 0.15);
            }
            if (spd > 2) {
                const depth = Math.min(1.1, 0.2 + this.sink * 1.4) * Math.min(1, spd / 14) * 0.75;
                terrain.carveXYZ(pt.x, pt.y, pt.z, depth);
            }
        }
    }

    _updateMesh(dt) {
        const T = this._tmp;
        const fwdFlat = this.fwdFlat(T.fwd);
        const right = T.right.copy(this.up).cross(fwdFlat);
        if (right.lengthSq() < 0.09) right.copy(this._lastRight);
        right.normalize();
        this._lastRight.copy(right);
        // Orientation: yaw frame first, then a PITCH ROTATION about the local
        // right axis. Building the basis straight from (right, up, fwdP) breaks
        // down past 90 deg (fwdP becomes parallel to up, makeBasis is no longer
        // orthonormal) — which is exactly why the bike visibly swung to the left
        // in the middle of every Shift backflip.
        const fwd0 = T.fwd.copy(right).cross(this.up).normalize();
        void fwd0;
        const m = this._m4 || (this._m4 = new THREE.Matrix4());
        const fwdAxis = this._fwdAxis || (this._fwdAxis = new THREE.Vector3());
        fwdAxis.copy(right).cross(this.up).normalize();
        m.makeBasis(right, this.up, fwdAxis);
        this.group.quaternion.setFromRotationMatrix(m);
        this.group.rotateX(-this.pitch);
        this.group.position.copy(this.pos);
        this.group.rotateZ(this.roll);   // full physical lean (matches surface normal / rider COG)
        // suspension visuals: wheels travel, and the swingarm / chain / fork
        // sliders follow them instead of staying where they were modelled
        const halfWB = CFG.WHEELBASE / 2;
        // Front wheel travels ALONG THE FORK AXIS, with a VISUAL travel scaled
        // down (the physics stroke is 0.6 m; showing all of it made the fork
        // slide out like a telescope). Clamped to a believable 0.4 m range.
        const FD = this._forkAxis;
        const dlF = THREE.MathUtils.clamp((this.lens[0] - CFG.SUS_REST) * 0.34, -0.16, 0.24);
        const fy = -CFG.SUS_REST + FD.y * dlF;
        const fz = halfWB + FD.z * dlF;
        // visual steering: rotate the whole front assembly (wheel, fork
        // sliders, fender) around the steering-head axis. Smoothed and with a
        // moderate lock angle so the bars/wheel don't snap sharply on input.
        this._steerVisSm = (this._steerVisSm || 0)
            + ((this._steerVis || 0) - (this._steerVisSm || 0)) * Math.min(1, 9 * dt);
        const st = this._steerVisSm;
        const steerAng = -st * 0.30;
        const cs = Math.cos(steerAng), sn = Math.sin(steerAng);
        const PZ = FD.top.z;
        const rotZ = (z) => PZ + (z - PZ) * cs;
        const rotX = (x, z) => x * cs + (z - PZ) * sn;
        this.wheelF.position.set(rotX(0, fz), fy, rotZ(fz));
        // rear axle on the swingarm arc (rigid arm, fixed length)
        const P = this._rearPivot, arm = this._rearArm;
        // visual compression scaled down and clamped: the raw 0.6 m stroke
        // swung the swingarm through ~36 deg, which looked broken
        const comp = THREE.MathUtils.clamp((CFG.SUS_REST - this.lens[1]) * 0.38, -0.10, 0.32);
        const cC = THREE.MathUtils.clamp((arm.dy0 + comp) / arm.L, -1, 1);
        const phi = arm.delta - Math.acos(cC);
        const cph = Math.cos(phi), sph = Math.sin(phi);
        const dyA = arm.dy0 * cph - arm.dz0 * sph;
        const dzA = arm.dy0 * sph + arm.dz0 * cph;
        const ry = P.y + dyA, rz = P.z + dzA;
        this.wheelR.position.set(0, ry, rz);
        if (this._frontFender) {
            for (const f of this._frontFender) {
                const bz2 = f.userData.bz + this._forkAxis.z * dlF;
                f.position.x = rotX(0, bz2);
                f.position.y = f.userData.by + this._forkAxis.y * dlF;
                f.position.z = rotZ(bz2);
            }
        }
        if (this._swingArms) {
            this._aim(this._swingArms[0], -0.14, P.y, P.z, -0.14, ry, rz);
            this._aim(this._swingArms[1], 0.14, P.y, P.z, 0.14, ry, rz);
            // chain run: countershaft -> rear sprocket
            this._aim(this._chain, 0.15, 0.10, -0.10, 0.15, ry, rz);
            // rear shock: frame mount -> swingarm mount. It may COMPRESS but
            // never lengthens past its rest length (the tyre hangs, the spring
            // just returns to its static sag).
            const T = this._shockTop;
            const my = P.y + arm.f * dyA, mz = P.z + arm.f * dzA;
            let sy = my - T.y, sz = mz - T.z;
            const len = Math.hypot(sy, sz) || 1e-4;
            const useL = Math.min(len, this._shockRest);
            sy /= len; sz /= len;
            this._aim(this._shock, 0, T.y, T.z, 0, T.y + sy * useL, T.z + sz * useL);
            // coil spring over the upper part of the shock
            this._aim(this._spring, 0, T.y + sy * useL * 0.20, T.z + sz * useL * 0.20,
                                      0, T.y + sy * useL * 0.72, T.z + sz * useL * 0.72);
        }
        if (this._forkSliders) {
            // sliders start on the axis (under the upper tube) and end on the
            // axle -> collinear, and both ends follow the steering angle
            const sy = FD.top.y + FD.y * FD.len * 0.62;
            const sz = FD.top.z + FD.z * FD.len * 0.62;
            for (let k = 0; k < 2; k++) {
                const sx = this._forkTops[k];
                const tx = rotX(sx, sz), tz = rotZ(sz);
                const bx = rotX(sx, fz), bz = rotZ(fz);
                this._aim(this._forkSliders[k], tx, sy, tz, bx, fy, bz);
            }
        }
        this.wheelRotF += (this.frontWheelVel || 0) / CFG.WHEEL_R * dt;
        this.wheelRotR += (this.wheelVel || 0) / CFG.WHEEL_R * dt;
        this.wheelRot = this.wheelRotR;
        this.wheelF.rotation.y = steerAng;
        this.wheelF.rotation.x = this.wheelRotF;
        this.wheelR.rotation.x = this.wheelRotR;
        this.bar.rotation.y = -st * 0.32;
        if (this._boostFlame) {
            const bv = this.boostVis || 0;
            // the flame belongs to real boost use only: holding Shift in the
            // air / on an empty tank must not show an exhaust fire
            if (!this.boosting || this.boostFuel <= 0 || bv < 0.03) {
                this._boostFlame.visible = false;
                this._flameOff = 0;
                this._flameNext = 0.06 + Math.random() * 0.14;   // flame shows at once
            } else {
                // furious flame: continuous roar (length/width pulse) plus
                // short random dropouts, as if the jet keeps snuffing out
                this._flameT = (this._flameT || 0) + dt;
                if (this._flameOff > 0) {
                    this._flameOff -= dt;
                    this._boostFlame.visible = false;
                } else {
                    this._flameNext = (this._flameNext || 0) - dt;
                    if (this._flameNext <= 0) {
                        this._flameOff = 0.025 + Math.random() * 0.06;
                        this._flameNext = 0.08 + Math.random() * 0.20;
                        this._boostFlame.visible = false;
                    } else {
                        const t = this._flameT;
                        const roar = 0.72 + 0.22 * Math.sin(t * 53) + 0.14 * Math.sin(t * 97 + 1.3)
                            + 0.08 * Math.sin(t * 151 + 2.1);
                        const wide = 0.75 + 0.22 * Math.sin(t * 61 + 0.7) + 0.12 * Math.sin(t * 113 + 2.4);
                        // low fuel -> shorter, sputtering flame
                        const low = this.boostFuel < 0.25 ? 0.45 + 0.55 * (this.boostFuel / 0.25) : 1;
                        const fl = (0.55 + 0.8 * bv) * low * Math.max(0.35, roar * (0.85 + Math.random() * 0.3));
                        const fw = (0.78 + 0.42 * bv) * Math.max(0.55, wide * (0.9 + Math.random() * 0.2));
                        this._boostFlame.visible = true;
                        this._boostFlame.scale.set(fw, fl, fw);
                        this._boostFlame.material.opacity = 0.55 + Math.random() * 0.35;
                    }
                }
            }
        }
        // rider actively balances: leans into the turn smoothly
        const leanTarget = st * Math.min(0.5, 0.2 + this.vel.length() * 0.002);
        this._riderLean = (this._riderLean || 0) + (leanTarget - (this._riderLean || 0)) * Math.min(1, 4 * dt);
        this.rider.rotation.z = this._riderLean - this.roll * 0.1;
        // --- weight transfer animation ------------------------------------
        // Shift (lean = +1): hips slide back over the rear wheel, body opens up,
        // arms straighten, head looks up. Space (lean = -1): body folds over the
        // bar, hips forward, arms bend. In the air the same motion is what
        // rotates the bike, so the animation reads as the cause.
        const ws = THREE.MathUtils.clamp(this.weightShift || 0, -1, 1);
        this._wsVis = (this._wsVis || 0) + (ws - (this._wsVis || 0)) * Math.min(1, 8 * dt);
        const w = this._wsVis;
        this.rider.position.z = -0.20 - 0.26 * w;         // hips: back/forward
        this.rider.position.x = (this.riderSide || 0) * 0.18; // hang off left/right
        this.rider.position.y = 0.78 - Math.abs(w) * 0.07; // crouch a bit
        // While flipping, `pitch` is unbounded; feeding it straight into the
        // torso made the rider (head/arms) swing inside the bike and look like
        // he fell out. Use only the wrapped, clamped pitch lean.
        const pvis = THREE.MathUtils.clamp(normAngle(this.pitch) * 0.2, -0.25, 0.25);
        this.riderTorso.rotation.x = 0.35 - (this.air ? 0.28 : 0) + pvis - w * 0.62;
        this.riderTorso.rotation.y = st * 0.35;
        if (this.riderHead) this.riderHead.rotation.x = -w * 0.35;
        if (this.riderArmL) {
            this.riderArmL.rotation.x = -0.95 + w * 0.45;
            this.riderArmR.rotation.x = -0.95 + w * 0.45;
        }
        this.riderLegL.rotation.x = -0.7 + Math.abs(this._drift || 0) * 1.1 - w * 0.35;
        this.riderLegR.rotation.x = -0.7 - w * 0.35;
    }

    setSteerVis(s) { this._steerVis = s; }
}
