// Global tuning constants for the whole game.
const CFG = {
    // world / terrain
    PLANET_N: 768,       // cube-face grid resolution (override with #n=1024)
    TILE: 96,            // tile size in meters
    RES: 64,             // verts per tile side (RES+1 x RES+1 grid)
    VIEW_TILES: 4,       // radius in tiles around player -> (2*4+1)^2 = 81 tiles
    MAX_DELTA: 1.2,
    TRACK_MAX: 0.45,     // max wheel-track depth (no giant pits)
    WIND_MAX: 0.3,       // aeolian layer cap: wind never flattens the relief     // max wheel-track depth (no giant pits)      // max sand deformation in meters

    // physics
    G: 7.68,             // reduced gravity of Arrakis (+20% from 6.4)
    MASS: 140,
    WHEELBASE: 2.2,
    WHEEL_R: 0.5,
    SUS_REST: 0.6,
    SUS_MAX: 1.0,
    SUS_K: 7200,         // softer springs (was 12000: the bike pogo-sticked)
    SUS_C: 1250,         // damping ratio ~0.6: absorbs without launching
    ENGINE_ACC: 20.0,
    BOOST_ACC: 24.0,     // extra acceleration while Shift (boost) is held
    BOOST_SPEED: 104,    // boost speed cap, m/s (~375 km/h)
    BOOST_DRAIN: 0.68,   // boost fuel burned per second (~1.5 s of full boost)
    BOOST_RECHARGE: 0.11,// fuel regained per second while coasting (~9 s)
    BOOST_MIN: 0.12,     // need at least this much fuel to (re)start a boost
    BRAKE_ACC: 18.0,
    TOP_SPEED: 83,       // engine cutoff, m/s (~300 km/h — the bike is meant to be fast)
    SAND_GRIP: 0.62,     // base traction on soft sand
    LEAN_MAX: 1.2,       // max lateral lean the rider can hold (rad, ~69 deg)
    LAT_GRIP: 6.5,
    SAND_DRAG: 1.2,      // extra resistance from sinking into sand

    // sand simulation
    CARVE_DEPTH: 0.14,
    CARVE_R: 0.8,
    RELAX_RATE: 0.02,   // how fast tracks refill with sand per second
    WIND_TRANSPORT: 0.35,// aeolian sand transport strength

    // sky / weather
    DAY_LENGTH: 420,     // seconds for a full 24h cycle
    START_HOUR: 9.5,
    ORBIT_EULER: [-0.55, 0.3, 0.15],  // shared plane of Dune's orbit, moons and belt
    DUNE_AXIAL_TILT: 0.38,            // Dune's spin axis tilt against that plane (rad)

    // PS1 look
    RENDER_SCALE: 0.34,  // internal render resolution scale
    SNAP: 1.0,           // vertex snapping step in render-target pixels (PS1 look)
};
