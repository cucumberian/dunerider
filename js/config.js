// Global tuning constants for the whole game.
const CFG = {
    // world / terrain
    TILE: 96,            // tile size in meters
    RES: 64,             // verts per tile side (RES+1 x RES+1 grid)
    VIEW_TILES: 4,       // radius in tiles around player -> (2*4+1)^2 = 81 tiles
    MAX_DELTA: 2.0,      // max sand deformation in meters

    // physics
    G: 6.4,              // reduced gravity of Arrakis
    MASS: 140,
    WHEELBASE: 1.5,
    WHEEL_R: 0.35,
    SUS_REST: 0.45,
    SUS_MAX: 0.75,
    SUS_K: 12000,
    SUS_C: 1600,
    ENGINE_ACC: 13.0,
    BRAKE_ACC: 9.0,
    TOP_SPEED: 36,
    SAND_GRIP: 0.62,     // base traction on soft sand
    LAT_GRIP: 5.2,
    SAND_DRAG: 2.4,      // extra resistance from sinking into sand

    // sand simulation
    CARVE_DEPTH: 0.22,
    CARVE_R: 0.7,
    RELAX_RATE: 0.012,   // how fast tracks refill with sand per second
    WIND_TRANSPORT: 0.55,// aeolian sand transport strength

    // sky / weather
    DAY_LENGTH: 420,     // seconds for a full 24h cycle
    START_HOUR: 9.5,

    // PS1 look
    RENDER_SCALE: 0.34,  // internal render resolution scale
    SNAP: 1.0 / 160.0,   // vertex snapping in screen space
};
