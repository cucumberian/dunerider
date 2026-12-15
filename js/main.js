// Boot: generate the world behind a loading overlay, then wait for the player.
window.addEventListener('load', () => {
    const loading = document.getElementById('loading');
    const start = document.getElementById('start');
    // test hook: #n=384 builds a lighter planet
    const nTok = location.hash.match(/n=(\d+)/);
    if (nTok) CFG.PLANET_N = Math.max(96, Math.min(2048, parseInt(nTok[1], 10)));
    const game = new Game();
    game.init(() => {
        window._game = game;
        loading.style.display = 'none';
        start.style.display = 'flex';
        const tokens = location.hash.slice(1).split(',');
        let riding = false;
        // Hide the mouse cursor while actually riding; show it on the start
        // screen, behind the Esc menu and in the Tab planetarium.
        const syncCursor = () => {
            const hide = riding && !game.paused && !game.planetarium;
            document.body.classList.toggle('riding', hide);
        };
        const begin = () => {
            start.style.display = 'none';
            game.start();
            riding = true;
            syncCursor();
            window.removeEventListener('keydown', begin);
            start.removeEventListener('click', begin);
        };
        setInterval(syncCursor, 60);
        window.addEventListener('keydown', (e) => {
            if (e.code === 'Escape' || e.code === 'Tab') setTimeout(syncCursor, 0);
            if (e.code === 'KeyQ') window._riderSide = 1;     // hang off left
            if (e.code === 'KeyE') window._riderSide = -1;    // hang off right
        });
        window.addEventListener('keyup', (e) => {
            if (e.code === 'KeyQ' || e.code === 'KeyE') window._riderSide = 0;
        });
        window.addEventListener('blur', () => { window._riderSide = 0; });
        start.addEventListener('click', begin);
        window.addEventListener('keydown', begin);
        if (tokens.includes('auto') || tokens.includes('drive') || tokens.includes('cine') || tokens.includes('nn')) begin();
        if (tokens.includes('drive')) window._drive = true;
        if (tokens.includes('nn')) window._nnDrive = true;   // neural-network rider
        if (tokens.includes('night')) game.sky.time = 21.5;
        if (tokens.includes('sunset')) game.sky.time = 18.6;
        if (tokens.includes('storm')) {
            const w = game.weather;
            w.state = 'STORM'; w.targetStorm = 1; w.targetHaze = 0.5;
            w.stormFactor = 1; w.timer = 9999;
        }
        if (tokens.includes('cine')) game.cameraMode = 2;
    });
});
