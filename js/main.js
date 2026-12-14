// Boot: build world behind a loading overlay, then wait for the player.
window.addEventListener('load', () => {
    const loading = document.getElementById('loading');
    const start = document.getElementById('start');
    setTimeout(() => {
        const game = new Game();
        game.init();
        window._game = game;
        loading.style.display = 'none';
        start.style.display = 'flex';
        const begin = () => {
            start.style.display = 'none';
            game.start();
            window.removeEventListener('keydown', begin);
            start.removeEventListener('click', begin);
        };
        start.addEventListener('click', begin);
        window.addEventListener('keydown', begin);
        const tokens = location.hash.slice(1).split(',');
        if (tokens.includes('auto') || tokens.includes('drive') || tokens.includes('cine')) begin();
        if (tokens.includes('drive')) window._drive = true;
        if (tokens.includes('night')) window._game.sky.time = 21.5;
        if (tokens.includes('storm')) {
            const w = window._game.weather;
            w.state = 'STORM'; w.targetStorm = 1; w.targetHaze = 0.5;
            w.stormFactor = 1; w.timer = 9999;
        }
        if (tokens.includes('cine')) window._game.cameraMode = 2;
    }, 60);
});
