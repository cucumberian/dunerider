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
        if (location.hash === '#auto') begin();
        if (location.hash === '#drive') { begin(); window._drive = true; }
    }, 60);
});
