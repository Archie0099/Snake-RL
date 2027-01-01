/* Draws the board exactly like the original pygame window (dqn/v2/snake_game.py):
   same colours, same 30-pixel cells, same score in the corner. */
(function (root) {
  'use strict';
  var CELL = 30, SIZE = 600;                 // the original window, scaled to fit
  var HEAT = [[250, 190, 60], [200, 70, 50], [95, 35, 85], [28, 22, 48]];

  function ramp(t) {
    t = Math.max(0, Math.min(0.9999, t)) * (HEAT.length - 1);
    var a = HEAT[Math.floor(t)], b = HEAT[Math.floor(t) + 1], f = t % 1;
    return 'rgb(' + a.map(function (v, k) { return Math.round(v + (b[k] - v) * f); }).join(',') + ')';
  }
  function rect(c, x, y, w, r) { c.beginPath(); c.roundRect(x, y, w, w, r); c.fill(); }
  function disc(c, x, y, r) { c.beginPath(); c.arc(x, y, r, 0, 7); c.fill(); }

  /* p: one pane {canvas, game, over}. heat: colour cells by distance from the head. */
  root.SnakeDraw = function (p, heat, calm) {
    var E = root.SnakeEngine, cv = p.canvas, px = Math.round(cv.clientWidth * (root.devicePixelRatio || 1));
    if (!px) return;
    if (cv.width !== px) { cv.width = px; cv.height = px; }
    var c = cv.getContext('2d'), g = p.game, N = E.N, i, q;
    c.setTransform(px / SIZE, 0, 0, px / SIZE, 0, 0);
    c.fillStyle = '#000'; c.fillRect(0, 0, SIZE, SIZE);
    if (heat && !p.over) {
      var dist = E.reachable(g);
      for (q = 0; q < E.CELLS; q++) {
        if (dist[q] < 0) continue;
        c.fillStyle = ramp(Math.sqrt(dist[q] / 42));
        c.fillRect(q % N * CELL, Math.floor(q / N) * CELL, CELL, CELL);
      }
    }
    c.fillStyle = heat ? 'rgba(0, 0, 0, .35)' : 'rgb(30, 30, 30)';
    for (i = 0; i <= N; i++) { c.fillRect(i * CELL, 0, 1, SIZE); c.fillRect(0, i * CELL, SIZE, 1); }

    if (g.food >= 0) {
      var fx = g.food % N * CELL, fy = Math.floor(g.food / N) * CELL;
      c.fillStyle = 'rgb(220, 50, 50)'; rect(c, fx + 2, fy + 2, CELL - 4, 4);
      c.fillStyle = 'rgb(255, 200, 200)'; disc(c, fx + 10.5, fy + 10.5, 3);
    }

    var cells = E.snake(g), L = cells.length, won = g.done === E.WON, now = performance.now();
    for (i = 0; i < L; i++) {
      var green = Math.trunc(190 - 130 * i / Math.max(1, L - 1));
      c.fillStyle = i === 0 ? 'rgb(80, 255, 80)' : i === L - 1 ? 'rgb(0, 40, 10)' : 'rgb(0, ' + green + ', 20)';
      if (won && !calm) { // a full board: light runs along the snake
        var glow = Math.max(0, Math.sin(i * 0.14 - now / 120));
        c.fillStyle = 'rgb(' + Math.round(200 * glow) + ', ' + Math.round(green + (255 - green) * glow) + ', ' + Math.round(20 + 120 * glow) + ')';
      }
      rect(c, cells[i] % N * CELL + 1, Math.floor(cells[i] / N) * CELL + 1, CELL - 2, 3);
    }

    // eyes
    var dx = E.DC[g.dir], dy = E.DR[g.dir], step = L > 1 ? cells[0] - cells[1] : 1;
    if (g.done === E.DIED) { dx = Math.abs(step) === 1 ? step : 0; dy = dx ? 0 : Math.sign(step); } // it turned but never moved
    var x = cells[0] % N * CELL + 15, y = Math.floor(cells[0] / N) * CELL + 15;
    [1, -1].forEach(function (s) {
      var ex = x + dx * 7 + dy * 6 * s + 0.5, ey = y + dy * 7 - dx * 6 * s + 0.5;
      c.fillStyle = '#fff'; disc(c, ex, ey, 3);
      c.fillStyle = '#000'; disc(c, ex, ey, 1);
    });

    // small boards get a larger score, so it can still be read on a phone
    var zoom = Math.max(1, 300 / cv.clientWidth * 1.15);
    if (won || heat) { c.shadowColor = '#000'; c.shadowBlur = 6 * px / SIZE; }
    c.font = 17 * zoom + 'px Arial, Helvetica, sans-serif'; c.textBaseline = 'top'; c.fillStyle = '#fff';
    c.fillText('Score: ' + g.score, 5, 10);
    c.shadowBlur = 0;
  };
})(window);
