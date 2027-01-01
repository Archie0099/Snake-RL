/* Draws the board exactly like the original pygame window (dqn/v2/snake_game.py):
   same colours, same 30-pixel cells, same score in the corner. The one addition is that
   the head and the tail slide between cells instead of jumping. */
(function (root) {
  'use strict';
  var CELL = 30, SIZE = 600;                 // the original window, scaled to fit
  var HEAT = [[250, 190, 60], [200, 70, 50], [95, 35, 85], [28, 22, 48]];

  function ramp(t) {
    t = Math.max(0, Math.min(0.9999, t)) * (HEAT.length - 1);
    var a = HEAT[Math.floor(t)], b = HEAT[Math.floor(t) + 1], f = t % 1;
    return 'rgb(' + a.map(function (v, k) { return Math.round(v + (b[k] - v) * f); }).join(',') + ')';
  }
  function rect(c, x, y, w, r) { // a rounded square
    c.beginPath();
    if (c.roundRect) c.roundRect(x, y, w, w, r);
    else { // browsers from before 2022, such as iOS 15
      c.moveTo(x + r, y);
      c.arcTo(x + w, y, x + w, y + w, r); c.arcTo(x + w, y + w, x, y + w, r);
      c.arcTo(x, y + w, x, y, r); c.arcTo(x, y, x + w, y, r);
      c.closePath();
    }
    c.fill();
  }
  function disc(c, x, y, r) { c.beginPath(); c.arc(x, y, r, 0, 7); c.fill(); }

  /* Where the tail was before this move, so that it can slide too. */
  function tailBefore(p, g, cells) {
    var v = p.view, tail = cells[cells.length - 1];
    if (!v || v.game !== g) v = p.view = { game: g, T: g.T, len: g.len, tail: tail, from: tail };
    if (v.T !== g.T) {
      v.from = g.T === v.T + 1 && g.len === v.len ? v.tail : tail; // it stays put after a meal
      v.T = g.T; v.len = g.len; v.tail = tail;
    }
    return v.from;
  }

  /* p: one pane {canvas, game, over}. o.heat: colour cells by distance from the head.
     o.glide: how far into the current move we are, 0 to 1. o.calm: no animation. */
  root.SnakeDraw = function (p, o) {
    var heat = o.heat, calm = o.calm;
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
    var from = tailBefore(p, g, cells), f = g.done || calm ? 1 : o.glide;
    var at = function (k) { return [k % N * CELL, Math.floor(k / N) * CELL]; };
    var slide = function (a, b) { a = at(a); b = at(b); return [a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f]; };
    if (f < 1 && from !== cells[L - 1]) { // the last block, still on its way
      var end = slide(from, cells[L - 1]);
      c.fillStyle = 'rgb(0, 40, 10)'; rect(c, end[0] + 1, end[1] + 1, CELL - 2, 3);
    }
    for (i = L - 1; i >= 0; i--) { // the head last: it slides out over its neck
      var green = Math.trunc(190 - 130 * i / Math.max(1, L - 1));
      c.fillStyle = i === 0 ? 'rgb(80, 255, 80)' : i === L - 1 ? 'rgb(0, 40, 10)' : 'rgb(0, ' + green + ', 20)';
      if (won && !calm) { // a full board: light runs along the snake
        var glow = Math.max(0, Math.sin(i * 0.14 - now / 120));
        c.fillStyle = 'rgb(' + Math.round(200 * glow) + ', ' + Math.round(green + (255 - green) * glow) + ', ' + Math.round(20 + 120 * glow) + ')';
      }
      var spot = i || L < 2 ? at(cells[i]) : slide(cells[1], cells[0]);
      rect(c, spot[0] + 1, spot[1] + 1, CELL - 2, 3);
    }

    // eyes
    var dx = E.DC[g.dir], dy = E.DR[g.dir], step = L > 1 ? cells[0] - cells[1] : 1;
    if (g.done === E.DIED) { dx = Math.abs(step) === 1 ? step : 0; dy = dx ? 0 : Math.sign(step); } // it turned but never moved
    var head = L > 1 ? slide(cells[1], cells[0]) : at(cells[0]), x = head[0] + 15, y = head[1] + 15;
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
