/* Draws the board. The look is the original pygame window (black board, green blocks that
   darken towards the tail, red food, score in the corner) with the details refined. */
(function (root) {
  'use strict';
  var HEAD = [88, 255, 88], NECK = [8, 202, 32], TAIL = [0, 66, 18], DEAD = [92, 100, 92];
  var HEAT = [[250, 190, 60], [200, 70, 50], [95, 35, 85], [28, 22, 48]];

  function mix(a, b, t) { return a.map(function (v, k) { return Math.round(v + (b[k] - v) * t); }); }
  function rgb(c, a) { return 'rgba(' + c.join(',') + ',' + (a === undefined ? 1 : a) + ')'; }
  function ramp(t) {
    t = Math.max(0, Math.min(0.9999, t)) * (HEAT.length - 1);
    return rgb(mix(HEAT[Math.floor(t)], HEAT[Math.floor(t) + 1], t % 1));
  }

  /* p: one pane {canvas, game, over}. o: {heat, calm, glide}, glide = how far into the
     current move we are (0 to 1). */
  root.SnakeDraw = function (p, o) {
    var E = root.SnakeEngine, cv = p.canvas, px = Math.round(cv.clientWidth * (root.devicePixelRatio || 1));
    if (!px) return;
    if (cv.width !== px) { cv.width = px; cv.height = px; }
    var c = cv.getContext('2d'), g = p.game, N = E.N, s = px / N, now = performance.now(), i, q;
    var cells = E.snake(g), L = cells.length, won = g.done === E.WON, lost = g.done && !won;
    var v = remember(p, g, cells, now), f = g.done || o.calm ? 1 : o.glide;
    var at = function (k) { return [k % N * s, Math.floor(k / N) * s]; };
    var slide = function (a, b) { a = at(a); b = at(b); return [a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f]; };
    var block = function (x, y, inset, radius) { c.beginPath(); c.roundRect(x + inset, y + inset, s - 2 * inset, s - 2 * inset, radius); c.fill(); };

    c.fillStyle = '#050605'; c.fillRect(0, 0, px, px);
    if (o.heat && !g.done) {
      var dist = E.reachable(g);
      for (q = 0; q < E.CELLS; q++) {
        if (dist[q] < 0) continue;
        c.fillStyle = ramp(Math.sqrt(dist[q] / 42));
        c.fillRect(Math.round(at(q)[0]), Math.round(at(q)[1]), Math.ceil(s), Math.ceil(s));
      }
    }
    // hairlines on whole pixels, inside the board only
    var hair = Math.max(1, Math.round(px / 900));
    c.fillStyle = o.heat ? 'rgba(0,0,0,.28)' : 'rgba(255,255,255,.075)';
    for (i = 1; i < N; i++) { c.fillRect(Math.round(i * s), 0, hair, px); c.fillRect(0, Math.round(i * s), px, hair); }

    if (g.food >= 0) {
      var a = at(g.food), grow = o.calm ? 1 : Math.min(1, 0.55 + (now - v.foodAt) / 320), fx = a[0] + s / 2, fy = a[1] + s / 2;
      glow(c, fx, fy, s * 1.5, [255, 62, 62], o.calm ? 0.2 : 0.2 + 0.05 * Math.sin(now / 420));
      var red = c.createLinearGradient(0, a[1], 0, a[1] + s);
      red.addColorStop(0, '#ff6259'); red.addColorStop(1, '#d92c35');
      c.fillStyle = red; block(a[0], a[1], s * (0.5 - 0.39 * grow), s * 0.22);
      c.fillStyle = 'rgba(255,255,255,.75)'; c.beginPath(); c.arc(fx - s * 0.16, fy - s * 0.17, s * 0.065 * grow, 0, 7); c.fill();
    }

    // Body, tail first. Each block runs on into the next one through a darker seam, so the
    // path stays clear where the snake lies next to itself.
    var gap = Math.max(1, s * 0.05), color = function (i) {
      var t = i / Math.max(1, L - 1), k = mix(NECK, TAIL, Math.pow(t, 0.85));
      if (won && !o.calm) k = mix(k, [214, 255, 190], Math.max(0, Math.sin(i * 0.14 - now / 130)) * 0.85);
      return lost ? mix(k, DEAD, 0.62) : k;
    };
    var spots = cells.map(at);
    if (L > 1) spots.push(slide(v.tailFrom, cells[L - 1])); // the end of the tail, still moving up
    for (i = spots.length - 1; i > 0; i--) {
      var k = color(Math.min(i, L - 1)), x = spots[i][0], y = spots[i][1], next = i > 1 ? spots[i - 1] : slide(cells[1], cells[0]);
      c.fillStyle = rgb(mix(k, [0, 0, 0], 0.34));
      var x0 = Math.min(x, next[0]), y0 = Math.min(y, next[1]), wide = s * 0.13;
      c.fillRect(x0 + wide, y0 + wide, Math.abs(x - next[0]) + s - 2 * wide, Math.abs(y - next[1]) + s - 2 * wide);
      var skin = c.createLinearGradient(0, y, 0, y + s);
      skin.addColorStop(0, rgb(mix(k, [255, 255, 255], 0.1))); skin.addColorStop(1, rgb(mix(k, [0, 0, 0], 0.1)));
      c.fillStyle = skin; block(x, y, gap, s * 0.17);
    }

    var h = L > 1 ? slide(cells[1], cells[0]) : at(cells[0]), cx = h[0] + s / 2, cy = h[1] + s / 2;
    var bite = o.calm ? 0 : Math.max(0, 1 - (now - v.ateAt) / 170), top = lost ? mix(HEAD, DEAD, 0.45) : HEAD;
    if (!lost && !o.heat) glow(c, cx, cy, s * 1.5, HEAD, 0.13);
    var face = c.createLinearGradient(0, h[1], 0, h[1] + s);
    face.addColorStop(0, rgb(mix(top, [255, 255, 255], 0.22))); face.addColorStop(1, rgb(top));
    c.fillStyle = face; block(h[0], h[1], gap * 0.6 - s * 0.07 * bite, s * 0.24);
    var step = L > 1 ? cells[0] - cells[1] : 1, dx = Math.abs(step) === 1 ? step : 0, dy = dx ? 0 : Math.sign(step);
    [1, -1].forEach(function (m) {
      var ex = cx + dx * s * 0.17 + dy * m * s * 0.21, ey = cy + dy * s * 0.17 - dx * m * s * 0.21;
      c.fillStyle = '#fff'; c.beginPath(); c.arc(ex, ey, s * 0.13, 0, 7); c.fill();
      c.fillStyle = '#07140a'; c.beginPath(); c.arc(ex + dx * s * 0.035, ey + dy * s * 0.035, s * 0.07, 0, 7); c.fill();
    });

    // the score steps back while the snake is underneath it
    var css = px / cv.clientWidth, size = Math.max(13, Math.min(18, cv.clientWidth / 34)) * css, covered = false;
    for (i = 0; i < L; i++) if (cells[i] < N && cells[i] * s < size * 5.2) covered = true;
    v.fade = v.fade === undefined || o.calm ? +covered : v.fade + (covered - v.fade) * 0.15;
    c.globalAlpha = 1 - 0.62 * v.fade;
    c.textBaseline = 'alphabetic'; c.fillStyle = '#fff';
    c.font = '600 ' + size + 'px "Segoe UI", system-ui, Arial, sans-serif';
    c.fillText('Score: ' + g.score, size * 0.6, size * 1.45);
    c.globalAlpha = 1;
  };

  function glow(c, x, y, r, color, strength) {
    var light = c.createRadialGradient(x, y, 0, x, y, r);
    light.addColorStop(0, rgb(color, strength)); light.addColorStop(1, rgb(color, 0));
    c.fillStyle = light; c.fillRect(x - r, y - r, 2 * r, 2 * r);
  }

  /* What the drawing needs from the move before: where the tail was, when it last ate. */
  function remember(p, g, cells, now) {
    var v = p.view, tail = cells[cells.length - 1];
    if (!v || v.game !== g) return p.view = { game: g, T: g.T, len: g.len, tail: tail, tailFrom: tail, ateAt: 0, foodAt: now };
    if (v.T !== g.T) {
      var ate = g.len !== v.len;
      v.tailFrom = g.T === v.T + 1 && !ate ? v.tail : tail;
      if (ate) v.ateAt = v.foodAt = now;
      v.T = g.T; v.len = g.len; v.tail = tail;
    }
    return v;
  }
})(window);
