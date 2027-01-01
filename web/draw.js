/* Draws one board: tiles, apple, snake and effects. Reads the game, never changes it. */
(function (root) {
  'use strict';
  var HEAT = [[255, 226, 110], [240, 120, 62], [128, 56, 120], [44, 34, 74]];
  var HEAD = [122, 230, 84], TAIL = [30, 138, 62], GOLD = [255, 226, 110];
  var CONFETTI = ['#ffd23f', '#ff5a4f', '#7ae654', '#5cc8ff', '#ffffff'];

  function mix(a, b, t) { return a.map(function (v, k) { return Math.round(v + (b[k] - v) * t); }); }
  function rgb(c) { return 'rgb(' + c.join(',') + ')'; }
  function ramp(stops, t) {
    t = Math.max(0, Math.min(0.9999, t)) * (stops.length - 1);
    return rgb(mix(stops[Math.floor(t)], stops[Math.floor(t) + 1], t % 1));
  }
  function disc(c, x, y, r) { c.beginPath(); c.arc(x, y, r, 0, 7); c.fill(); }

  /* p: one pane {canvas, game, over}. o: {heat, glide 0..1, calm}. */
  function draw(p, o) {
    var E = root.SnakeEngine, cv = p.canvas, px = Math.round(cv.clientWidth * (root.devicePixelRatio || 1));
    if (!px) return;
    if (cv.width !== px) { cv.width = px; cv.height = px; }
    var c = cv.getContext('2d'), N = E.N, s = px / N, g = p.game, now = performance.now();
    var cells = E.snake(g), L = cells.length, i, q;
    var X = function (k) { return (k % N + 0.5) * s; }, Y = function (k) { return (Math.floor(k / N) + 0.5) * s; };
    var v = watchGame(p, g, cells, now, o.calm);

    c.setTransform(1, 0, 0, 1, 0, 0);
    if (v.crashAt && now - v.crashAt < 320 && !o.calm) { // a short shake
      var k = 1 - (now - v.crashAt) / 320;
      c.translate(Math.sin(now / 16) * s * 0.22 * k, Math.cos(now / 21) * s * 0.16 * k);
    }

    // tiles, or the heat map of how far each cell is from the head
    var dist = o.heat && !p.over ? E.reachable(g) : null;
    for (q = 0; q < E.CELLS; q++) {
      var odd = (q + Math.floor(q / N)) % 2;
      c.fillStyle = odd ? '#1d3b2a' : '#224632';
      if (dist && dist[q] >= 0) c.fillStyle = ramp(HEAT, Math.sqrt(dist[q] / 42) + odd * 0.02);
      c.fillRect(Math.floor(X(q) - s / 2), Math.floor(Y(q) - s / 2), Math.ceil(s) + 1, Math.ceil(s) + 1);
    }
    if (g.food >= 0) apple(c, X(g.food), Y(g.food), s * (o.calm ? 1 : 1 + Math.sin(now / 260) * 0.045));

    // The head and the tail glide between cells, the rest of the body lies still.
    var pts = cells.map(function (k) { return [X(k), Y(k)]; }), f = p.over || o.calm ? 1 : o.glide;
    var between = function (a, b) { return [X(a) + (X(b) - X(a)) * f, Y(a) + (Y(b) - Y(a)) * f]; };
    if (L > 1) pts[0] = between(cells[1], cells[0]);
    pts.push(between(v.tailFrom, cells[L - 1]));
    var n = pts.length, line = function (dx, dy) {
      c.beginPath();
      pts.forEach(function (t, j) { c[j ? 'lineTo' : 'moveTo'](t[0] + dx, t[1] + dy); });
      c.stroke();
    };
    c.lineCap = c.lineJoin = 'round';
    c.strokeStyle = '#0a2012'; c.lineWidth = s * 0.9; line(0, 0);
    for (i = n - 1; i > 0; i--) {
      var t = i / n, color = mix(HEAD, TAIL, t);
      if (v.wonAt) color = mix(color, GOLD, Math.max(0, Math.sin(i * 0.16 - (now - v.wonAt) / 110)) * 0.9);
      c.strokeStyle = rgb(color); c.lineWidth = s * 0.74;
      c.beginPath(); c.moveTo(pts[i][0], pts[i][1]); c.lineTo(pts[i - 1][0], pts[i - 1][1]); c.stroke();
    }
    c.fillStyle = 'rgba(8, 60, 24, .3)';
    for (i = 2; i < n - 1; i += 2) disc(c, pts[i][0], pts[i][1], s * 0.17);
    c.strokeStyle = 'rgba(255, 255, 255, .2)'; c.lineWidth = s * 0.12; line(-s * 0.15, -s * 0.17);
    v.meals.forEach(function (m) { // a swallowed apple travels down the body
      var at = Math.floor((now - m) / 45);
      if (at > 0 && at < n - 1) { c.fillStyle = rgb(mix(HEAD, TAIL, at / n)); disc(c, pts[at][0], pts[at][1], s * 0.46); }
    });

    var dx = L > 1 ? Math.sign(X(cells[0]) - X(cells[1])) : 1, dy = L > 1 ? Math.sign(Y(cells[0]) - Y(cells[1])) : 0;
    head(c, pts[0][0], pts[0][1], Math.atan2(dy, dx), s, g.food >= 0 ? [X(g.food), Y(g.food)] : null, p.over && !v.wonAt, now, o.calm);
    effects(c, v, px, s, now);
  }

  /* Notice what happened since the last frame: a move, a meal, a crash, a full board. */
  function watchGame(p, g, cells, now, calm) {
    var E = root.SnakeEngine, v = p.view, tail = cells[cells.length - 1];
    if (!v || v.game !== g) v = p.view = { game: g, T: g.T, score: g.score, food: g.food, tail: tail, tailFrom: tail, meals: [], bits: [] };
    if (v.T !== g.T) {
      var ate = v.score !== g.score;
      v.tailFrom = g.T === v.T + 1 && !ate ? v.tail : tail;
      // at high speed only some meals get an effect, or the board fills with them
      if (ate && !calm && !(now - v.meals[v.meals.length - 1] < 400)) {
        v.meals = v.meals.concat(now).slice(-4);
        if (v.food >= 0) burst(v, (v.food % E.N + 0.5) / E.N, (Math.floor(v.food / E.N) + 0.5) / E.N, 9, ['#ff5a4f', '#ffb3a8', '#fff3d6'], now);
      }
      v.T = g.T; v.score = g.score; v.food = g.food; v.tail = tail;
    }
    if (g.done && !v.ended) {
      v.ended = true;
      if (g.done === E.WON) { v.wonAt = now; if (!calm) rain(v, now); } else v.crashAt = now;
    }
    v.meals = v.meals.filter(function (m) { return now - m < 45 * 410; });
    return v;
  }

  function burst(v, x, y, count, colors, now) {
    for (var i = 0; i < count; i++) {
      var a = Math.random() * 6.3, r = 0.05 + Math.random() * 0.09;
      v.bits.push({ x: x, y: y, vx: Math.cos(a) * r, vy: Math.sin(a) * r - 0.03, fall: 0.12, t: now, life: 450, color: colors[i % colors.length], size: 0.1 });
    }
  }
  function rain(v, now) {
    for (var i = 0; i < 170; i++) {
      v.bits.push({ x: Math.random(), y: -0.05, vx: (Math.random() - 0.5) * 0.25, vy: 0.5 + Math.random() * 0.5, fall: 0.25, t: now + Math.random() * 2200, life: 2600, color: CONFETTI[i % 5], size: 0.2, spin: Math.random() * 9 });
    }
  }
  function effects(c, v, px, s, now) {
    v.bits = v.bits.filter(function (b) { return now - b.t < b.life; });
    v.bits.forEach(function (b) {
      var a = (now - b.t) / b.life;
      if (a < 0) return;
      var x = (b.x + b.vx * a) * px, y = (b.y + b.vy * a + b.fall * a * a) * px;
      c.globalAlpha = 1 - a * a; c.fillStyle = b.color;
      if (b.spin) {
        c.save(); c.translate(x, y); c.rotate(b.spin + a * 9);
        c.fillRect(-s * b.size, -s * b.size / 2, s * b.size * 2, s * b.size); c.restore();
      } else disc(c, x, y, s * b.size * (1 - a * 0.6));
    });
    c.globalAlpha = 1;
  }

  function apple(c, x, y, s) {
    c.fillStyle = 'rgba(0, 0, 0, .28)';
    c.beginPath(); c.ellipse(x, y + s * 0.36, s * 0.3, s * 0.1, 0, 0, 7); c.fill();
    c.fillStyle = '#e8382f'; disc(c, x - s * 0.13, y + s * 0.05, s * 0.28); disc(c, x + s * 0.13, y + s * 0.05, s * 0.28);
    c.strokeStyle = '#6b3b1c'; c.lineWidth = s * 0.08; c.lineCap = 'round';
    c.beginPath(); c.moveTo(x, y - s * 0.15); c.quadraticCurveTo(x, y - s * 0.32, x + s * 0.06, y - s * 0.4); c.stroke();
    c.fillStyle = '#7ae654'; c.beginPath(); c.ellipse(x + s * 0.2, y - s * 0.31, s * 0.15, s * 0.075, -0.5, 0, 7); c.fill();
    c.fillStyle = 'rgba(255, 255, 255, .65)'; c.beginPath(); c.ellipse(x - s * 0.2, y - s * 0.04, s * 0.06, s * 0.1, 0.5, 0, 7); c.fill();
  }

  function head(c, x, y, angle, s, food, dead, now, calm) {
    var near = food && Math.hypot(food[0] - x, food[1] - y) < s * 1.9, flick = !calm && !near && !dead && now % 2300 < 260;
    c.save(); c.translate(x, y); c.rotate(angle);
    if (flick) {
      c.strokeStyle = '#ff5a6e'; c.lineWidth = s * 0.07;
      c.beginPath(); c.moveTo(s * 0.4, 0); c.lineTo(s * 0.72, 0); c.lineTo(s * 0.84, -s * 0.1); c.moveTo(s * 0.72, 0); c.lineTo(s * 0.84, s * 0.1); c.stroke();
    }
    c.fillStyle = '#0a2012'; c.beginPath(); c.ellipse(s * 0.07, 0, s * 0.6, s * 0.54, 0, 0, 7); c.fill();
    c.fillStyle = rgb(HEAD); c.beginPath(); c.ellipse(s * 0.07, 0, s * 0.52, s * 0.46, 0, 0, 7); c.fill();
    if (near && !dead) { c.fillStyle = '#5a1420'; c.beginPath(); c.ellipse(s * 0.42, 0, s * 0.18, s * 0.25, 0, 0, 7); c.fill(); } // about to bite
    c.restore();
    var blink = !calm && now % 3700 < 110, look = food ? Math.atan2(food[1] - y, food[0] - x) : angle;
    [-1, 1].forEach(function (m) {
      var ex = x + Math.cos(angle) * s * 0.02 - Math.sin(angle) * m * s * 0.27, ey = y + Math.sin(angle) * s * 0.02 + Math.cos(angle) * m * s * 0.27;
      c.fillStyle = '#0a2012'; disc(c, ex, ey, s * 0.235);
      c.fillStyle = blink ? rgb(HEAD) : '#fff'; disc(c, ex, ey, s * 0.19);
      if (blink) return;
      c.fillStyle = c.strokeStyle = '#0a2012';
      if (!dead) { disc(c, ex + Math.cos(look) * s * 0.075, ey + Math.sin(look) * s * 0.075, s * 0.105); return; }
      c.lineWidth = s * 0.07; c.beginPath();
      c.moveTo(ex - s * 0.09, ey - s * 0.09); c.lineTo(ex + s * 0.09, ey + s * 0.09); c.moveTo(ex + s * 0.09, ey - s * 0.09); c.lineTo(ex - s * 0.09, ey + s * 0.09); c.stroke();
    });
  }

  root.SnakeDraw = { draw: draw, confetti: function (p) { if (p.view) rain(p.view, performance.now()); } };
})(window);
