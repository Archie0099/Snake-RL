/* Page logic. Game rules and the agent are in engine.js. */
(function () {
  'use strict';
  var E = window.SnakeEngine;
  var $ = function (s, el) { return (el || document).querySelector(s); };
  var $$ = function (s, el) { return Array.prototype.slice.call((el || document).querySelectorAll(s)); };

  var SPEEDS = [2, 5, 10, 20, 40, 100, 300, 1000, 3000, 10000]; // moves per second
  var HUMAN_MS = 140, END_PAUSE = 1800;
  var reduced = window.matchMedia('(prefers-reduced-motion: reduce)').matches;

  var trained = null; // a damaged weights file should not take the whole page down
  try {
    if (window.SNAKE_WEIGHTS) trained = E.loadWeights(window.SNAKE_WEIGHTS);
  } catch (e) { console.warn('weights.js could not be read', e); }
  var shapes = trained || E.loadWeights(blankWeights());
  var untrained = E.randomWeights(shapes, 7);
  var replays = (Array.isArray(window.SNAKE_REPLAYS) ? window.SNAKE_REPLAYS : [])
    .filter(function (r) { return r && r.id && r.foods && typeof r.moves === 'string'; });

  function blankWeights() { // shapes only, so the control still works without weights.js
    var zeros = function (n) { return btoa(new Array(n * 4 + 1).join('\0')); };
    return { win: 7, nFeat: 71, w1: zeros(64 * 71), b1: zeros(64), w2: zeros(64 * 64), b2: zeros(64), w3: zeros(64), b3: zeros(1) };
  }

  var players = [];
  if (trained) players.push({ id: 'learned', name: 'Learned agent', net: trained, note: 'A small network picks every move from what its sensors report. No search.' });
  players.push({ id: 'solver', name: 'Perfect solver', note: 'Hand-written, no learning. Follows a loop through every square and takes safe shortcuts.' });
  players.push({ id: 'untrained', name: 'Untrained network', net: untrained, note: 'The control: same sensors and network, random weights.' });
  replays.forEach(function (r) {
    players.push({ id: 'replay:' + r.id, name: r.name || r.id, replay: r, note: 'Recorded game. ' + (r.note || '') });
  });
  function byId(id) { return players.filter(function (p) { return p.id === id; })[0] || players[0]; }

  var touchy = window.matchMedia('(pointer: coarse)').matches;
  var app = $('#app');
  var state = { mode: 'watch', running: !reduced, speed: 3, overlay: false, due: 0, last: null, restartAt: 0 };

  var panes = $$('.pane').map(function (el, i) {
    return {
      el: el, canvas: $('canvas', el), select: $('select', el), banner: $('.banner', el),
      score: $('.score b', el), player: null, game: null, meals: 0, move: 0, think: null,
      over: '', last: '', index: i, dirty: true
    };
  });

  /* ---------- one game ---------- */

  /* The recorded game on this board, if any. People always get fresh food in Play. */
  function recording(p) {
    return state.mode !== 'play' && p.player && p.player.replay || null;
  }

  function reset(p) {
    var rec = recording(p);
    p.game = E.newGame(undefined, rec ? rec.foods[0] : -1);
    p.meals = 0; p.move = 0; p.over = ''; p.think = null; p.dirty = true;
    p.queue = []; p.started = false; p.overAt = 0;
  }

  function think(p) {
    var w = p.player.net;
    if (!w) return null;
    var f = E.features(p.game, w.win), s = E.scoreMoves(f.x, f.legal, w);
    var probs = E.probabilities(s, f.legal);
    return { move: E.pick(probs, Math.random()), probs: probs };
  }

  function chooseMove(p) {
    var rec = recording(p);
    if (rec) return Number(rec.moves[p.move]);
    if (p.player.net) return (p.think || think(p)).move;
    return E.solverMove(p.game);
  }

  function advance(p) {
    if (p.over) return;
    var g = p.game, rec = recording(p), action;
    if (state.mode === 'play') {
      var want = p.queue.shift();
      var rel = want === undefined ? 0 : (want - g.dir + 4) % 4;
      action = rel === 1 ? 1 : rel === 3 ? 2 : 0;
      g.since = 0; // no hunger limit for people
    } else {
      action = chooseMove(p);
    }
    var cell = E.target(g, action);
    var next = rec && p.meals + 1 < rec.foods.length ? rec.foods[p.meals + 1] : -1;
    p.meals += E.step(g, action, next);
    p.move++;
    p.think = null;
    p.dirty = true;
    if (g.done === E.WON) finish(p, 'Filled the board');
    else if (g.done === E.STARVED) finish(p, 'Starved: too long without food');
    else if (g.done === E.DIED) finish(p, cell < 0 ? 'Hit the wall' : 'Hit its own body');
    else if (rec && p.move >= rec.moves.length) finish(p, 'Recording ends here');
  }

  function finish(p, why) {
    var human = state.mode === 'play';
    if (human) why = why.replace('its own', 'your own');
    p.over = why + ' at ' + p.game.score;
    p.last = p.over;
    p.overAt = performance.now();
    if (human) saveBest(p.game.score);
  }

  function restartAll() {
    active().forEach(reset);
    state.restartAt = 0; state.due = 0;
    if (state.mode === 'play') state.running = true;
  }

  function active() { return state.mode === 'race' ? panes : [panes[0]]; }

  /* ---------- best score ---------- */

  var best = 0;
  try { best = Number(localStorage.getItem('snake-best')) || 0; } catch (e) { /* storage can be blocked */ }
  function saveBest(score) {
    if (score <= best) return;
    best = score;
    try { localStorage.setItem('snake-best', String(best)); } catch (e) { /* keep it for this visit */ }
  }

  /* ---------- drawing ---------- */

  var colors = {};
  function readColors() {
    var css = getComputedStyle(document.documentElement);
    ['board', 'grid', 'head', 'neck', 'tail', 'food', 'shine', 'reach'].forEach(function (k) {
      colors[k] = css.getPropertyValue('--' + k).trim();
    });
    panes.forEach(function (p) { p.dirty = true; });
  }

  function hex(c) {
    var n = parseInt(c.slice(1), 16);
    return [n >> 16, (n >> 8) & 255, n & 255];
  }

  function draw(p) {
    var cv = p.canvas, dpr = window.devicePixelRatio || 1;
    var px = Math.round(cv.clientWidth * dpr);
    if (!px) return;
    if (cv.width !== px) { cv.width = px; cv.height = px; }
    var ctx = cv.getContext('2d'), s = px / E.N, g = p.game, i, c;
    var cx = function (cell) { return (cell % E.N + 0.5) * s; };
    var cy = function (cell) { return (Math.floor(cell / E.N) + 0.5) * s; };
    ctx.fillStyle = colors.board;
    ctx.fillRect(0, 0, px, px);

    if (state.overlay && state.mode !== 'play' && !p.over) {
      var dist = E.reachable(g);
      // one path, one fill: separate squares would overlap and draw a grid of darker seams
      ctx.fillStyle = colors.reach;
      ctx.beginPath();
      for (c = 0; c < E.CELLS; c++) {
        if (dist[c] >= 0) ctx.rect(cx(c) - s / 2, cy(c) - s / 2, s, s);
      }
      ctx.fill();
    }
    var line = Math.max(1, Math.round(px / 620));
    ctx.fillStyle = colors.grid;
    for (i = 0; i <= E.N; i++) {
      var at = Math.min(px - line, Math.round(i * s));
      ctx.fillRect(at, 0, line, px);
      ctx.fillRect(0, at, px, line);
    }
    var block = function (cell, size, radius) {
      ctx.beginPath();
      ctx.roundRect(cx(cell) - size / 2, cy(cell) - size / 2, size, size, radius);
      ctx.fill();
    };

    if (g.food >= 0) {
      ctx.fillStyle = colors.food;
      block(g.food, s * 0.84, s * 0.16);
      ctx.fillStyle = colors.shine;
      ctx.beginPath(); ctx.arc(cx(g.food) - s * 0.17, cy(g.food) - s * 0.17, s * 0.09, 0, 7); ctx.fill();
    }

    // Blocks that darken towards the tail. A short link joins each block to the next
    // one, so the path can still be followed when the snake lies next to itself.
    var cells = E.snake(g), L = cells.length, neck = hex(colors.neck), tail = hex(colors.tail);
    for (i = L - 1; i > 0; i--) {
      var t = i / Math.max(1, L - 1), c0 = cells[i], c1 = cells[i - 1];
      var shade = function (k) { return 'rgb(' + neck.map(function (v, j) { return Math.round(k * (v + (tail[j] - v) * t)); }).join(',') + ')'; };
      ctx.fillStyle = shade(0.62);
      var w = s * 0.46, mx = (cx(c0) + cx(c1)) / 2, my = (cy(c0) + cy(c1)) / 2;
      ctx.fillRect(mx - w / 2, my - w / 2, w, w);
      ctx.fillStyle = shade(1);
      block(c0, s * 0.86, s * 0.14);
    }

    var h = cells[0], fx = E.DC[g.dir], fy = E.DR[g.dir], x = cx(h), y = cy(h);
    // after a crash the direction has turned but the head has not moved
    if (g.done === E.DIED && L > 1) { fx = x === cx(cells[1]) ? 0 : Math.sign(x - cx(cells[1])); fy = y === cy(cells[1]) ? 0 : Math.sign(y - cy(cells[1])); }
    ctx.fillStyle = colors.head;
    block(h, s * 0.9, s * 0.18);
    [-1, 1].forEach(function (side) {
      var ex = x + fx * s * 0.2 - fy * side * s * 0.2, ey = y + fy * s * 0.2 + fx * side * s * 0.2;
      ctx.fillStyle = '#fff';
      ctx.beginPath(); ctx.arc(ex, ey, s * 0.13, 0, 7); ctx.fill();
      ctx.fillStyle = '#000';
      ctx.beginPath(); ctx.arc(ex + fx * s * 0.03, ey + fy * s * 0.03, s * 0.065, 0, 7); ctx.fill();
    });
  }

  /* ---------- text ---------- */

  function setText(el, text) { if (el.textContent !== text) el.textContent = text; }

  function refresh(now) {
    active().forEach(function (p) {
      var g = p.game, human = state.mode === 'play';
      if (p.dirty) {
        draw(p);
        p.dirty = false;
        setText(p.score, String(g.score));
        p.canvas.setAttribute('aria-label', 'Snake board, score ' + g.score + (p.over ? ', ' + p.over : ''));
        $$('[data-stat="len"]')[p.index].textContent = g.len;
        $$('[data-stat="moves"]')[p.index].textContent = g.T;
        $$('[data-stat="mpf"]')[p.index].textContent = g.score ? (g.T / g.score).toFixed(1) : '-';
        if (p.index === 0) showThinking(p);
      }
      // While a game can still be played its messages go above the board: on top of it
      // they could hide the food.
      var msg = p.over, how = touchy ? 'Swipe' : 'Press an arrow key';
      if (human && p.over) msg = p.over + '. ' + how + ' to go again';
      if (human) setText($('.youlabel'), p.over ? 'Game over' : !p.started ? how + ' to start' : state.running ? 'You' : 'Paused');
      p.banner.hidden = !msg;
      setText(p.banner, msg);
      setText($$('[data-stat="last"]')[p.index], p.last || '-');
    });
    setText($('#best'), String(best));
    var moving = state.running && (state.mode !== 'play' || (panes[0].started && !panes[0].over));
    setText($('#toggle'), moving ? 'Pause' : 'Play');
  }

  function showThinking(p) {
    if (state.mode !== 'watch' || !p.player.net) return;
    if (!p.think && !p.over) p.think = think(p);
    $$('#probs div').forEach(function (row, a) {
      var v = p.think ? p.think.probs[a] : 0;
      $('i', row).style.width = (v * 100).toFixed(1) + '%';
      $('output', row).textContent = p.think ? Math.round(v * 100) + '%' : '-';
    });
  }

  /* ---------- clock ---------- */

  function frame(now) {
    var dt = state.last === null ? 0 : Math.min(100, now - state.last);
    state.last = now;
    var human = state.mode === 'play', list = active();
    if (state.running && (!human || panes[0].started)) {
      var perSec = human ? 1000 / HUMAN_MS : SPEEDS[state.speed];
      state.due += dt * perSec / 1000;
      var start = performance.now();
      while (state.due >= 1 && list.some(function (p) { return !p.over; })) {
        list.forEach(advance);
        state.due -= 1;
        // never freeze the page: drop the backlog on slow devices
        if (performance.now() - start > 12) { state.due = 0; break; }
      }
      if (!human && list.every(function (p) { return p.over; })) {
        state.due = 0;
        if (!state.restartAt) state.restartAt = now + END_PAUSE;
        else if (now >= state.restartAt) restartAll();
      }
    } else {
      state.restartAt = 0;
    }
    refresh(now);
    requestAnimationFrame(frame);
  }

  /* ---------- layout ---------- */

  function fit() {
    var is = function (q) { return window.matchMedia(q).matches; };
    var stacked = is('(max-width: 800px) and (orientation: portrait), (max-width: 560px)');
    var sideways = is('(max-height: 500px) and (orientation: landscape) and (min-width: 561px)');
    var race = state.mode === 'race', width = $('main').clientWidth - 32;
    var tall = function (id) { var h = $(id).offsetHeight; return h ? h + 10 : 0; };
    var room = window.innerHeight - $('#boards').getBoundingClientRect().top - window.scrollY - 52 - 8;
    if (!sideways) room -= tall('#bar') + tall('#dpad');
    else width -= 24 + 250;                                   // the controls sit beside the board
    if (race && stacked) room = (room - 52 - 4) / 2;
    else if (race) width = (width - 20) / 2;
    else if (state.mode === 'watch' && is('(min-width: 1180px)')) width -= 2 * 280; // room for the details
    var size = Math.max(sideways || race && stacked ? 160 : 220, Math.min(width, room, 760));
    app.style.setProperty('--size', Math.floor(size) + 'px');
    panes.forEach(function (p) { p.dirty = true; });
  }

  /* ---------- controls ---------- */

  function setPlayer(p, id) {
    p.player = byId(id);
    p.select.value = p.player.id;
    p.last = '';
    reset(p);
    describe();
  }

  function describe() {
    var net = state.mode === 'watch' && !!panes[0].player.net;
    setText($('#about'), state.mode === 'race' ? 'Both boards move at the same speed. A new race starts when both games are over.'
        : panes[0].player.note);
    $('#thinking').hidden = !net;
  }

  function setMode(mode) {
    state.mode = mode;
    app.setAttribute('data-mode', mode);
    $$('nav button').forEach(function (b) { b.setAttribute('aria-pressed', String(b.dataset.mode === mode)); });
    var human = mode === 'play';
    panes[1].el.hidden = mode !== 'race';
    $('.pick', panes[0].el).hidden = human;
    $('.youlabel').hidden = !human;
    panes.forEach(function (p) { p.last = ''; });
    state.running = human || !reduced;
    restartAll();
    describe();
    fit();
  }

  function toggle() {
    state.due = 0;
    var p = panes[0];
    if (state.mode === 'play' && (p.over || !p.started)) { // the button reads Play: start a game
      if (p.over) reset(p);
      p.started = true;
      state.running = true;
    } else state.running = !state.running;
  }

  function stepOnce() {
    if (state.mode === 'play') return;
    state.running = false;
    if (active().every(function (p) { return p.over; })) restartAll();
    else active().forEach(advance);
  }

  function steer(dir, held) {
    var p = panes[0];
    if (state.mode !== 'play') return;
    if (p.over) {
      // a late or still held key should not skip the result
      if (held || performance.now() - p.overAt < 600) return;
      reset(p);
    }
    var from = p.queue.length ? p.queue[p.queue.length - 1] : p.game.dir;
    var opposite = (dir + 2) % 4 === from;
    if (!p.started) {
      if (opposite) return;
      p.started = true;
      state.due = 1;
    }
    state.running = true;
    if (!opposite && dir !== from && p.queue.length < 3) p.queue.push(dir);
  }

  function setSpeed(i) {
    state.speed = Math.max(0, Math.min(SPEEDS.length - 1, i));
    var text = SPEEDS[state.speed].toLocaleString('en-US') + ' /s';
    $('#speed').value = state.speed;
    $('#speed').setAttribute('aria-valuetext', SPEEDS[state.speed] + ' moves per second');
    $('#speedout').textContent = text;
  }

  panes.forEach(function (p) {
    players.forEach(function (pl) { p.select.add(new Option(pl.name, pl.id)); });
    p.select.addEventListener('change', function () {
      setPlayer(p, p.select.value);
      if (state.mode === 'race') { restartAll(); panes.forEach(function (q) { q.last = ''; }); }
    });
  });
  var you = document.createElement('span');
  you.className = 'youlabel'; you.textContent = 'You';
  $('.panehead', panes[0].el).insertBefore(you, $('.score', panes[0].el));

  $$('nav button').forEach(function (b) { b.addEventListener('click', function () { setMode(b.dataset.mode); }); });
  $('#toggle').addEventListener('click', toggle);
  $('#stepbtn').addEventListener('click', stepOnce);
  $('#restart').addEventListener('click', restartAll);
  $('#more').addEventListener('click', function () {
    var open = $('#details').hidden;
    $('#details').hidden = !open;
    $('#more').setAttribute('aria-expanded', String(open));
  });
  $('#speed').addEventListener('input', function (e) { setSpeed(Number(e.target.value)); });
  $('#overlay').addEventListener('change', function (e) { state.overlay = e.target.checked; panes[0].dirty = true; });

  // pointerdown, not click: a turn should register the moment the finger lands
  $$('#dpad button').forEach(function (b) {
    b.addEventListener('pointerdown', function (e) { e.preventDefault(); steer(Number(b.dataset.dir)); });
    b.addEventListener('click', function (e) { if (e.detail === 0) steer(Number(b.dataset.dir)); });
  });

  var KEYS = { ArrowRight: 0, ArrowDown: 1, ArrowLeft: 2, ArrowUp: 3, d: 0, s: 1, a: 2, w: 3 };
  document.addEventListener('keydown', function (e) {
    if (e.ctrlKey || e.metaKey || e.altKey) return;
    var tag = e.target.tagName, key = e.key.length === 1 ? e.key.toLowerCase() : e.key;
    var field = tag === 'SELECT' || (tag === 'INPUT' && e.target.type === 'range');
    if (field) return; // those controls use arrows and letters themselves
    if (state.mode === 'play' && key in KEYS) { e.preventDefault(); steer(KEYS[key], e.repeat); return; }
    if (key === ' ') {
      if (tag === 'BUTTON' || tag === 'INPUT') return; // the control handles space itself
      e.preventDefault(); toggle();
    } else if (key === '.') stepOnce();
    else if (key === 'r') restartAll();
    else if (key === '+' || key === '=') setSpeed(state.speed + 1);
    else if (key === '-') setSpeed(state.speed - 1);
    else if (key === 'o' && state.mode !== 'play') { $('#overlay').click(); }
    else if (key === 'i' && state.mode !== 'play') { $('#more').click(); }
    else if (key === '1' || key === '2' || key === '3') setMode(['watch', 'race', 'play'][key - 1]);
  });

  // after a mouse or finger press, give the keys back to the page shortcuts
  document.addEventListener('click', function (e) {
    var button = e.target.closest('button');
    if (button && e.detail > 0) button.blur();
  });

  var touch = null;
  var board = panes[0].canvas;
  board.addEventListener('pointerdown', function (e) {
    if (state.mode !== 'play') return;
    touch = { x: e.clientX, y: e.clientY };
    board.setPointerCapture(e.pointerId);
  });
  board.addEventListener('pointermove', function (e) {
    if (!touch) return;
    var dx = e.clientX - touch.x, dy = e.clientY - touch.y;
    if (Math.max(Math.abs(dx), Math.abs(dy)) < 24) return;
    steer(Math.abs(dx) > Math.abs(dy) ? (dx > 0 ? 0 : 2) : (dy > 0 ? 1 : 3));
    touch = { x: e.clientX, y: e.clientY }; // one long drag can turn several times
  });
  ['pointerup', 'pointercancel'].forEach(function (t) { board.addEventListener(t, function () { touch = null; }); });
  // touch-action alone is not honoured everywhere
  board.addEventListener('touchmove', function (e) { if (state.mode === 'play') e.preventDefault(); }, { passive: false });

  document.addEventListener('visibilitychange', function () {
    if (document.hidden && state.mode === 'play' && panes[0].started) state.running = false;
  });

  /* ---------- results chart ---------- */

  function chart() {
    var list = $('#chart');
    var num = function (v) { return typeof v === 'number' && isFinite(v); };
    var pct = function (v) { return Math.max(0, Math.min(100, v / 397 * 100)) + '%'; };
    var el = function (tag, cls, text) {
      var n = document.createElement(tag);
      if (cls) n.className = cls;
      if (text !== undefined) n.textContent = text;
      return n;
    };
    (Array.isArray(window.SNAKE_RESULTS) ? window.SNAKE_RESULTS : []).forEach(function (r) {
      if (!r || !r.name) return;
      var li = el('li'), row = el('div', 'row'), bar = el('div', 'bar');
      row.append(el('span', '', r.name), el('span', '', num(r.mean) ? String(r.mean) : 'not measured yet'));
      bar.setAttribute('aria-hidden', 'true');
      if (num(r.mean)) {
        var fill = el('i');
        fill.style.width = pct(r.mean);
        bar.append(fill);
        if (num(r.lo) && num(r.hi)) {
          var ci = el('b');
          ci.style.left = pct(r.lo);
          ci.style.width = 'calc(' + pct(r.hi) + ' - ' + pct(r.lo) + ')';
          bar.append(ci);
        }
      } else bar.className = 'bar empty';
      var detail = 'Learned: ' + r.learned + '. Help: ' + r.search + '.';
      if (/^New agent/.test(r.name)) li.className = 'new';
      if (num(r.n)) li.title = r.n + ' games' + (num(r.lo) && num(r.hi) ? ', 95% interval ' + r.lo + ' to ' + r.hi : '');
      li.append(row, bar, el('p', 'how', detail));
      list.append(li);
    });
  }

  /* ---------- start ---------- */

  readColors();
  // phone toolbars change the height while scrolling; the boards should not jump then
  var lastW = window.innerWidth, lastH = window.innerHeight;
  window.addEventListener('resize', function () {
    if (window.innerWidth === lastW && Math.abs(window.innerHeight - lastH) < 120) return;
    lastW = window.innerWidth; lastH = window.innerHeight;
    fit();
  });
  setSpeed(state.speed);
  chart();
  setPlayer(panes[0], players[0].id);
  setPlayer(panes[1], 'solver');
  setMode('watch');
  requestAnimationFrame(frame);
})();
