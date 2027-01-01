/* Page logic. Game rules and the agent are in engine.js. */
(function () {
  'use strict';
  var E = window.SnakeEngine;
  var $ = function (s, el) { return (el || document).querySelector(s); };
  var $$ = function (s, el) { return Array.prototype.slice.call((el || document).querySelectorAll(s)); };

  var SPEEDS = [2, 5, 10, 20, 40, 100, 300, 1000, 3000, 10000]; // moves per second
  var HUMAN_MS = 140, END_PAUSE = 1800;
  var Draw = window.SnakeDraw, Sound = window.SnakeSound;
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
  var state = { mode: 'watch', running: !reduced, speed: 3, heat: false, due: 0, last: null, restartAt: 0 };

  var panes = $$('.pane').map(function (el, i) {
    return {
      el: el, canvas: $('canvas', el), select: $('select', el), banner: $('.banner', el),
      score: $('.score b', el), player: null, game: null, meals: 0, move: 0, think: null,
      over: '', last: '', index: i, dirty: true
    };
  });

  /* ---------- one game ---------- */

  /* Is a person playing in this mode, and on this board? */
  function hands() { return state.mode === 'play' || state.mode === 'versus'; }
  function isYou(p) { return hands() && p.index === 0; }

  /* The recorded game on this board, if any. People always get fresh food. */
  function recording(p) {
    return !isYou(p) && p.player && p.player.replay || null;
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
    if (isYou(p)) {
      var want = p.queue.shift();
      var rel = want === undefined ? 0 : (want - g.dir + 4) % 4;
      action = rel === 1 ? 1 : rel === 3 ? 2 : 0;
      g.since = 0; // no hunger limit for people
    } else {
      action = chooseMove(p);
    }
    var cell = E.target(g, action);
    var next = rec && p.meals + 1 < rec.foods.length ? rec.foods[p.meals + 1] : -1;
    var ate = E.step(g, action, next);
    p.meals += ate;
    if (ate && p.index === 0) Sound.play('bite', g.score);
    p.move++;
    p.think = null;
    p.dirty = true;
    if (g.done === E.WON) finish(p, 'Filled the board');
    else if (g.done === E.STARVED) finish(p, 'Starved: too long without food');
    else if (g.done === E.DIED) finish(p, cell < 0 ? 'Hit the wall' : 'Hit its own body');
    else if (rec && p.move >= rec.moves.length) finish(p, 'Recording ends here');
  }

  function finish(p, why) {
    var human = isYou(p);
    if (human) why = why.replace('its own', 'your own');
    p.over = p.game.done === E.WON ? 'Filled the whole board!' : why + ' at ' + p.game.score;
    if (p.index === 0 || p.game.done === E.WON) Sound.play(p.game.done === E.WON ? 'win' : 'crash');
    p.last = p.over;
    p.overAt = performance.now();
    if (!human) return;
    saveBest(p.game.score);
    if (state.mode !== 'versus') return;
    var you = p.game.score, ai = panes[1].game.score; // the round ends when you crash
    p.over = you > ai ? 'You beat the AI, ' + you + ' to ' + ai : you === ai ? 'A draw, ' + you + ' each' : 'The AI wins, ' + ai + ' to ' + you;
    if (you > ai) { Sound.play('win'); if (!reduced) Draw.confetti(p); }
  }

  function restartAll() {
    active().forEach(reset);
    state.restartAt = 0; state.due = 0;
    if (hands()) state.running = true;
    passed = -1;
  }

  function active() { return state.mode === 'race' || state.mode === 'versus' ? panes : [panes[0]]; }

  /* ---------- best score ---------- */

  var best = 0;
  try { best = Number(localStorage.getItem('snake-best')) || 0; } catch (e) { /* storage can be blocked */ }
  function saveBest(score) {
    if (score <= best) return;
    best = score;
    try { localStorage.setItem('snake-best', String(best)); } catch (e) { /* keep it for this visit */ }
  }

  /* ---------- drawing ---------- */

  function draw(p) {
    var perSec = hands() ? 1000 / HUMAN_MS : SPEEDS[state.speed];
    var still = !state.running || (hands() && !panes[0].started) || (hands() && panes[0].over) || perSec > 60;
    Draw.draw(p, { heat: state.heat, calm: reduced, glide: still ? 1 : Math.min(1, state.due) });
  }

  /* ---------- score ladder ---------- */

  // the old agents' average scores, as rungs to climb past
  var rungs = [['AlphaZero with tree search', 'Old AlphaZero'], ['DQN with its search', 'Old DQN'], ['New agent', 'New agent']]
    .map(function (n) {
      var row = (Array.isArray(window.SNAKE_RESULTS) ? window.SNAKE_RESULTS : []).filter(function (r) { return r && r.name === n[0] && r.mean > 0; })[0];
      return row && { name: n[1], at: row.mean };
    }).filter(Boolean).concat({ name: 'Full board', at: 397 });
  var passed = -1;
  rungs.forEach(function (r) {
    r.el = document.createElement('li');
    r.el.style.setProperty('--at', r.at / 397);
    r.el.innerHTML = '<span></span><b></b>';
    r.el.firstChild.textContent = r.name; r.el.lastChild.textContent = Math.round(r.at);
    $('#rungs').append(r.el);
  });

  function climb() {
    var score = panes[0].game.score, two = active().length > 1, done = rungs.filter(function (r) { return score >= r.at; }).length;
    $('#track').style.setProperty('--a', score / 397);
    $('#track').style.setProperty('--b', two ? panes[1].game.score / 397 : 0);
    $('#markb').hidden = !two;
    if (done === passed) return;
    rungs.forEach(function (r, i) { r.el.classList.toggle('passed', i < done); r.el.classList.toggle('next', i === done); });
    if (passed >= 0 && done > passed) { Sound.play('rung'); state.cheer = { text: 'Passed ' + rungs[done - 1].name + '!', until: performance.now() + 2200 }; }
    passed = done;
    setText($('#goal'), rungs[done] ? 'Next: ' + rungs[done].name + ', ' + Math.round(rungs[done].at) : 'Nothing left to beat');
  }

  /* ---------- text ---------- */

  function setText(el, text) { if (el.textContent !== text) el.textContent = text; }

  function refresh(now) {
    active().forEach(function (p) {
      var g = p.game, human = isYou(p);
      draw(p); // every frame: the snake glides between moves
      if (p.dirty) {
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
      if (!human && hands() && !p.over && panes[0].over) msg = '';
      if (human) setText($('.youlabel'), p.over ? 'Game over' : !p.started ? how + ' to start' : !state.running ? 'Paused' : state.cheer && state.cheer.until > now ? state.cheer.text : 'You');
      p.banner.hidden = !msg;
      setText(p.banner, msg);
      setText($$('[data-stat="last"]')[p.index], p.last || '-');
    });
    climb();
    setText($('#best'), String(best));
    var moving = state.running && (!hands() || (panes[0].started && !panes[0].over));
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
    var human = hands(), list = active();
    if (state.running && (!human || panes[0].started)) {
      var perSec = human ? 1000 / HUMAN_MS : SPEEDS[state.speed];
      state.due += dt * perSec / 1000;
      var start = performance.now();
      while (state.due >= 1 && (human ? !panes[0].over : list.some(function (p) { return !p.over; }))) {
        list.forEach(advance);
        state.due -= 1;
        // never freeze the page: drop the backlog on slow devices
        if (performance.now() - start > 12) { state.due = 0; break; }
      }
      if (!human && list.every(function (p) { return p.over; })) {
        state.due = 0;
        if (!state.restartAt) state.restartAt = now + (list.some(function (p) { return p.game.done === E.WON; }) ? 6000 : END_PAUSE); // time to enjoy a full board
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
    var two = active().length > 1, versus = state.mode === 'versus', main = $('main');
    var wide = is('(min-width: 1100px)') && !sideways, width = main.clientWidth - 32;
    var tall = function (id) { var h = $(id).offsetHeight; return h ? h + 10 : 0; };
    var room = window.innerHeight - $('#boards').getBoundingClientRect().top - window.scrollY - panes[0].el.firstElementChild.offsetHeight - 24;
    if (sideways) width -= 24 + 250;                          // the controls sit beside the board
    else room -= tall('#bar') + tall('#dpad') + (wide ? 0 : tall('#ladder'));
    if (wide) width -= 2 * (180 + 28);                        // modes on the left, ladder on the right
    if (versus && stacked) room -= 88;                        // the AI gets a small board of its own
    else if (two && stacked) room = (room - panes[1].el.firstElementChild.offsetHeight - 14) / 2;
    else if (two) width = (width - 24) / 2;
    var size = Math.max(sideways || two ? 150 : 220, Math.min(width, room, 760));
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
    var human = hands();
    panes[1].el.hidden = active().length < 2;
    if (mode === 'versus') setPlayer(panes[1], 'learned');
    if (mode === 'race') setPlayer(panes[1], replays.some(function (r) { return r.id === 'alphazero'; }) ? 'replay:alphazero' : 'solver');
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
    if (hands() && (p.over || !p.started)) { // the button reads Play: start a game
      if (p.over) restartAll();
      p.started = true;
      state.running = true;
    } else state.running = !state.running;
  }

  function stepOnce() {
    if (hands()) return;
    state.running = false;
    if (active().every(function (p) { return p.over; })) restartAll();
    else active().forEach(advance);
  }

  function steer(dir, held) {
    var p = panes[0];
    if (!hands()) return;
    if (p.over) {
      // a late or still held key should not skip the result
      if (held || performance.now() - p.overAt < 600) return;
      restartAll();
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
  $('#heat').addEventListener('click', function () {
    state.heat = !state.heat;
    $('#heat').setAttribute('aria-pressed', String(state.heat));
    $('#legend').hidden = !state.heat;
  });
  $('#sound').addEventListener('click', function () {
    var on = Sound.toggle();
    $('#sound').setAttribute('aria-pressed', String(on));
    setText($('#sound span'), on ? 'Sound on' : 'Sound off');
  });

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
    if (hands() && key in KEYS) { e.preventDefault(); steer(KEYS[key], e.repeat); return; }
    if (key === ' ') {
      if (tag === 'BUTTON' || tag === 'INPUT') return; // the control handles space itself
      e.preventDefault(); toggle();
    } else if (key === '.') stepOnce();
    else if (key === 'r') restartAll();
    else if (key === '+' || key === '=') setSpeed(state.speed + 1);
    else if (key === '-') setSpeed(state.speed - 1);
    else if (key === 'h') $('#heat').click();
    else if (key === 'm') $('#sound').click();
    else if (key === 'i' && !hands()) $('#more').click();
    else if (/^[1-4]$/.test(key)) setMode(['watch', 'versus', 'race', 'play'][key - 1]);
  });

  // after a mouse or finger press, give the keys back to the page shortcuts
  document.addEventListener('click', function (e) {
    var button = e.target.closest('button');
    if (button && e.detail > 0) button.blur();
  });

  var touch = null;
  var board = panes[0].canvas;
  board.addEventListener('pointerdown', function (e) {
    if (!hands()) return;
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
  board.addEventListener('touchmove', function (e) { if (hands()) e.preventDefault(); }, { passive: false });

  document.addEventListener('visibilitychange', function () {
    if (document.hidden && hands() && panes[0].started) state.running = false;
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
