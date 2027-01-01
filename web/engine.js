/* Rules, sensors, network and solver: a port of snake_fast/engine.py, net.py and solver.py.
 * Python is the source of truth; tests/test_web.py compares the two, so change both together.
 * All sensor code lives in this file only. */
(function (root) {
  'use strict';

  var N = 20, CELLS = 400, FREE = -100000, N_SCALAR = 22;
  var ALIVE = 0, DIED = 1, STARVED = 2, WON = 3;
  // clockwise: right, down, left, up
  var DR = [0, 1, 0, -1], DC = [1, 0, -1, 0];
  var TURN = [0, 1, 3]; // action (straight, right, left) -> change of direction
  var NBR = new Int32Array(CELLS * 4).fill(-1);
  for (var c0 = 0; c0 < CELLS; c0++) {
    for (var d0 = 0; d0 < 4; d0++) {
      var r0 = Math.floor(c0 / N) + DR[d0], k0 = c0 % N + DC[d0];
      if (r0 >= 0 && r0 < N && k0 >= 0 && k0 < N) NBR[c0 * 4 + d0] = r0 * N + k0;
    }
  }

  function wrap(i) { return ((i % CELLS) + CELLS) % CELLS; }

  function placeFood(g, rand) {
    if (g.len >= CELLS) { g.food = -1; return; }
    var k = Math.floor((rand || Math.random)() * (CELLS - g.len));
    for (var c = 0; c < CELLS; c++) {
      if (g.stamp[c] + g.len - g.T <= 0) {
        if (k === 0) { g.food = c; return; }
        k--;
      }
    }
  }

  function emptyGame() {
    return {
      stamp: new Int32Array(CELLS).fill(FREE), body: new Int32Array(CELLS),
      T: 0, len: 0, dir: 0, food: -1, since: 0, hp: 0, score: 0, done: ALIVE
    };
  }

  function newGame(rand, firstFood) {
    var g = emptyGame(), head = (N / 2) * N + N / 2;
    for (var i = 0; i < 3; i++) {
      g.stamp[head - i] = -i;
      g.body[2 - i] = head - i;
    }
    g.len = 3; g.hp = 2;
    if (firstFood >= 0) g.food = firstFood; else placeFood(g, rand);
    return g;
  }

  /* A game in a given position, cells head first. Used by the tests. */
  function fromCells(cells, dir, food, since) {
    var g = emptyGame(), L = cells.length;
    for (var i = 0; i < L; i++) {
      g.stamp[cells[i]] = -i;
      g.body[L - 1 - i] = cells[i];
    }
    g.len = L; g.hp = L - 1; g.dir = dir; g.food = food; g.since = since || 0;
    return g;
  }

  /* Cell the head would move to for an action, or -1 for the wall. */
  function target(g, action) {
    return NBR[g.body[g.hp] * 4 + (g.dir + TURN[action]) % 4];
  }

  /* One move. Returns 1 when food was eaten. newFood >= 0 forces the next food. */
  function step(g, action, newFood, rand) {
    var nc = target(g, action);
    g.dir = (g.dir + TURN[action]) % 4;
    g.since++;
    if (nc < 0 || g.stamp[nc] + g.len - g.T > 1) { g.done = DIED; return 0; }
    if (g.since > 100 * g.len) { g.done = STARVED; return 0; }
    g.T++;
    g.hp = (g.hp + 1) % CELLS;
    g.body[g.hp] = nc;
    g.stamp[nc] = g.T;
    if (nc !== g.food) return 0;
    g.len++; g.score++; g.since = 0;
    if (newFood >= 0) g.food = newFood; else placeFood(g, rand);
    if (g.food < 0) g.done = WON;
    return 1;
  }

  /* Cells head first. */
  function snake(g) {
    var out = new Array(g.len);
    for (var k = 0; k < g.len; k++) out[k] = g.body[wrap(g.hp - k)];
    return out;
  }

  var dist = new Int32Array(CELLS), queue = new Int32Array(CELLS);

  /* Breadth-first search from a cell. timed lets it enter a body cell once the tail has passed. */
  function reach(stamp, off, start, food, tail, timed) {
    dist.fill(-1);
    dist[start] = 0;
    queue[0] = start;
    var lo = 0, hi = 1, dFood = -1, dTail = -1, entered = 0;
    while (lo < hi) {
      var c = queue[lo++], k = dist[c] + 1;
      for (var d = 0; d < 4; d++) {
        var n = NBR[c * 4 + d];
        if (n < 0 || dist[n] >= 0) continue;
        var vac = stamp[n] + off;
        if (n === tail && dTail < 0) dTail = k;
        if (vac > (timed ? k : 0)) continue;
        if (vac > 0) entered++;
        dist[n] = k;
        if (n === food) dFood = k;
        queue[hi++] = n;
      }
    }
    return { count: hi, food: dFood, tail: dTail, entered: entered };
  }

  /* Distance to every cell the head can get to from here (-1 = cannot), as a copy. */
  function reachable(g) {
    reach(g.stamp, g.len - g.T, g.body[g.hp], -1, -1, true);
    return dist.slice();
  }

  /* What the board looks like after each of the three moves. Sensors only: nothing ranks moves. */
  function features(g, win) {
    var nFeat = N_SCALAR + win * win;
    var x = new Float32Array(3 * nFeat), legal = [false, false, false];
    var stamp = g.stamp, head = g.body[g.hp], L0 = g.len, t0 = g.T, food = g.food;
    var fr = Math.floor(food / N), fc = ((food % N) + N) % N;
    var d0 = Math.abs(Math.floor(head / N) - fr) + Math.abs(head % N - fc);

    for (var a = 0; a < 3; a++) {
      var base = a * nFeat;
      var dr = (g.dir + TURN[a]) % 4, nc = NBR[head * 4 + dr];
      legal[a] = nc >= 0 && stamp[nc] + L0 - t0 <= 1;
      if (!legal[a]) continue;
      var eat = nc === food, L = L0 + (eat ? 1 : 0), t1 = t0 + 1, old = stamp[nc];
      stamp[nc] = t1; // try the move, undone below
      var off = L - t1;
      var tail = L0 === 1 ? nc : g.body[wrap(g.hp - L0 + 1 + (eat ? 0 : 1))];
      var goal = eat ? -1 : food, free = CELLS - L;

      var s1 = reach(stamp, off, nc, goal, tail, true);
      var s2 = reach(stamp, off, nc, goal, tail, false);
      // dist now marks the pocket the head is in, ignoring that the tail moves
      var lone = 0, edges = 0, split = 0, c, d, n;
      for (c = 0; c < CELLS; c++) {
        if (stamp[c] + off > 0) continue;
        var nfree = 0;
        for (d = 0; d < 4; d++) {
          n = NBR[c * 4 + d];
          if (n >= 0 && (stamp[n] + off <= 0 || n === nc)) nfree++;
        }
        edges += 4 - nfree;
        if (nfree <= 1) lone++;
        if (dist[c] < 0) split++;
      }
      var exits = 0;
      for (d = 0; d < 4; d++) {
        n = NBR[nc * 4 + d];
        if (n >= 0 && stamp[n] + off <= 1) exits++;
      }

      var values = [
        1, a === 0, a === 1, eat,
        L / CELLS,
        Math.min(1, (g.since + 1) / (100 * L0)),
        Math.abs(Math.floor(nc / N) - fr) + Math.abs(nc % N - fc) < d0,
        s1.food >= 0,
        s1.food > 0 ? 1 / s1.food : 0,
        s1.food >= 0 ? s1.food / 40 : 2,
        s2.food >= 0,
        s1.tail >= 0,
        s2.tail >= 0,
        s2.tail >= 0 ? s2.tail / 40 : 2,
        (s1.count - 1) / CELLS,
        (s2.count - 1) / Math.max(free, 1),
        s2.count - 1 >= L,
        s1.entered / L,
        Math.min(1, lone / 8),
        free ? edges / (2 * free) : 0,
        split / Math.max(free, 1),
        exits / 3
      ];
      for (var j = 0; j < N_SCALAR; j++) x[base + j] = Number(values[j]);

      // window around the new head, facing the way it moves: how long until each cell is empty
      var r = Math.floor(nc / N), col = nc % N, h = Math.floor(win / 2), i = base + N_SCALAR;
      for (var ahead = h; ahead >= -h; ahead--) {
        for (var side = -h; side <= h; side++) {
          var rr = r + ahead * DR[dr] + side * DR[(dr + 1) % 4];
          var cc = col + ahead * DC[dr] + side * DC[(dr + 1) % 4];
          if (rr >= 0 && rr < N && cc >= 0 && cc < N) {
            var v = stamp[rr * N + cc] + off;
            if (v > 0) x[i] = 0.3 + 0.7 * v / L;
          } else x[i] = 1;
          i++;
        }
      }
      stamp[nc] = old;
    }
    return { x: x, legal: legal };
  }

  function decode(text) {
    var bin = typeof atob === 'function' ? atob(text) : Buffer.from(text, 'base64').toString('binary');
    var view = new DataView(new ArrayBuffer(bin.length));
    for (var i = 0; i < bin.length; i++) view.setUint8(i, bin.charCodeAt(i));
    var out = new Float32Array(bin.length / 4);
    for (var j = 0; j < out.length; j++) out[j] = view.getFloat32(j * 4, true);
    return out;
  }

  function loadWeights(data) {
    var w = { win: data.win, nFeat: data.nFeat };
    ['w1', 'b1', 'w2', 'b2', 'w3', 'b3'].forEach(function (k) { w[k] = decode(data[k]); });
    if (w.w1.length !== w.nFeat * w.b1.length || w.w2.length !== w.b1.length * w.b2.length ||
        w.w3.length !== w.b2.length || w.b3.length !== 1) throw new Error('weights have the wrong shape');
    return w;
  }

  /* The control: the same shapes filled with random numbers (seeded, so it is repeatable). */
  function randomWeights(like, seed) {
    var rand = seeded(seed || 1);
    var w = { win: like.win, nFeat: like.nFeat };
    var inputs = { w1: like.nFeat, w2: like.b1.length, w3: like.b2.length };
    ['w1', 'w2', 'w3'].forEach(function (k) {
      var scale = Math.sqrt(6 / inputs[k]);
      w[k] = like[k].map(function () { return (rand() * 2 - 1) * scale; });
    });
    ['b1', 'b2', 'b3'].forEach(function (k) { w[k] = new Float32Array(like[k].length); });
    return w;
  }

  function seeded(a) {
    return function () {
      a = (a + 0x6D2B79F5) | 0;
      var t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  function layer(W, B, input, offset, nIn) {
    var out = new Float32Array(B.length);
    for (var i = 0; i < B.length; i++) {
      var s = B[i], row = i * nIn;
      for (var j = 0; j < nIn; j++) s += W[row + j] * input[offset + j];
      out[i] = s;
    }
    return out;
  }

  function relu(v) {
    for (var i = 0; i < v.length; i++) if (v[i] < 0) v[i] = 0;
    return v;
  }

  /* One score per move from the same small network; illegal moves get -1e9. */
  function scoreMoves(x, legal, w) {
    return [0, 1, 2].map(function (a) {
      if (!legal[a]) return -1e9;
      var h1 = relu(layer(w.w1, w.b1, x, a * w.nFeat, w.nFeat));
      var h2 = relu(layer(w.w2, w.b2, h1, 0, h1.length));
      return layer(w.w3, w.b3, h2, 0, h2.length)[0];
    });
  }

  /* Play each move as often as the policy says. Always taking the top move can send
     the snake round the same circle until it starves. u is a random number in [0, 1). */
  function pick(probs, u) {
    if (u < probs[0]) return 0;
    return u < probs[0] + probs[1] || !probs[2] ? 1 : 2;
  }

  /* Softmax over the legal moves. */
  function probabilities(scores, legal) {
    var any = legal[0] || legal[1] || legal[2];
    if (!any) return [0, 0, 0];
    var top = Math.max.apply(null, scores);
    var e = scores.map(function (s, a) { return legal[a] ? Math.exp(s - top) : 0; });
    var sum = e[0] + e[1] + e[2];
    return e.map(function (v) { return v / sum; });
  }

  /* The perfect player: one closed loop through all cells, with safe shortcuts. */
  var ORDER = (function () {
    var cells = [], r, c;
    for (c = 0; c < N; c++) cells.push(c);
    for (r = 1; r < N; r++) {
      if (r % 2) for (c = N - 1; c > 0; c--) cells.push(r * N + c);
      else for (c = 1; c < N; c++) cells.push(r * N + c);
    }
    for (r = N - 1; r > 0; r--) cells.push(r * N);
    var order = new Int32Array(CELLS);
    cells.forEach(function (cell, i) { order[cell] = i; });
    return order;
  })();

  function solverMove(g) {
    var head = g.body[g.hp], tail = g.body[wrap(g.hp - g.len + 1)];
    var toTail = wrap(ORDER[tail] - ORDER[head]), toFood = wrap(ORDER[g.food] - ORDER[head]);
    var best = 0, move = 0;
    for (var a = 0; a < 3; a++) {
      var n = target(g, a);
      if (n < 0) continue;
      var jump = wrap(ORDER[n] - ORDER[head]);
      if (jump > best && jump <= toFood && (jump === 1 || jump < toTail)) { best = jump; move = a; }
    }
    return move;
  }

  var api = {
    N: N, CELLS: CELLS, ALIVE: ALIVE, DIED: DIED, STARVED: STARVED, WON: WON,
    DR: DR, DC: DC, TURN: TURN,
    newGame: newGame, fromCells: fromCells, step: step, snake: snake, target: target,
    features: features, reachable: reachable, scoreMoves: scoreMoves, pick: pick,
    probabilities: probabilities, solverMove: solverMove,
    loadWeights: loadWeights, randomWeights: randomWeights
  };
  root.SnakeEngine = api;
  if (typeof module !== 'undefined') module.exports = api;
})(typeof window !== 'undefined' ? window : globalThis);
