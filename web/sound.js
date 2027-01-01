/* Small synthesised sounds, so there are no audio files to load. Off until switched on. */
(function (root) {
  'use strict';
  var ctx = null, on = false, lastBite = 0;

  function tone(freq, at, length, type, volume, slideTo) {
    var t = ctx.currentTime + at, o = ctx.createOscillator(), g = ctx.createGain();
    o.type = type;
    o.frequency.setValueAtTime(freq, t);
    if (slideTo) o.frequency.exponentialRampToValueAtTime(slideTo, t + length);
    g.gain.setValueAtTime(volume, t);
    g.gain.exponentialRampToValueAtTime(0.001, t + length);
    o.connect(g); g.connect(ctx.destination);
    o.start(t); o.stop(t + length);
  }

  var sounds = {
    bite: function (score) { // climbs a little as the snake grows
      var now = performance.now();
      if (now - lastBite < 70) return; // at high speed the bites would become one long buzz
      lastBite = now;
      var f = 420 + 420 * (score || 0) / 397;
      tone(f, 0, 0.07, 'triangle', 0.18); tone(f * 1.5, 0.05, 0.09, 'triangle', 0.14);
    },
    crash: function () { tone(220, 0, 0.35, 'sawtooth', 0.12, 55); },
    ready: function () { [660, 880].forEach(function (f, i) { tone(f, i * 0.09, 0.16, 'square', 0.05); }); },
    win: function () { [523, 659, 784, 1047, 784, 1047, 1319].forEach(function (f, i) { tone(f, i * 0.12, 0.3, 'triangle', 0.16); }); }
  };

  root.SnakeSound = {
    play: function (name, value) { if (on && ctx) sounds[name](value); },
    toggle: function () {
      var Audio = root.AudioContext || root.webkitAudioContext;
      if (!Audio) return false;
      if (!ctx) ctx = new Audio(); // browsers only allow this after a click
      ctx.resume();
      on = !on;
      if (on) sounds.ready();
      return on;
    }
  };
})(window);
