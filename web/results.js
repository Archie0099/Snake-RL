// The only place benchmark numbers live. The page draws its chart from this list.
// mean score, 95% interval (lo, hi) and number of games. Same numbers as the README.
window.SNAKE_RESULTS = [
  { name: 'DQN network alone', learned: 'every move', search: 'none', mean: 5.5, lo: 4.7, hi: 6.2, n: 100 },
  { name: 'DQN with its search', learned: 'only breaks ties', search: 'hand-written flood fill and path search', mean: 88.8, lo: 83.3, hi: 94.3, n: 30 },
  { name: 'AlphaZero network alone', learned: 'every move', search: 'none', mean: 21.0, lo: 18.0, hi: 24.0, n: 100 },
  { name: 'AlphaZero with tree search', learned: 'move priors and position value', search: '64 search steps per move', mean: 42.4, lo: 36.7, hi: 48.2, n: 18 },
  { name: 'New agent before training', learned: 'nothing', search: 'hand-written sensors', mean: 0.8, lo: 0.6, hi: 1.0, n: 200 },
  { name: 'New agent, map sensors hidden', learned: 'every move', search: 'a few simple facts', mean: 90.6, lo: 87.4, hi: 93.9, n: 200 },
  { name: 'New agent', learned: 'every move', search: 'hand-written sensors, no search', mean: 391.5, lo: 388.4, hi: 394.6, n: 500 },
  { name: 'New agent with look-ahead', learned: 'every move', search: 'hand-written sensors, and it checks its own plans', mean: 396.8, lo: 396.7, hi: 396.9, n: 260 },
  { name: 'Perfect solver', learned: 'nothing', search: 'everything is hand-written', mean: 397.0, lo: 397.0, hi: 397.0, n: 1000 }
];
