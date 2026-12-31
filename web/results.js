// The only place benchmark numbers live. The page draws its chart from this list.
// PLACEHOLDERS: mean, lo, hi (95% interval) and n are null until real measurements are filled in.
window.SNAKE_RESULTS = [
  { name: 'DQN with search', learned: 'picks among moves the search allows', search: 'flood fill and path search', mean: null, lo: null, hi: null, n: null },
  { name: 'DQN network alone', learned: 'every move', search: 'none', mean: null, lo: null, hi: null, n: null },
  { name: 'AlphaZero network alone', learned: 'every move', search: 'none', mean: null, lo: null, hi: null, n: null },
  { name: 'AlphaZero with tree search', learned: 'move priors and position value', search: 'Monte-Carlo tree search', mean: null, lo: null, hi: null, n: null },
  { name: 'New small agent', learned: 'every move, from hand-written sensors', search: 'none', mean: null, lo: null, hi: null, n: null },
  { name: 'Perfect solver', learned: 'nothing', search: 'a fixed loop with shortcuts', mean: null, lo: null, hi: null, n: null }
];
