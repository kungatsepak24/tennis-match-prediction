// Rebuilds a knockout draw from its results: from the final back to round 1, each match is fed by the two matches its players won.
// rows: [date, winner, loser, score, round, winner's seed, loser's seed, 0 finished | 1 retired | 2 walkover]
window.Draw = (() => {
  const CHAIN = ["Round 1", "Round 2", "Round 3", "Round 4", "Quarterfinal", "Semifinal", "Final"];
  function build(rows) {
    const isF = r => r[4] === "Final" || r[4] === "Gold Medal Match", F = rows.findLast(isF);
    const rounds = CHAIN.filter(k => k === "Final" || rows.some(r => r[4] === k)), at = Object.fromEntries(rounds.map(k => [k, rows.filter(r => r[4] === k)]));
    const used = new Set([F]), node = (r, c) => {
      const sides = [[r[1], r[5]], [r[2], r[6]]].map(([id, seed]) => { let f = null; if (c) { f = at[rounds[c - 1]].find(x => x[1] === id && !used.has(x)); if (f) used.add(f); } return { id, seed: +seed || null, from: f ? node(f, c - 1) : null }; });
      const best = Math.min(...sides.map(s => Math.min(s.seed ?? 99, s.from?.best ?? 99)));
      return { r, sides, best };
    };
    const root = node(F, rounds.length - 1), cols = rounds.map((k, c) => ({ round: k, slots: Array(2 ** (rounds.length - 1 - c)).fill(null) }));
    // seed 1 opens a draw and seed 2 closes it, so stronger halves go to the outside; the true order isn't in the data
    const place = (n, c, i, low) => { const s = n.sides, b = s.map(x => Math.min(x.seed ?? 99, x.from?.best ?? 99)); if (b[0] !== b[1] && (b[0] > b[1]) !== low) s.reverse();
      cols[c].slots[i] = n; s.forEach((x, k) => x.from && place(x.from, c - 1, i * 2 + k, c === rounds.length - 1 ? k === 1 : low)); };
    place(root, rounds.length - 1, 0, false);
    return { cols, rest: rows.filter(r => !used.has(r)) };
  }
  return { build };
})();
