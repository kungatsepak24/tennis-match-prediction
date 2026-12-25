// Match predictor, browser side. Rebuilds the same pre-match features as predict_model.py
// from data/predict.json and applies the logistic model. Works in the browser (window.PredictCore)
// and in node (module.exports) so it can be checked against the Python reference cases.
(function (root) {
  const DAYMS = 864e5;
  const days = (a, b) => (Date.parse(a) - Date.parse(b)) / DAYMS;   // ISO dates -> a - b in days
  const shrunk = (w, n, k = 5, prior = 0.5) => (w + k * prior) / (n + k);
  const sum = xs => xs.reduce((s, x) => s + x, 0);

  function stateVec(D, pl, date, surface) {
    const avg = D.model.tour_avg, SP = D.shrink_pts;
    const res = pl.results, last10 = res.slice(-10);
    const recent = (pl.surf[surface] || []).filter(([d]) => days(date, d) <= 365);
    const sv = pl.stats;
    const gaps = pl.dates.map(d => days(date, d));
    const rest = pl.last ? Math.max(0, Math.min(days(date, pl.last), 120)) : 120;
    return {
      form10: shrunk(sum(last10), last10.length),
      form20: shrunk(sum(res), res.length),
      form_resid: sum(pl.resid),
      surf_wr: shrunk(sum(recent.map(r => r[1])), recent.length, 8),
      srv: (sv[1] + SP * avg.srv) / (sv[0] + SP),
      ret: (sv[3] + SP * avg.ret) / (sv[2] + SP),
      bps: (sv[5] + 30 * avg.bps) / (sv[4] + 30),
      m7: gaps.filter(x => x > 0 && x <= 7).length,
      sets14: sum(pl.sets.filter((s, i) => gaps[i] > 0 && gaps[i] <= 14)),
      games1: sum((pl.games || []).filter((g, i) => gaps[i] > 0 && gaps[i] <= 1)),
      rest: Math.log1p(rest),
    };
  }

  function h2h(D, a, b) {
    const [lo, hi] = [a, b].sort();
    const r = D.h2h[`${lo}|${hi}`] || [0, 0];
    const wa = a === lo ? r[0] : r[1], wb = a === lo ? r[1] : r[0];
    return { wa, wb, feat: (wa + 1) / (wa + wb + 2) - 0.5 };
  }

  function age(D, pl, date) {
    return (pl.age ?? D.med_age) + days(date, pl.age_date) / 365.25;
  }

  // serve / return rating of a player on a surface at a date (predict_rating.py: at_date). The uncertainty
  // grows with the days since their last match, up to a newcomer's.
  const SURF = ["Hard", "Clay", "Grass"];
  function ratingAt(D, pl, surface, date, fast = false) {
    const k = SURF.indexOf(surface), e = pl.rt, par = D.rating[fast ? "fast" : "slow"];
    const m = fast ? e.fm : e.m, v = fast ? e.fv : e.v, dt = Math.max(0, days(date, e.d));
    const f = Math.max((v[3] + par.q[0] * dt) / par.p0[0], (v[4] + par.q[1] * dt) / par.p0[1], 1);
    return { s: m[k], r: m[3 + k], v: (v[k] + par.qc * dt) / f };
  }
  const ratingGap = (D, x, y) => (x.s + x.r - y.s - y.r) / Math.sqrt(1 + (x.v + y.v) / D.rating.unc) * D.rating.scale;
  // The ratings only have meaning relative to other players, so for display use the top-100 average on the surface
  function ratingRef(D, surface) {
    const c = D._ref || (D._ref = {}), k = SURF.indexOf(surface);
    if (!c[surface]) {
      const t = Object.values(D.players).filter(p => p.rank && p.rank <= 100);
      c[surface] = [0, 3].map(o => sum(t.map(p => p.rt.m[o + k])) / Math.max(t.length, 1));
    }
    return c[surface];
  }
  // tid = tournament number (the part of the event id before "-"), optional: adds home crowd and court speed
  const eventInfo = (D, tid) => { const [host, speed] = (tid != null && D.events[String(tid).split("-")[0]]) || [null, 0]; return { host, speed }; };

  // every candidate feature by name; the model picks the ones it uses (D.model.features)
  function features(D, a, b, surface, date, bo, tid = null) {
    const A = D.players[a], B = D.players[b], w = D.w;
    const sa = stateVec(D, A, date, surface), sb = stateVec(D, B, date, surface);
    const blend = (w * A.selo[surface] + (1 - w) * A.elo) - (w * B.selo[surface] + (1 - w) * B.elo);
    const ra = A.rank ?? 1500, rb = B.rank ?? 1500, pa = A.points ?? 0, pb = B.points ?? 0;
    const ageA = age(D, A, date), ageB = age(D, B, date);
    const htA = A.height ?? D.med_ht, htB = B.height ?? D.med_ht;
    const ka = ratingAt(D, A, surface, date), kb = ratingAt(D, B, surface, date), kp = ratingGap(D, ka, kb);
    const fast = ratingGap(D, ratingAt(D, A, surface, date, true), ratingAt(D, B, surface, date, true));
    const { host, speed } = eventInfo(D, tid);
    const f = {
      elo: blend / 100, elo_overall: (A.elo - B.elo) / 100, elo_surface: (A.selo[surface] - B.selo[surface]) / 100,
      elo_x_bo5: bo === 5 ? blend / 100 : 0,
      rank: Math.log(rb) - Math.log(ra), points: Math.log1p(pa) - Math.log1p(pb),
      form10: sa.form10 - sb.form10, form20: sa.form20 - sb.form20, form_resid: sa.form_resid - sb.form_resid,
      surf_wr: sa.surf_wr - sb.surf_wr,
      srv: (sa.srv - sb.srv) * 10, ret: (sa.ret - sb.ret) * 10, srv_plus_ret: ((sa.srv + sa.ret) - (sb.srv + sb.ret)) * 10,
      bps: sa.bps - sb.bps, h2h: h2h(D, a, b).feat,
      m7: sa.m7 - sb.m7, sets14: (sa.sets14 - sb.sets14) / 5, rest: sa.rest - sb.rest,
      age: (ageA - ageB) / 5, age_sq: ((ageA - 26) ** 2 - (ageB - 26) ** 2) / 25,
      height: (htA - htB) / 10, lefty: (A.left ? 1 : 0) - (B.left ? 1 : 0),
      exp: Math.log1p(A.n) - Math.log1p(B.n), exp_surface: Math.log1p(A.ns[surface]) - Math.log1p(B.ns[surface]),
      kp, kp_x_bo5: bo === 5 ? kp : 0, kp_unc: (Math.sqrt(ka.v) - Math.sqrt(kb.v)) * 20, kp_fast: fast - kp,
      style_speed: ((ka.s - ka.r) - (kb.s - kb.r)) * speed * 400,
      home: host ? (A.country === host ? 1 : 0) - (B.country === host ? 1 : 0) : 0,
      games1: (sa.games1 - sb.games1) / 20,
    };
    return D.model.features.map(n => f[n]);
  }

  const sigmoid = z => 1 / (1 + Math.exp(-z));

  // P(match) from P(set), and the inverse by bisection
  const matchFromSet = (q, bo) => bo === 5 ? q ** 3 * (10 - 15 * q + 6 * q * q) : q * q * (3 - 2 * q);
  function setFromMatch(p, bo) {
    let lo = 0, hi = 1;
    for (let i = 0; i < 60; i++) { const m = (lo + hi) / 2; (matchFromSet(m, bo) < p ? lo = m : hi = m); }
    return (lo + hi) / 2;
  }
  function setScores(p, bo) {
    const q = setFromMatch(p, bo), r = 1 - q;
    return bo === 5
      ? [["3–0", q ** 3], ["3–1", 3 * q ** 3 * r], ["3–2", 6 * q ** 3 * r * r],
         ["2–3", 6 * r ** 3 * q * q], ["1–3", 3 * r ** 3 * q], ["0–3", r ** 3]]
      : [["2–0", q * q], ["2–1", 2 * q * q * r], ["1–2", 2 * r * r * q], ["0–2", r * r]];
  }

  // ---------------- point-based score model (port of predict_score.py) ----------------
  // pA / pB = chance A / B wins a point on their own serve. Exact scoring rules: point -> game ->
  // tiebreak -> set -> match. Results are averaged over day-to-day variation nodes from score.json.
  const GMAX = 66;
  function hold(p) { const q = 1 - p; return p ** 4 * (1 + 4 * q + 10 * q * q) + 20 * (p * q) ** 3 * p * p / (1 - 2 * p * q); }
  function tiebreak(a, b, T) {          // P(X wins first-to-T); a/b = X's point chance on own / other's serve
    let pr = new Map([[0, 1]]), win = 0;
    for (let k = 0; k < 2 * T - 2; k++) {
      const pw = ((k + 1) >> 1) % 2 === 0 ? a : b, nx = new Map();
      for (const [key, s] of pr) {
        const i = key >> 8, j = key & 255;
        if (i + j !== k) { nx.set(key, (nx.get(key) || 0) + s); continue; }
        if (i + 1 === T) win += s * pw; else nx.set(((i + 1) << 8) | j, (nx.get(((i + 1) << 8) | j) || 0) + s * pw);
        if (j + 1 < T) nx.set((i << 8) | (j + 1), (nx.get((i << 8) | (j + 1)) || 0) + s * (1 - pw));
      }
      pr = nx;
    }
    const s = pr.get(((T - 1) << 8) | (T - 1)) || 0;
    return win + s * a * b / (a * b + (1 - a) * (1 - b));
  }
  function setDist(px, py, T) {         // [[x, y, prob]] final game scores, X serving first
    const h = hold(px), r = 1 - hold(py), out = new Map();
    let pr = new Map([[0, 1]]);
    for (let k = 0; k < 12; k++) {
      const g = k % 2 === 0 ? h : r, nx = new Map();
      for (const [key, s] of pr) {
        const i = key >> 8, j = key & 255;
        for (const [ni, nj, pp] of [[i + 1, j, g], [i, j + 1, 1 - g]]) {
          const kk = (ni << 8) | nj, dst = Math.max(ni, nj) >= 6 && Math.abs(ni - nj) >= 2 ? out : nx;
          dst.set(kk, (dst.get(kk) || 0) + s * pp);
        }
      }
      pr = nx;
    }
    const s = pr.get((6 << 8) | 6) || 0, t = tiebreak(px, 1 - py, T);
    out.set((7 << 8) | 6, s * t); out.set((6 << 8) | 7, s * (1 - t));
    return [...out].map(([k, v]) => [k >> 8, k & 255, v]);
  }
  const CLIP = [0.25, 0.95];
  // setDist averaged over a fresh swing in the gap for every set; setNodes = [[gap offset, weight]]
  function setDistMix(px, py, T, setNodes) {
    if (setNodes.length === 1 && setNodes[0][0] === 0) return setDist(px, py, T);
    const acc = new Map();
    for (const [off, w] of setNodes) {
      for (const [x, y, v] of setDist(clip(px + off, CLIP), clip(py - off, CLIP), T)) {
        const k = (x << 8) | y; acc.set(k, (acc.get(k) || 0) + w * v);
      }
    }
    return [...acc].map(([k, v]) => [k >> 8, k & 255, v]);
  }
  function setTables(pA, pB, T, setNodes = [[0, 1]]) {   // [server][decider] -> [[x, y, prob]] from A's side
    const t = [];
    for (const srv of [0, 1]) {
      t[srv] = [false, true].map(fin => {
        const TT = fin ? T : 7;
        return srv === 0 ? setDistMix(pA, pB, TT, setNodes)
          : setDistMix(pB, pA, TT, setNodes.map(([o, w]) => [-o, w])).map(([x, y, v]) => [y, x, v]);
      });
    }
    return t;
  }
  // {"sa-sb": Float64Array(2 * GMAX)} = [no tiebreak | tiebreak] x total games; games=false -> plain numbers
  function matchDist(pA, pB, bo, T, games = true, setNodes = [[0, 1]]) {
    const need = (bo >> 1) + 1, tab = setTables(pA, pB, T, setNodes), out = {};
    const mk = () => games ? new Float64Array(2 * GMAX) : 0;
    let st = new Map();
    for (const srv of [0, 1]) { let v = mk(); if (games) v[0] = 0.5; else v = 0.5; st.set(`0,0,${srv}`, v); }
    for (let n = 0; n < 2 * need - 1; n++) {
      const nx = new Map();
      for (const [key, cur] of st) {
        const [sa, sb, srv] = key.split(",").map(Number);
        if (sa + sb !== n) { nx.set(key, cur); continue; }
        const decider = sa === need - 1 && sb === need - 1;
        for (const [x, y, v] of tab[srv][decider ? 1 : 0]) {
          const g = x + y, nsa = sa + (x > y), nsb = sb + (y > x);
          const done = nsa === need || nsb === need;
          const k2 = done ? `${nsa}-${nsb}` : `${nsa},${nsb},${srv ^ (g % 2)}`;
          if (!games) {
            if (done) out[k2] = (out[k2] || 0) + cur * v; else nx.set(k2, (nx.get(k2) || 0) + cur * v);
            continue;
          }
          let acc = done ? out[k2] : nx.get(k2);
          if (!acc) { acc = new Float64Array(2 * GMAX); if (done) out[k2] = acc; else nx.set(k2, acc); }
          for (let i = 0; i + g < GMAX; i++) {
            const c0 = cur[i], c1 = cur[GMAX + i];
            if (!c0 && !c1) continue;
            if (g === 13) acc[GMAX + i + g] += (c0 + c1) * v;
            else { acc[i + g] += c0 * v; acc[GMAX + i + g] += c1 * v; }
          }
        }
      }
      st = nx;
    }
    return out;
  }
  function clip(x, [lo, hi]) { return Math.max(lo, Math.min(hi, x)); }
  const pointProbs = (SM, L, d, [od, ol]) => [clip(L + ol + d + od, SM.clip), clip(L + ol - d - od, SM.clip)];
  // per-format variation settings: match-level nodes [[gap offset, level offset, weight]] and set-level nodes
  const fmtOf = (SM, bo) => SM.formats ? SM.formats[String(bo)] : { nodes: SM.nodes, set_nodes: [[0, 1]] };
  function scoreWin(SM, L, d, bo, T) {
    const need = (bo >> 1) + 1, F = fmtOf(SM, bo);
    let tot = 0;
    for (const nd of F.nodes) {
      const out = matchDist(...pointProbs(SM, L, d, nd), bo, T, false, F.set_nodes);
      for (const [k, v] of Object.entries(out)) if (+k.split("-")[0] === need) tot += nd[2] * v;
    }
    return tot;
  }
  function solveGap(SM, p, L, bo, T) {
    let lo = -0.35, hi = 0.35;
    for (let i = 0; i < 32; i++) { const m = (lo + hi) / 2; (scoreWin(SM, L, m, bo, T) < p ? lo = m : hi = m); }
    return (lo + hi) / 2;
  }
  // most likely exact scorelines, e.g. [[6,4],[7,6]] - depth-first over sets, pruned below 1e-5 per node
  function exactLines(SM, L, d, bo, T, top = 6) {
    const need = (bo >> 1) + 1, acc = new Map(), F = fmtOf(SM, bo);
    for (const nd of F.nodes) {
      const tab = setTables(...pointProbs(SM, L, d, nd), T, F.set_nodes);
      const walk = (sa, sb, srv, pr, seq) => {
        if (sa === need || sb === need) { const k = seq.join(" "); acc.set(k, (acc.get(k) || 0) + nd[2] * pr); return; }
        for (const [x, y, v] of tab[srv][sa === need - 1 && sb === need - 1 ? 1 : 0]) {
          const q = pr * v;
          if (q < 1e-5) continue;
          walk(sa + (x > y), sb + (y > x), srv ^ ((x + y) % 2), q, [...seq, `${x}-${y}`]);
        }
      };
      walk(0, 0, 0, 0.5, []); walk(0, 0, 1, 0.5, []);
    }
    return [...acc].sort((a, b) => b[1] - a[1]).slice(0, top).map(([k, p]) => ({ sets: k.split(" "), p }));
  }
  // full score forecast for win probability p; sa.lv / sb.lv = each player's share of the serve level (predict)
  function score(SM, p, sa, sb, surface, bo) {
    const T = SM.final_tb[String(bo)] ?? (bo === 5 ? 10 : 7);
    const raw = (sa.lv + sb.lv) / 2;
    const [ca, cb] = SM.level[surface] || SM.level.Hard, L = ca + cb * raw;
    const d = solveGap(SM, p, L, bo, T), F = fmtOf(SM, bo);
    const sum2 = {};
    for (const nd of F.nodes) {
      const out = matchDist(...pointProbs(SM, L, d, nd), bo, T, true, F.set_nodes);
      for (const [k, arr] of Object.entries(out)) {
        const tgt = sum2[k] || (sum2[k] = new Float64Array(2 * GMAX));
        for (let i = 0; i < arr.length; i++) tgt[i] += nd[2] * arr[i];
      }
    }
    const order = bo === 5 ? ["3-0", "3-1", "3-2", "2-3", "1-3", "0-3"] : ["2-0", "2-1", "1-2", "0-2"];
    const sets = order.map(k => [k.replace("-", "–"), sum(Array.from(sum2[k] || []))]);
    const games = new Float64Array(GMAX);
    let pTB = 0;
    for (const arr of Object.values(sum2)) for (let i = 0; i < GMAX; i++) { games[i] += arr[i] + arr[GMAX + i]; pTB += arr[GMAX + i]; }
    const meanGames = sum(Array.from(games, (v, i) => v * i));
    const cdf = []; let c = 0; for (const v of games) { c += v; cdf.push(c); }
    const median = cdf.findIndex(v => v >= 0.5);
    const line = median + 0.5, over = 1 - cdf[median];
    const [pA, pB] = [clip(L + d, SM.clip), clip(L - d, SM.clip)];
    return { sets, games: Array.from(games), meanGames, pTB, line, over, L, d, pA, pB,
             hold: [hold(pA), hold(pB)], exact: exactLines(SM, L, d, bo, T) };
  }

  // ---------------- in-play forecast: from the current score to the final score ----------------
  // Formats: games to win a set, tiebreak at tbAt-all, tiebreak length (final set may differ), no-ad games.
  const FORMATS = {
    tour:    { bo: 3, games: 6, tbAt: 6, tbT: 7, finalT: 7,  noAd: false, modelBo: 3 },
    slam:    { bo: 5, games: 6, tbAt: 6, tbT: 7, finalT: 10, noAd: false, modelBo: 5 },
    nextgen: { bo: 5, games: 4, tbAt: 3, tbT: 7, finalT: 7,  noAd: true,  modelBo: 3 },
  };
  function holdG(p, noAd) {
    const q = 1 - p, base = p ** 4 * (1 + 4 * q + 10 * q * q);
    return base + 20 * (p * q) ** 3 * (noAd ? p : p * p / (1 - 2 * p * q));
  }
  // P(server wins the game) from point score i-j (0,1,2,3 = 0/15/30/40; 4 = advantage)
  function gameFrom(p, i, j, noAd) {
    if (noAd && (i >= 4 || j >= 4)) return i >= 4 ? 1 : 0;
    if (i >= 4 && i - j >= 2) return 1;
    if (j >= 4 && j - i >= 2) return 0;
    if (i >= 3 && j >= 3) {
      if (noAd) return p;
      const dz = p * p / (p * p + (1 - p) * (1 - p));
      return i === j ? dz : i > j ? p + (1 - p) * dz : p * dz;
    }
    return p * gameFrom(p, i + 1, j, noAd) + (1 - p) * gameFrom(p, i, j + 1, noAd);
  }
  // P(X wins a tiebreak) from points i-j; X served the tiebreak's first point; a/b = X's point chance on own/other serve
  function tbFrom(a, b, T, i, j, memo = new Map()) {
    if (i >= T && i - j >= 2) return 1;
    if (j >= T && j - i >= 2) return 0;
    const pw = (((i + j) + 1) >> 1) % 2 === 0 ? a : b;
    if (i >= T - 1 && j >= T - 1) {
      const dz = a * b / (a * b + (1 - a) * (1 - b));
      return i === j ? dz : i > j ? pw + (1 - pw) * dz : pw * dz;
    }
    const k = (i << 8) | j;
    if (!memo.has(k)) memo.set(k, pw * tbFrom(a, b, T, i + 1, j, memo) + (1 - pw) * tbFrom(a, b, T, i, j + 1, memo));
    return memo.get(k);
  }
  const setOver = (i, j, F) => Math.max(i, j) >= F.games && Math.abs(i - j) >= 2;
  // final game scores of a set from games gi-gj, X serving the next game. first = P(X wins that game) if
  // points are known; tbPts = tiebreak points (X first) if the set is in a tiebreak. -> [[x, y, prob]]
  function setFrom(px, py, F, T, gi, gj, first = null, tbPts = [0, 0]) {
    const h = holdG(px, F.noAd), r = 1 - holdG(py, F.noAd), base = gi + gj, out = new Map();
    const put = (i, j, v) => { const k = (i << 8) | j; out.set(k, (out.get(k) || 0) + v); };
    let pr = new Map([[(gi << 8) | gj, 1]]);
    while (pr.size) {
      const nx = new Map();
      for (const [key, s] of pr) {
        const i = key >> 8, j = key & 255, m = i + j - base;
        if (i === F.tbAt && j === F.tbAt) {               // tiebreak, counted as one game
          const [ti, tj] = m === 0 ? tbPts : [0, 0];
          const t = m % 2 === 0 ? tbFrom(px, 1 - py, T, ti, tj) : 1 - tbFrom(py, 1 - px, T, tj, ti);
          put(i + 1, j, s * t); put(i, j + 1, s * (1 - t));
          continue;
        }
        const g = m === 0 && first != null ? first : m % 2 === 0 ? h : r;
        for (const [ni, nj, pp] of [[i + 1, j, g], [i, j + 1, 1 - g]]) {
          if (setOver(ni, nj, F)) put(ni, nj, s * pp);
          else { const k = (ni << 8) | nj; nx.set(k, (nx.get(k) || 0) + s * pp); }
        }
      }
      pr = nx;
    }
    return [...out].map(([k, v]) => [k >> 8, k & 255, v]);
  }
  // P(a set that X started serving passes through games gi-gj)
  function reachProb(px, py, F, gi, gj) {
    const h = holdG(px, F.noAd), r = 1 - holdG(py, F.noAd);
    let pr = new Map([[0, 1]]);
    for (let k = 0; k < gi + gj; k++) {
      const g = k % 2 === 0 ? h : r, nx = new Map();
      for (const [key, s] of pr) {
        const i = key >> 8, j = key & 255;
        for (const [ni, nj, pp] of [[i + 1, j, g], [i, j + 1, 1 - g]]) {
          if (ni > gi || nj > gj || setOver(ni, nj, F)) continue;
          const kk = (ni << 8) | nj; nx.set(kk, (nx.get(kk) || 0) + s * pp);
        }
      }
      pr = nx;
    }
    return pr.get((gi << 8) | gj) || 0;
  }
  // A-side helpers: who = 0 if A serves the next game (A first), 1 if B; results always from A's side
  const setFromA = (pA, pB, F, T, ga, gb, who, first, tbPts) => who === 0
    ? setFrom(pA, pB, F, T, ga, gb, first, tbPts)
    : setFrom(pB, pA, F, T, gb, ga, first, [tbPts[1], tbPts[0]]).map(([x, y, v]) => [y, x, v]);
  const reachA = (pA, pB, F, ga, gb, who) => who === 0 ? reachProb(pA, pB, F, ga, gb) : reachProb(pB, pA, F, gb, ga);
  const PT = { "0": 0, "15": 1, "30": 2, "40": 3, "A": 4, "AD": 4 };

  // Calibrate once per match: level and gap from the pre-match win chance (same as the Predict page)
  function livePrep(SM, p, sa, sb, surface, F) {
    const raw = (sa.lv + sb.lv) / 2;
    const [ca, cb] = SM.level[surface] || SM.level.Hard, L = ca + cb * raw;
    const bo = F.modelBo, T = SM.final_tb[String(bo)] ?? 7;
    return { p, L, d: solveGap(SM, p, L, bo, T), fmt: fmtOf(SM, bo) };
  }
  // st = { done: [[a, b], ...] completed sets (A's games first), cur: [a, b] games in the current set,
  //        srv: "a" | "b" | null (serving now), pts: [a, b] point labels or null }
  function liveForecast(SM, prep, F, st, top = 5) {
    const need = (F.bo >> 1) + 1, T_of = idx => idx === F.bo - 1 ? F.finalT : F.tbT;
    let wa = 0, wb = 0;
    for (const [x, y] of st.done) (x > y ? wa++ : wb++);
    const [ga, gb] = st.cur || [0, 0];
    // already decided (a live feed can say "in progress" for a while after match point), or a game score that cannot
    // happen in a set still being played: there is nothing to forecast, and the loops below would never end
    if (wa >= need || wb >= need || !(ga >= 0 && gb >= 0) || Math.max(ga, gb) > F.tbAt || setOver(ga, gb, F)) return null;
    const doneTxt = st.done.map(([x, y]) => `${x}-${y}`);
    const idx = st.done.length, inTB = ga === F.tbAt && gb === F.tbAt;
    const usePts = st.pts && !inTB && PT[st.pts[0]] != null && PT[st.pts[1]] != null;
    const tbPts = st.pts && inTB && /^\d+$/.test(st.pts[0]) && /^\d+$/.test(st.pts[1]) ? [+st.pts[0], +st.pts[1]] : [0, 0];
    const sets = {}, lines = new Map();
    let pWin = 0, mass = 0;
    const tabs = prep.tabs ||= new Map();               // the tables of future sets stay the same all match: work them out once
    for (const nd of prep.fmt.nodes) {
      const [pA0, pB0] = pointProbs(SM, prep.L, prep.d, nd);
      const sn = prep.fmt.set_nodes.map(([o, w]) => [clip(pA0 + o, SM.clip), clip(pB0 - o, SM.clip), w]);
      // future sets, set-level swings mixed in: tab[server][decider] = [[x, y, prob]]
      const tab = tabs.get(nd) || [0, 1].map(who => [false, true].map(fin => {
        const acc = new Map();
        for (const [a, b, w] of sn) for (const [x, y, v] of setFromA(a, b, F, fin ? F.finalT : F.tbT, 0, 0, who, null, [0, 0])) {
          const k = (x << 8) | y; acc.set(k, (acc.get(k) || 0) + w * v);
        }
        return [...acc].map(([k, v]) => [k >> 8, k & 255, v]);
      }));
      tabs.set(nd, tab);
      // 1) where the current set can end: {(x, y, next set's first server): weight}, weighted by this node's
      //    likelihood of the sets already played and of reaching the current game score
      const ends = new Map();
      for (const s0 of [0, 1]) {                      // who served the match's first game
        let lik = 0.5, g = 0;
        const firstOf = [];
        for (const [x, y] of st.done) { firstOf.push(s0 ^ (g % 2)); g += x + y; }
        const curFirst = s0 ^ (g % 2), curServer = curFirst ^ ((ga + gb) % 2);
        if (st.srv && (st.srv === "a" ? 0 : 1) !== curServer) continue;
        st.done.forEach(([x, y], i) => {
          const hit = tab[firstOf[i]][i === F.bo - 1 ? 1 : 0].find(([sx, sy]) => sx === x && sy === y);
          lik *= hit ? hit[2] : 0;
        });
        if (!(lik > 0)) continue;
        for (const [a, b, w] of sn) {
          const W = nd[2] * lik * w * (ga + gb ? reachA(a, b, F, ga, gb, curFirst) : 1);
          if (!(W > 0)) continue;
          let f = null;
          if (usePts) {
            const [i, j] = curServer === 0 ? [PT[st.pts[0]], PT[st.pts[1]]] : [PT[st.pts[1]], PT[st.pts[0]]];
            f = gameFrom(curServer === 0 ? a : b, i, j, F.noAd);
          }
          for (const [x, y, v] of setFromA(a, b, F, T_of(idx), ga, gb, curServer, f, tbPts)) {
            const k = (x << 9) | (y << 1) | (curServer ^ ((x + y - ga - gb) % 2));
            ends.set(k, (ends.get(k) || 0) + W * v);
          }
        }
      }
      // 2) final set score and win chance: exact recursion over (sets A, sets B, first server)
      let st2 = new Map();
      const finish = (sa_, sb_, v) => { const k = `${sa_}-${sb_}`; sets[k] = (sets[k] || 0) + v; if (sa_ === need) pWin += v; mass += v; };
      let nodeMass = 0;
      for (const [k, v] of ends) {
        const x = k >> 9, y = (k >> 1) & 255, who = k & 1, sa_ = wa + (x > y), sb_ = wb + (y > x);
        nodeMass += v;
        if (sa_ === need || sb_ === need) finish(sa_, sb_, v);
        else { const kk = `${sa_},${sb_},${who}`; st2.set(kk, (st2.get(kk) || 0) + v); }
      }
      while (st2.size) {
        const nx = new Map();
        for (const [k, v] of st2) {
          const [sa_, sb_, who] = k.split(",").map(Number);
          for (const [x, y, pv] of tab[who][sa_ === need - 1 && sb_ === need - 1 ? 1 : 0]) {
            const na = sa_ + (x > y), nb = sb_ + (y > x);
            if (na === need || nb === need) finish(na, nb, v * pv);
            else { const kk = `${na},${nb},${who ^ ((x + y) % 2)}`; nx.set(kk, (nx.get(kk) || 0) + v * pv); }
          }
        }
        st2 = nx;
      }
      // 3) most likely exact scorelines: depth-first, skipping branches far too unlikely to make the top list
      const thr = 1e-4 * nodeMass;
      const walk = (sa_, sb_, who, pr, seq) => {
        if (sa_ === need || sb_ === need) { const key = seq.join(" "); lines.set(key, (lines.get(key) || 0) + pr); return; }
        for (const [x, y, pv] of tab[who][sa_ === need - 1 && sb_ === need - 1 ? 1 : 0]) {
          const q = pr * pv;
          if (q >= thr) walk(sa_ + (x > y), sb_ + (y > x), who ^ ((x + y) % 2), q, [...seq, `${x}-${y}`]);
        }
      };
      for (const [k, v] of ends) {
        if (v < thr) continue;
        const x = k >> 9, y = (k >> 1) & 255;
        walk(wa + (x > y), wb + (y > x), k & 1, v, [...doneTxt, `${x}-${y}`]);
      }
    }
    if (!(mass > 0)) return null;
    return {
      pWin: pWin / mass,
      sets: Object.keys(sets).sort((k1, k2) => sets[k2] - sets[k1]).map(k => [k, sets[k] / mass]),
      exact: [...lines].sort((x, y) => y[1] - x[1]).slice(0, top).map(([k, v]) => ({ sets: k.split(" "), p: v / mass })),
    };
  }

  function predict(D, a, b, surface, date, bo, tid = null) {
    const F = D.model.features, coef = D.model.coef, caps = D.model.caps;
    const raw = features(D, a, b, surface, date, bo, tid);
    const x = raw.map((v, i) => Math.max(-caps[i], Math.min(caps[i], v)));
    const contrib = x.map((v, i) => v * coef[i]);
    const z = sum(contrib), p = sigmoid(z);
    // per group: how far the probability moves because of this group (p minus p without it)
    const groups = Object.entries(D.groups).map(([name, feats]) => {
      const c = sum(feats.map(f => contrib[F.indexOf(f)]));
      return { name, logit: c, pts: 100 * (p - sigmoid(z - c)) };
    }).sort((g1, g2) => Math.abs(g2.logit) - Math.abs(g1.logit));
    const A = D.players[a], B = D.players[b];
    const sa = stateVec(D, A, date, surface), sb = stateVec(D, B, date, surface), hh = h2h(D, a, b);
    // level of a match = surface average + court speed + mean of (serve - return) ratings
    const ev = eventInfo(D, tid), base = D.rating.mu[SURF.indexOf(surface)] + ev.speed;
    const rt = [A, B].map(P => ratingAt(D, P, surface, date));
    const ref = ratingRef(D, surface);
    [sa.lv, sb.lv] = rt.map(k => base + k.s - k.r);
    const blendOf = P => D.w * P.selo[surface] + (1 - D.w) * P.elo;
    // the point model needs data/score.json in D.score; without it, fall back to equal-contest sets
    const sc = D.score ? score(D.score, p, sa, sb, surface, bo) : null;
    return {
      p, x, raw, groups, sets: sc ? sc.sets : setScores(p, bo), score: sc, h2h: hh, event: ev,
      side: [A, B].map((P, i) => {
        const s = i ? sb : sa;
        return { name: P.name, elo: blendOf(P), selo: P.selo[surface], rank: P.rank, points: P.points,
                 last10: P.results.slice(-10), srv: s.srv, ret: s.ret, lv: s.lv, country: P.country,
                 kServe: rt[i].s - ref[0], kReturn: rt[i].r - ref[1], kSd: Math.sqrt(rt[i].v), nStats: P.n_stats, ns: P.ns[surface],
                 age: age(D, P, date), surfWr: s.surf_wr, rest: Math.round(P.last ? days(date, P.last) : 999),
                 last: P.last };
      }),
    };
  }

  const api = { features, ratingAt, predict, setScores, setFromMatch, matchFromSet, sigmoid,
                hold, tiebreak, setDist, matchDist, solveGap, score, exactLines,
                FORMATS, holdG, gameFrom, tbFrom, setFrom, reachProb, livePrep, liveForecast };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else root.PredictCore = api;
})(typeof window !== "undefined" ? window : globalThis);
