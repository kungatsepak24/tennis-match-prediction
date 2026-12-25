// Shared ESPN live-score helpers for the live page and the strip under the top bar.
// Scores come through serve.py's /api/scoreboard proxy (ESPN's CORS header is unreliable);
// if the page is served by a plain static server, fall back to calling ESPN directly.
window.LiveCore = (() => {
  const ymd = d => `${d.getFullYear()}${String(d.getMonth() + 1).padStart(2, "0")}${String(d.getDate()).padStart(2, "0")}`;

  // date = a Date, or null for ESPN's default view (current/next event)
  async function fetchScoreboard(tour, date, feed) {
    if (feed) return (await fetch(feed, { cache: "no-store" })).json();
    const d = date ? `dates=${ymd(date)}` : "";
    const r = await fetch(`api/scoreboard?tour=${tour}${d ? "&" + d : ""}`, { cache: "no-store" }).catch(() => null);
    if (r && r.ok) return r.json().catch(() => { throw new Error("it sent an unreadable answer"); });
    if (r && r.status === 502) throw new Error((await r.json()).error);
    return (await fetch(`https://site.api.espn.com/apis/site/v2/sports/tennis/${tour}/scoreboard${d ? "?" + d : ""}`)).json();
  }

  function parseSide(c) {
    const ath = c.athlete, roster = c.roster;
    const name = ath ? ath.displayName : roster ? roster.displayName : (c.team?.displayName || "TBD");
    const flag = ath?.flag?.href || roster?.athletes?.[0]?.flag?.href || null;
    return {
      id: c.id, name, flag, country: ath?.flag?.alt || "", seed: c.curatedRank?.current ?? c.seed ?? null,
      winner: c.winner === true, serving: c.possession === true || c.serving === true,
      sets: (c.linescores || []).map(l => ({ g: l.value, tb: l.tiebreak, w: l.winner })),
    };
  }

  function flatten(json) {
    const out = [];
    for (const e of json.events || []) for (const g of e.groupings || []) for (const c of g.competitions || []) {
      const comps = (c.competitors || []).slice().sort((a, b) => (a.order || 0) - (b.order || 0)).map(parseSide);
      if (comps.length < 2) continue;
      out.push({
        id: c.id, eventId: e.id, event: e.name, major: e.major, draw: g.grouping?.displayName || "",
        round: c.round?.displayName || "", court: c.venue?.court || "", city: c.venue?.fullName || e.venue?.displayName || "",
        date: new Date(c.date || c.startDate), state: c.status?.type?.state || "pre",
        detail: c.status?.type?.shortDetail || c.status?.type?.detail || "", statusName: c.status?.type?.name || "",
        period: c.status?.period || 0, bestOf: c.format?.regulation?.periods || null, note: c.notes?.[0]?.text || "", a: comps[0], b: comps[1],
      });
    }
    return out;
  }

  // events in the feed (incl. ones with no matches yet), for "next event" messages
  const events = json => (json.events || []).map(e => ({ id: e.id, name: e.name, start: new Date(e.date), end: new Date(e.endDate || e.date) }));

  // is this set finished? ESPN may not open the next one until play resumes
  const setOver = (x, y) => { if (!x || !y) return false; const hi = Math.max(x.g, y.g), lo = Math.min(x.g, y.g);
    return x.w === true || y.w === true || (hi >= 6 && hi - lo >= 2) || (hi === 7 && lo === 6); };

  // sets won by each side (live or finished)
  function setsWon(m) {
    const n = Math.max(m.a.sets.length, m.b.sets.length);
    let a = 0, b = 0;
    for (let i = 0; i < n; i++) {
      const x = m.a.sets[i], y = m.b.sets[i];
      if (!x || !y) continue;
      if (m.state === "in" && i === n - 1 && !setOver(x, y)) continue; // set in progress
      const byGames = x.w == null || setOver(x, y);   // ESPN sometimes marks a finished set as won by nobody
      if (x.w === true || (byGames && y.w !== true && x.g > y.g)) a++;
      else if (y.w === true || (byGames && y.g > x.g)) b++;
    }
    return [a, b];
  }

  const scoreLine = m => m.a.sets.map((s, i) => `${s.g ?? ""}-${m.b.sets[i]?.g ?? ""}`).join(" ");

  // ---- live game points (15/30/40) via serve.py /api/points (API-Tennis; ESPN has none) ----
  // ESPN names are full ("Jannik Sinner"); API-Tennis uses "J. Sinner". Match on surname tokens.
  const norm = s => (s || "").normalize("NFD").replace(/[̀-ͯ]/g, "").toLowerCase();
  const surnames = s => norm(s).split("/").map(p => p.split(/[\s.\-]+/).filter(w => w.length > 1));
  function sameSide(espnName, apiName) {
    const full = norm(espnName).split(/[\s\-]+/);
    const parts = surnames(apiName);
    return parts.length > 0 && parts.every(toks => toks.length && toks.every(t => full.includes(t)));
  }
  // sets m.pts = { a, b, srv, gsrv } on each live match it can match; never throws.
  // srv = who serves the next point (ball icon); gsrv = who serves the current game (a tiebreak's first server).
  async function attachPoints(matches, tour = "atp") {
    if (!matches.some(m => m.state === "in")) return;
    let j;
    try { const r = await fetch(`api/points?tour=${tour}`, { cache: "no-store" }); if (!r.ok && r.status !== 502) return; j = await r.json(); }
    catch { return; }
    const who = (v, flip) => v === 1 ? (flip ? "b" : "a") : v === 2 ? (flip ? "a" : "b") : null;
    for (const m of matches) {
      m.pts = null;
      if (m.state !== "in" || !j.matches) continue;
      for (const x of j.matches) {
        if (!x.game || x.game[0] === "" || x.game[1] === "") continue;
        const gs = x.game_serve ?? x.serve;
        if (sameSide(m.a.name, x.p1) && sameSide(m.b.name, x.p2)) { m.pts = { a: x.game[0], b: x.game[1], srv: who(x.serve, false), gsrv: who(gs, false) }; break; }
        if (sameSide(m.a.name, x.p2) && sameSide(m.b.name, x.p1)) { m.pts = { a: x.game[1], b: x.game[0], srv: who(x.serve, true), gsrv: who(gs, true) }; break; }
      }
    }
  }
  const ptLabel = v => v === "A" || v === "AD" ? "AD" : v;

  return { ymd, fetchScoreboard, parseSide, flatten, events, setOver, setsWon, scoreLine, attachPoints, ptLabel };
})();
