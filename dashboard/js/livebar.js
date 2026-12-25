// Today's ATP singles in the strip under the top bar, refreshed while matches are live. Needs live-core.js and site.js.
window.LiveBar = (() => {
  const { $, esc, short } = UI, q = new URLSearchParams(location.search);
  const S = { matches: [], error: null, timer: null, date: q.get("livedate") ? new Date(q.get("livedate") + "T12:00:00") : new Date(), feed: q.get("livefeed"), href, start };
  let after = () => {};
  function href(m) { return `live.html?tour=atp&date=${UI.iso(m.state === "in" ? S.date : m.date)}&match=${encodeURIComponent(m.id)}`; }
  async function refresh() {
    if (!q.get("livedate")) S.date = new Date();          // a page left open overnight moves on to the new day
    try {
      const json = await LiveCore.fetchScoreboard("atp", S.date, S.feed), day = LiveCore.ymd(S.date);
      const M = LiveCore.flatten(json).filter(m => /^Men's Singles/.test(m.draw) && (m.state === "in" || LiveCore.ymd(m.date) === day || S.feed));
      const rank = m => m.state === "in" ? 0 : m.state === "pre" ? 1 : 2;
      M.sort((x, y) => rank(x) - rank(y) || (rank(x) === 2 ? y.date - x.date : x.date - y.date));
      await LiveCore.attachPoints(M);
      S.matches = M; S.error = null;
    } catch (e) { S.error = e.message; }
    draw(); after();
    clearTimeout(S.timer);
    S.timer = setTimeout(refresh, S.matches.some(m => m.state === "in") || S.error ? 20000 : 120000);
  }
  function draw() {
    const L = S.matches, nLive = L.filter(m => m.state === "in").length, bar = $("#livebar"), nav = $("#navLive");
    if (nav) nav.innerHTML = `Live${nLive ? `<i class="ldot" title="${nLive} live now"></i>` : ""}`;
    bar.hidden = !L.length;
    if (L.length) bar.innerHTML = `<div class="wrap"><span class="t0">${nLive ? `<i class="ldot"></i>${nLive} live` : "Today"}</span>${L.slice(0, 12).map(m => {
      const when = m.state === "in" ? "Live" : m.state === "pre" ? UI.time(m.date) : "Final";
      const row = sd => { const s = m[sd], srv = m.state === "in" && (m.pts?.srv ? m.pts.srv === sd : s.serving);
        return `<div class="${m.state === "post" && s.winner ? "win" : ""}">${srv ? '<i class="srv" title="Serving"></i>' : ""}<span>${esc(short(s.name))}</span><b>${esc(s.sets.map(x => x.g ?? "").join(" "))}</b>${m.state === "in" && m.pts ? `<b class="pt" title="Current game">${esc(LiveCore.ptLabel(m.pts[sd]))}</b>` : ""}</div>`; };
      return `<a class="m" href="${href(m)}"><small>${when}, ${esc(m.round.toLowerCase())}</small>${row("a")}${row("b")}</a>`; }).join("")}</div>`;
  }
  function start(cb) { if (cb) after = cb; document.addEventListener("visibilitychange", () => { if (!document.hidden) refresh(); }); return refresh(); }
  return S;
})();
