// Shared interface helpers for every Tennis Pro page: formatting, theme, player search.
window.UI = (() => {
  const $ = s => document.querySelector(s);
  const esc = s => String(s ?? "").replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  const norm = s => s.normalize("NFD").replace(/[\u0300-\u036f]/g, "").toLowerCase();
  const fmt = n => n == null ? "–" : Number(n).toLocaleString("en-US");
  const pc = n => n == null ? "–" : `${(+n).toFixed(1).replace(/\.0$/, "")}%`;
  const initials = n => (n || "?").split(/[\s/]+/).filter(Boolean).map(w => w[0]).slice(0, 2).join("").toUpperCase();
  const short = n => { const w = (n || "").split(" "); return w.length < 2 ? n || "" : `${(FAMILY1.test(n) ? w[1] : w[0])[0]}. ${surname(n)}`; };
  const day = (d, year = true) => d ? new Date(d + "T12:00:00").toLocaleDateString("en-GB", { day: "numeric", month: "short", ...(year ? { year: "numeric" } : {}) }) : "–";
  const iso = d => `${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, "0")}-${String(d.getDate()).padStart(2, "0")}`;
  const time = d => d.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
  // "6-2 7-6(7)" as tennis scores are set: en dashes, tiebreak points raised
  const score = s => esc(s).split(" ").map(x => `<span class="set">${x.replace(/-/g, "–").replace(/\((\d+)\)/g, "<sup>$1</sup>")}</span>`).join(" ");
  // the same score as [[winner's games, loser's games, tiebreak points of the set's loser], ...]
  const sets = s => (s || "").split(" ").filter(Boolean).map(x => { const [, a, b, , tb] = x.match(/^(\d+)-(\d+)(\((\d+)\))?$/) || []; return [a, b, tb]; });
  const round = r => (r || "").replace("Group Stage", "Group stage").replace("Qualifying 1st Round", "Qualifying, round 1").replace("Qualifying 2nd Round", "Qualifying, round 2").replace("Qualifying Final", "Final qualifying round");
  const form = (f, cls = "") => `<span class="fm ${cls}" role="img" aria-label="Last ${f.length} matches: ${f.filter(Boolean).length} won, ${f.filter(x => !x).length} lost">${f.map(w => `<i class="${w ? "" : "l"}"></i>`).join("")}</span>`;
  // country codes as they appear on scoreboards and draw sheets
  const CC = Object.fromEntries("USA:USA,France:FRA,Italy:ITA,Spain:ESP,Germany:GER,Argentina:ARG,Australia:AUS,Great Britain:GBR,Russia:RUS,Brazil:BRA,Czechia:CZE,Japan:JPN,China:CHN,Austria:AUT,Croatia:CRO,Sweden:SWE,Netherlands:NED,Belgium:BEL,Canada:CAN,India:IND,Portugal:POR,Romania:ROU,Mexico:MEX,Serbia:SRB,Chile:CHI,Switzerland:SUI,Kazakhstan:KAZ,Colombia:COL,Slovakia:SVK,New Zealand:NZL,South Africa:RSA,Bulgaria:BUL,Korea:KOR,Ukraine:UKR,Belarus:BLR,Poland:POL,Laos:LAO,Türkiye:TUR,Chinese Taipei:TPE,Ecuador:ECU,Moroccan:MAR,Qatar:QAT,Greece:GRE,Denmark:DEN,Israel:ISR,Hong Kong:HKG,Slovenia:SLO,Thailand:THA,Monaco:MON,Peru:PER,Hungary:HUN,Finland:FIN,United Arab Emirates:UAE,Norway:NOR,Bosnia and Herzegovina:BIH,Bolivia:BOL,Lithuania:LTU,Tunisia:TUN,Egypt:EGY,Ireland:IRL,Estonia:EST,Cyprus:CYP,Latvia:LAT,Uzbekistan:UZB,Uruguay:URU,Moldova:MDA,Dominican Republic:DOM,Paraguay:PAR,Georgia:GEO,Luxembourg:LUX,Lebanon:LBN,Barbados:BAR,Algeria:ALG,Zimbabwe:ZIM,Kuwait:KUW,Philippines:PHI,Macedonia:MKD,Malaysia:MAS,Jordan:JOR,Pakistan:PAK,Montenegro:MNE,El Salvador:ESA,Venezuela:VEN,Syria:SYR,Jamaica:JAM,Puerto Rico:PUR,Vietnam:VIE,Costa Rica:CRC".split(",").map(x => x.split(":")));
  const country = c => c === "Moroccan" ? "Morocco" : c || "";
  const cc = c => c ? `<abbr class="cc" title="${esc(country(c))}" style="text-decoration:none">${CC[c] || esc(country(c).slice(0, 3).toUpperCase())}</abbr>` : "";
  // family names run to several words ("Carreno Busta"), so only particles and common second given names are split off
  const GIVEN = /^(manuel|martin|carlos|pablo|agustin|ignacio|sebastian|luis|andres|cruz|maria|jose|john|james|lee|alexander)$/i;
  const FAMILY1 = /^(Bu|Wu|Zhang|Shang|Zhou|Sun|Bai|Te|Cui|Li|Xiao|Gong|Mu|Wang|Dong|Xu|Hu|Gao|Liu) \S+$/;   // Chinese names, family name first
  const surname = n => { const w = (n || "").split(" "); if (w.length < 2) return n || ""; if (FAMILY1.test(n)) return w[0]; const i = w.findIndex((x, k) => k && /^(de|di|del|della|van|von|der|den|la|le|da|dos|el)$/i.test(x)); return w.slice(i > 0 ? i : w.length > 2 && GIVEN.test(w[1]) ? 2 : 1).join(" "); };
  // full name, or initial and family name where a phone table is too narrow for it
  const nameFit = n => `<span class="fl">${esc(n)}</span><span class="sh">${esc(short(n))}</span>`;
  const plural = (n, one, many = one + "s") => `${n} ${n === 1 ? one : many}`;
  // a finished match as two scoreboard rows; w and l are {name, id, href, seed, country}
  function board(w, l, sc, note = "") {
    const S = sets(sc), side = (p, i, c) => `<div class="r ${c}">${p.href ? `<a href="${p.href}">${esc(p.name)}</a>` : `<span class="nm">${esc(p.name)}</span>`}${p.country ? cc(p.country) : ""}${p.seed ? `<span class="sd" title="Seed">${p.seed}</span>` : ""}<span class="g">${S.map(x => `<span class="${+x[i] > +x[1 - i] ? "" : "x"}">${x[i] ?? ""}${x[2] != null && +x[i] < +x[1 - i] ? `<sup>${x[2]}</sup>` : ""}</span>`).join("")}</span></div>`;
    return `<div class="sb">${side(w, 0, "w")}${side(l, 1, "")}${note ? `<em>${esc(note)}</em>` : ""}</div>`;
  }
  const playerHref = (id, season) => `players.html#player=${encodeURIComponent(id)}${season ? `&season=${season}` : ""}`;
  const SURF = { H: "Hard", C: "Clay", G: "Grass", P: "Carpet" };

  function avatar(id, name, has, cls = "") {
    return `<span class="av ${cls}">${has ? `<img src="img/players/small/${esc(id)}.webp" alt="" loading="lazy">` : esc(initials(name))}</span>`;
  }

  // ---- players you follow, kept in this browser ----
  const FKEY = "tennispro-follow";
  let F = (() => { try { return JSON.parse(localStorage.getItem(FKEY)) || []; } catch (e) { return []; } })();
  const STAR = '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M12 3l2.8 5.7 6.2.9-4.5 4.4 1.1 6.2L12 17.3l-5.6 2.9 1.1-6.2L3 9.6l6.2-.9z"/></svg>';
  const follow = { list: () => F.slice(), has: id => F.includes(id),
    btn: (id, name, label) => { const on = F.includes(id); return `<button type="button" class="star ${label ? "btn" : ""}" data-follow="${esc(id)}" data-name="${esc(name)}" aria-pressed="${on}" ${label ? "" : `aria-label="Follow ${esc(name)}" title="${on ? "Following" : "Follow"}"`}>${STAR}${label ? `<span>${on ? "Following" : "Follow"}</span>` : ""}</button>`; } };
  document.addEventListener("click", e => {
    const b = e.target.closest("[data-follow]"); if (!b) return;
    e.preventDefault(); e.stopPropagation();
    const id = b.dataset.follow, on = !F.includes(id); F = on ? [...F, id] : F.filter(x => x !== id);
    try { localStorage.setItem(FKEY, JSON.stringify(F)); } catch (err) {}
    document.querySelectorAll(`[data-follow="${CSS.escape(id)}"]`).forEach(x => { x.setAttribute("aria-pressed", on); const t = x.querySelector("span"); if (t) t.textContent = on ? "Following" : "Follow"; else x.title = on ? "Following" : "Follow"; });
    document.dispatchEvent(new CustomEvent("follow", { detail: { id, on } }));
  }, true);

  // ---- sortable column heads: [key, label, class, first direction] ----
  const th = (S, k, label, cls = "", desc = true) => `<th class="${cls}" scope="col" ${S.key === k ? `aria-sort="${S.desc ? "descending" : "ascending"}"` : ""}><button type="button" data-sort="${k}" data-desc="${desc ? 1 : ""}">${label}</button></th>`;
  function onSort(el, S, redraw) { el.addEventListener("click", e => { const b = e.target.closest("[data-sort]"); if (!b) return; const k = b.dataset.sort;
    S.desc = S.key === k ? !S.desc : !!b.dataset.desc; S.key = k; redraw(); el.querySelector(`[data-sort="${k}"]`)?.focus({ preventScroll: true }); }); }

  // ---- the next four weeks, from ESPN's daily boards (kept for six hours, so a visit costs no extra requests) ----
  async function upcoming() {
    const key = "upcoming-2", today = iso(new Date());
    try { const c = JSON.parse(sessionStorage.getItem(key)); if (c && c.day === today && Date.now() - c.at < 216e5) return c.L; } catch (e) {}
    const days = [1, 5, 9, 13, 17, 21, 25].map(n => { const d = new Date(); d.setDate(d.getDate() + n); return d; });
    const got = await Promise.allSettled(days.map(d => LiveCore.fetchScoreboard("atp", d)));
    if (got.every(g => g.status === "rejected")) throw new Error("ESPN's calendar isn't answering");
    const ev = {};
    got.forEach(g => (g.value?.events || []).forEach(e => { const men = (e.groupings || []).find(x => /^Men's Singles/.test(x.grouping?.displayName || "")); if (!men) return;
      ev[e.id] ||= { id: e.id, name: e.name, start: e.date, end: e.endDate, venue: (e.venue?.displayName || "").replace(/^(.+?), \1, .*/, "$1") }; }));
    const L = Object.values(ev).filter(e => new Date(e.end) > new Date()).sort((x, y) => x.start.localeCompare(y.start));
    try { sessionStorage.setItem(key, JSON.stringify({ day: today, at: Date.now(), L })); } catch (e) {}
    return L;
  }
  // the same list as rows; T is tournaments.json, byId the players
  async function nextUp(el, T, byId, n = 5) {
    el.innerHTML = `<p class="empty">Loading the calendar…</p>`;
    try {
      const L = (await upcoming()).slice(0, n), now = new Date(), d = x => x.toLocaleDateString("en-GB", { day: "numeric", month: "short" });
      el.innerHTML = L.map(e => { const no = e.id.split("-")[0], t = T.filter(x => x.no === no).sort((x, y) => y.years.at(-1) - x.years.at(-1))[0], s = new Date(e.start), z = new Date(e.end), ch = t && byId[t.champion], left = Math.ceil((s - now) / 864e5);
        return `<div class="item"><div class="meta"><span>${d(s)} to ${d(z)}</span><span class="end">${s <= now ? "On now" : left === 1 ? "Tomorrow" : `In ${left} days`}</span></div>
          <h3>${t ? `<a href="tournaments.html#t=${t.slug}">${esc(t.name)}</a>` : esc(e.name)}</h3>
          <div class="meta">${t ? `<i class="sf" data-surface="${esc(t.surface || "")}"></i><span>${esc([t.level, (t.surface || "").toLowerCase()].filter(Boolean).join(", "))}${ch ? `. ${t.years.at(-1)} champion: ${esc(ch.name)}` : ""}</span>` : `<span>${esc(e.venue)}</span>`}</div></div>`; }).join("") || `<p class="empty">ESPN lists no ATP singles events in the next four weeks.</p>`;
    } catch (e) { el.innerHTML = `<p class="empty">The calendar didn't load. ${esc(e.message)}. Reload the page to try again.</p>`; }
  }

  // ---- day / night session ----
  const root = document.documentElement;
  const isDark = () => root.dataset.theme === "dark";
  const SUN = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><circle cx="12" cy="12" r="4.2"/><path d="M12 2.5v2.6M12 18.9v2.6M2.5 12h2.6M18.9 12h2.6M5.3 5.3l1.8 1.8M16.9 16.9l1.8 1.8M18.7 5.3l-1.8 1.8M7.1 16.9l-1.8 1.8"/></svg>';
  const MOON = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linejoin="round"><path d="M20 14.2A8.2 8.2 0 0 1 9.8 4 8.2 8.2 0 1 0 20 14.2z"/></svg>';
  function theme(btn) {
    const paint = () => { btn.innerHTML = isDark() ? SUN : MOON; btn.title = isDark() ? "Switch to light" : "Switch to dark"; btn.setAttribute("aria-label", btn.title); };
    btn.addEventListener("click", () => {
      root.dataset.theme = isDark() ? "light" : "dark"; paint();
      try { localStorage.setItem("courtside-theme", root.dataset.theme); } catch (e) {}
    });
    paint();
  }

  // ---- search box with a results menu (keyboard and pointer) ----
  function search(input, menu, { list, row, pick, empty, browse = 0 }) {
    let hits = [], act = 0;
    const close = () => { menu.classList.remove("open"); input.setAttribute("aria-expanded", "false"); };
    const open = () => {
      const t = norm(input.value.trim());
      if (!t && !browse) return close();
      const starts = p => norm(p.name).split(/[\s-]+/).some(w => w.startsWith(t.split(" ")[0]));
      hits = t ? list().filter(p => norm(p.name).includes(t)) : list();
      hits = (t ? [...hits.filter(starts), ...hits.filter(p => !starts(p))] : hits).slice(0, t ? 12 : browse); act = 0;
      menu.innerHTML = hits.map((p, i) => `<button type="button" role="option" tabindex="-1" data-id="${esc(p.id)}" class="${i ? "" : "act"}">${row(p)}</button>`).join("") || `<p>${empty}</p>`;
      menu.classList.add("open"); input.setAttribute("aria-expanded", "true");
    };
    const choose = id => { close(); pick(id); };
    input.setAttribute("role", "combobox"); input.setAttribute("aria-expanded", "false"); input.setAttribute("aria-controls", menu.id);
    input.addEventListener("input", open);
    input.addEventListener("focus", () => { if (browse) { input.select(); open(); } else if (input.value) open(); });
    input.addEventListener("keydown", e => {
      const b = menu.querySelectorAll("button");
      if ((e.key === "ArrowDown" || e.key === "ArrowUp") && b.length) {
        e.preventDefault(); b[act]?.classList.remove("act");
        act = (act + (e.key === "ArrowDown" ? 1 : b.length - 1)) % b.length;
        b[act].classList.add("act"); b[act].scrollIntoView({ block: "nearest" });
      }
      if (e.key === "Enter" && hits[act] && menu.classList.contains("open")) choose(hits[act].id);
      if (e.key === "Escape") { close(); input.blur(); }
    });
    input.addEventListener("blur", () => setTimeout(close, 120));
    menu.addEventListener("mousedown", e => { e.preventDefault(); const b = e.target.closest("button"); if (b) choose(b.dataset.id); });
  }
  // the search in the top bar: any player or tournament, from any page
  function globalSearch(players, pick) {
    const input = $("#q"); if (!input) return;
    let T = [];
    fetch("data/tournaments.json").then(r => r.json()).then(t => { T = t.map(x => ({ id: `t:${x.slug}`, name: x.name, t: x })); }).catch(() => {});
    search(input, $("#results"), {
      list: () => [...players(), ...T],
      row: p => p.t ? `<i class="sf" data-surface="${esc(p.t.surface || "")}" style="margin:0 9px 0 10px"></i><span>${esc(p.name)}</span><small>${esc(p.t.level)}</small>`
        : `${avatar(p.id, p.name, p.photo)}<span>${esc(p.name)}${cc(p.country)}</span><small>${p.rank ? `No. ${p.rank}` : `${p.seasons[0]}–${p.seasons[p.seasons.length - 1]}`}</small>`,
      empty: "Nothing with that name. The data covers ATP singles since 2007.",
      pick: id => { input.value = ""; input.blur(); id.startsWith("t:") ? location.href = `tournaments.html#t=${id.slice(2)}` : pick(id); },
    });
    document.addEventListener("keydown", e => { if (e.key === "/" && !/INPUT|SELECT|TEXTAREA/.test(document.activeElement.tagName)) { e.preventDefault(); input.focus(); } });
  }
  const failed = (what, err) => `<div class="wrap sec"><h1>${what} didn't load</h1><p class="note">${esc(err.message)}. Start the site with <code>python3 dashboard/serve.py</code> and open <a href="http://127.0.0.1:8000">127.0.0.1:8000</a>.</p></div>`;

  return { $, esc, norm, fmt, pc, initials, short, day, iso, time, score, sets, round, form, playerHref, SURF, avatar, theme, search, globalSearch, cc, country, surname, nameFit, plural, board, follow, th, onSort, upcoming, nextUp, failed };
})();
