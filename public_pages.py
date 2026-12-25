"""Turn the private site's pages into the public site (used by build_public_site.py).

Copies the pages, takes out everything live (scores, calendar, prediction log), says how far the data goes, and credits
the open data. Every change must match the page exactly once, so a later redesign cannot slip through unnoticed.
"""
import json
import re
import shutil

END = "7 June 2026"                                     # last match in the open data: the Roland Garros final
DATA = ('Match data by <a href="https://www.tennisabstract.com/">Jeff Sackmann / Tennis Abstract</a>, adapted, '
        '<a href="https://creativecommons.org/licenses/by-nc-sa/4.0/">CC BY-NC-SA 4.0</a>. <a href="credits.html">Data and photo credits</a>.')
ABOUT = f"""<aside><h2>About this site</h2>
        <p class="note" style="font-size:15px;line-height:1.55">A data science project on 20 seasons of men's tennis. A model learns from past matches and gives each player's chance of winning.</p>
        <p class="note" style="font-size:15px;line-height:1.55">The open data it uses ends on {END}, after Roland Garros, so rankings and records are from that day.</p>
        <p style="margin-top:16px"><a class="btn main" href="predict.html">Predict a match</a></p>
        <p style="margin-top:14px"><a href="REPO">Read the code and method on GitHub</a></p></aside>"""


def edit(text, name, *changes):
    for old, new in changes:
        if text.count(old) != 1:
            raise SystemExit(f"{name}: expected once, found {text.count(old)} times: {old[:90]}")
        text = text.replace(old, new)
    return text


def cut(text, name, start, end):
    """Remove everything from start up to (not including) end."""
    if text.count(start) != 1 or end not in text[text.index(start):]:
        raise SystemExit(f"{name}: cannot find the part from {start[:60]!r}")
    i = text.index(start)
    return text[:i] + text[text.index(end, i):]


def make_pages(src, work, out, repo):
    if out.exists():
        shutil.rmtree(out)                              # made by this script, never edited by hand
    for d in ("css", "js", "data", "img/players/small"):
        (out / d).mkdir(parents=True)
    P = {n: (src / n).read_text() for n in ("index.html", "players.html", "tournaments.html", "predict.html", "credits.html")}
    nav = '<a href="live.html" id="navLive">Live</a>'
    for n in P:
        P[n] = edit(P[n], n, (nav, ""))
        if n not in ("predict.html", "credits.html"):
            P[n] = edit(P[n], n, ('<div class="today" id="livebar" hidden></div>\n', ""), ('<script src="js/live-core.js"></script>\n', ""),
                        ('<script src="js/livebar.js"></script>\n', ""))

    n = "index.html"
    P[n] = edit(P[n], n,
                ('<aside><h2>Next on tour</h2><div id="next"></div></aside>', ABOUT.replace("REPO", repo)),
                ("`${surname(A)} is the world No. 1`", "`${surname(A)} led the rankings in June 2026`"),
                (' UI.nextUp($("#next"), t, BYID, 5);', ""), ("\n  return LiveBar.start();", ""),
                (" to keep them here and at the top of the Live page.", " to keep them here."))
    P[n] = re.sub(r'(\$\("#foot"\)\.innerHTML = )`.*?`;', lambda m: m.group(1) + f"`<span>Results up to {END}. Match dates are estimated from each tournament's start date.</span><span>{DATA}</span>`;", P[n], count=1)

    n = "players.html"
    old_foot = '<span>Sources: ESPN, TennisMyLife, Jeff Sackmann tennis_atp (CC BY-NC-SA 4.0). <a href="credits.html">Photo credits</a>.</span>'
    P[n] = cut(P[n], n, "// ---------- is the player on screen playing today? ----------", "loadIndex().then(")
    P[n] = edit(P[n], n, (old_foot, f"<span>{DATA}</span>"), (" notice(); renderLive();", " notice();"), (".then(() => LiveBar.start(renderLive))", ""),
                ("Results up to ${dateFmt(INDEX.meta.asof)}. Won–lost", f"Results up to {END}. Won–lost"),
                ("<span>Results up to ${dateFmt(INDEX.meta.asof)}.${s.rank", f"<span>Results up to {END}. Match dates are estimated from each tournament's start date.${{s.rank"),
                ("Sources: ESPN, TennisMyLife, Jeff Sackmann tennis_atp and Match Charting Project (both CC BY-NC-SA 4.0).",
                 'Match data by Jeff Sackmann / Tennis Abstract and shot data from the Match Charting Project, both adapted, <a href="https://creativecommons.org/licenses/by-nc-sa/4.0/">CC BY-NC-SA 4.0</a>.'),
                (': p.photo ? "Photo from ESPN." : ""', ': ""'), ("All photo credits", "All credits"))

    n = "tournaments.html"
    P[n] = edit(P[n], n, (".then(() => LiveBar.start())", ""),
                ("up to ${UI.day(META.asof)}. Tournaments go by", f"up to {END}. Match dates are estimated from each tournament's start date. Tournaments go by"),
                ('Sources: ESPN, Jeff Sackmann tennis_atp (CC BY-NC-SA 4.0). <a href="credits.html">Photo credits</a>.', DATA),
                ("<h1>The ${LAST} season</h1><p>${now.length} tournaments.", "<h1>The ${LAST} season to June</h1><p>${now.length} tournaments, up to Roland Garros."),
                ('["1", "Past events"]', '["1", "Other events"]'), ("Top 100 now", "Top 100 in June"))

    n = "predict.html"
    P[n] = cut(P[n], n, '  fetch("api/predictions"', '  $("#foot").innerHTML')
    P[n] = edit(P[n], n, ("todayISO = () => UI.iso(new Date())", 'todayISO = () => D ? D.rank_date : ""'),       # predictions start where the data ends
                ("let D = null, IDX = {}", "let IDX = {}"), ("const { $, esc, surname, cc } = UI,", "let D = null;\nconst { $, esc, surname, cc } = UI,"),
                ("  fromHash();\n  if (S.a === S.b) {", "  S.date = todayISO();\n  fromHash();\n  if (S.a === S.b) {"),
                ("<h1>Predict a match</h1></header>", f'<h1>Predict a match</h1><p class="note">Based on results up to {END}. Later matches and injuries are not included.</p></header>'),
                ("Ratings and form run to the last match in the data (${dateFmt(D.asof)}), for", f"Ratings and form run to {END}, for"),
                ("Sources: ESPN, TennisMyLife, Jeff Sackmann tennis_atp (CC BY-NC-SA 4.0). <a href=\"credits.html\">Photo credits</a>.", DATA),
                ("Run <code>python3 predict_model.py</code> to build its data, then open this page through <code>python3 dashboard/serve.py</code>.", "Reload the page to try again."),
                ("          // tournament, set when coming from the Live page", ""))

    n = "credits.html"
    P[n] = edit(P[n], n, ("<h1>Photo credits</h1>", "<h1>Credits</h1>"), ("<title>Photo credits | Tennis Pro</title>", "<title>Credits | Tennis Pro</title>"),
                ("Most player photos are ESPN headshots. The ones listed here are by photographers who share their work on Wikimedia Commons.",
                 f"""<b>Match data:</b> results, rankings and player details come from Jeff Sackmann / <a href="https://www.tennisabstract.com/">Tennis Abstract</a>, through <a href="https://huggingface.co/datasets/Aneeshers/tennis-sackmann-archive">this archive</a>. Shot types come from the <a href="https://github.com/JeffSackmann/tennis_MatchChartingProject">Match Charting Project</a>. Both are shared under <a href="https://creativecommons.org/licenses/by-nc-sa/4.0/">CC BY-NC-SA 4.0</a>. The data was combined and summarised for this site, and the files in this site's data folder are under the same licence.</p>
    <p class="note"><b>Dates:</b> the data gives the day each tournament started, so the date of each match is an estimate, usually within a day. Davis Cup matches are not included.</p>
    <p class="note"><b>This site</b> is a non-commercial student-style project. It has no link with the ATP, the players or any tournament, and it is not betting advice. The code is on <a href="{repo}">GitHub</a>.</p>
    <h2 style="margin-top:34px">Player photos</h2>
    <p class="note">These are by photographers who share their work on Wikimedia Commons."""))
    P[n] = P[n].replace("non-commercial student-style project", "non-commercial data science project")

    for n, text in P.items():
        (out / n).write_text(text)
    shutil.copy(src / "css" / "site.css", out / "css" / "site.css")
    shutil.copy(src / "js" / "draw.js", out / "js" / "draw.js")
    js = cut((src / "js" / "site.js").read_text(), "site.js", "  // ---- the next four weeks, from ESPN's daily boards", "  // ---- day / night session ----")
    js = edit(js, "site.js", (" upcoming, nextUp,", ""), (" Start the site with <code>python3 dashboard/serve.py</code> and open <a href=\"http://127.0.0.1:8000\">127.0.0.1:8000</a>.", " Reload the page to try again."))
    (out / "js" / "site.js").write_text(js)
    core = (src / "js" / "predict-core.js").read_text()
    core = edit(core, "predict-core.js", ("(the part of ESPN's event id before \"-\")", "(the part of the event id before \"-\")"), ("(ESPN can say", "(a live feed can say"))
    (out / "js" / "predict-core.js").write_text(core)

    for f in sorted((work / "dashboard" / "data").glob("*.json")):
        if f.name == "events.json":                     # only the Live page used it
            continue
        if f.name == "players.json":
            d = json.loads(f.read_text())
            d["meta"]["sources"] = ["Jeff Sackmann / Tennis Abstract (CC BY-NC-SA 4.0)", "Match Charting Project (CC BY-NC-SA 4.0)", "Wikimedia Commons photos: see credits.html"]
            (out / "data" / f.name).write_text(json.dumps(d, separators=(",", ":")))
        else:
            shutil.copy(f, out / "data" / f.name)
    pics = work / "dashboard" / "img" / "players"
    for f in [*pics.glob("*.png"), *pics.glob("small/*.webp"), pics / "credits.json"]:
        shutil.copy(f, out / "img" / "players" / f.relative_to(pics))
    (out / "data" / "LICENSE.txt").write_text(
        "The files in this folder are adapted from data by Jeff Sackmann / Tennis Abstract (https://www.tennisabstract.com/)\n"
        "and the Match Charting Project (https://github.com/JeffSackmann/tennis_MatchChartingProject).\n"
        "Changes: matches were combined, summarised and used to compute ratings; match dates are estimates.\n"
        "Licence: CC BY-NC-SA 4.0, https://creativecommons.org/licenses/by-nc-sa/4.0/ (credit, non-commercial, share alike).\n")
    (out / ".nojekyll").write_text("")                  # serve the files as they are
    files = [f for f in out.rglob("*") if f.is_file()]
    print(f"site: {len(files)} files, {sum(f.stat().st_size for f in files) / 1e6:.1f} MB -> {out}")
