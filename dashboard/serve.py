#!/usr/bin/env python3
"""Serve the Tennis Pro dashboard + a small ESPN scoreboard proxy.

    python3 serve.py            -> http://127.0.0.1:8000
    python3 serve.py 8765

Why a proxy: ESPN's scoreboard API does not reliably send the CORS header browsers need, so the
live page can't always call ESPN directly. The page asks /api/scoreboard on this server instead;
the server fetches ESPN (cached 15 s) and returns the JSON.
"""
import functools
import http.server
import json
import re
import sys
import threading
import time
import urllib.parse
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
ESPN = "https://site.api.espn.com/apis/site/v2/sports/tennis/{tour}/scoreboard"
TTL = 15
_cache, _lock = {}, threading.Lock()


def scoreboard(tour, dates):
    key = (tour, dates)
    with _lock:
        hit = _cache.get(key)
        if hit and time.time() - hit[0] < TTL:
            return hit[1]
    url = ESPN.format(tour=tour) + (f"?dates={dates}" if dates else "")
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0", "Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=20) as r:
        body = r.read()
    json.loads(body)  # make sure it's JSON before caching
    with _lock:
        _cache[key] = (time.time(), body)
    return body


# ---- live point score (15/30/40) from API-Tennis: ESPN does not publish it ----
# Key: env var API_TENNIS_KEY, or a one-line file dashboard/.api_tennis_key
API_TENNIS = "https://api.api-tennis.com/tennis/?method=get_livescore&APIkey={key}"
PTS_TTL = 8
_pts = {"t": 0, "body": None}


def api_tennis_key():
    import os
    k = os.environ.get("API_TENNIS_KEY", "").strip()
    f = HERE / ".api_tennis_key"
    if not k and f.exists():
        k = f.read_text().strip()
    return k


def side(v):
    return 1 if v == "First Player" else 2 if v == "Second Player" else None


# ---- live point score from Apify (Sofascore tennis scraper), used instead of API-Tennis when a token is set ----
# Token: env var APIFY_TOKEN, or a one-line file dashboard/.apify_token
# Cost control: the Actor charges per match returned (about $0.0025), so each run asks only for live singles on one
# tour, results are cached for APIFY_TTL seconds, only one run happens at a time, and runs per day are capped.
APIFY_ACTOR = "wR8jEeG9m60TOH2eS"  # incognito_mode/sofascore-tennis-scraper
APIFY_URL = f"https://api.apify.com/v2/acts/{APIFY_ACTOR}/run-sync-get-dataset-items"
APIFY_TTL = 60
APIFY_MAX_RUNS_PER_DAY = 300
_apify = {"t": {}, "body": {}, "day": "", "runs": 0}
_apify_lock = threading.Lock()


def apify_token():
    import os
    k = os.environ.get("APIFY_TOKEN", "").strip()
    f = HERE / ".apify_token"
    if not k and f.exists():
        k = f.read_text().strip()
    return k


def _servers(it):
    """(server of the current game, server of the next point) as 1/2, from who served first and games played.
    A tiebreak counts as one game; inside it serve alternates every two points."""
    first, sets = str(it.get("firstToServe")), it.get("sets") or []
    if first not in ("1", "2") or not sets:
        return None, None
    first = int(first)
    games = sum((s.get("player1") or 0) + (s.get("player2") or 0) for s in sets)
    g = first if games % 2 == 0 else 3 - first
    a, b = sets[-1].get("player1") or 0, sets[-1].get("player2") or 0
    tb_at = 3 if "next gen" in str(it.get("eventName") or "").lower() else 6
    cp = it.get("currentPoint") or {}
    pa, pb = str(cp.get("player1", "")), str(cp.get("player2", ""))
    if a == b == tb_at and pa.isdigit() and pb.isdigit():
        k = int(pa) + int(pb)
        return g, g if ((k + 1) // 2) % 2 == 0 else 3 - g
    return g, g


def apify_points(tour, token):
    with _apify_lock:
        now = time.time()
        hit = _apify["body"].get(tour)
        if hit and now - _apify["t"].get(tour, 0) < APIFY_TTL:
            return hit
        day = time.strftime("%Y-%m-%d")
        if _apify["day"] != day:
            _apify.update(day=day, runs=0)
        if _apify["runs"] >= APIFY_MAX_RUNS_PER_DAY:
            if hit:
                return hit
            raise RuntimeError(f"daily cap of {APIFY_MAX_RUNS_PER_DAY} Apify runs reached")
        _apify["runs"] += 1
        payload = json.dumps({"liveOnly": True, "tours": [tour], "matchType": "singles", "maxItems": 40,
                              "matchDetails": [], "playerProfiles": False}).encode()
        req = urllib.request.Request(APIFY_URL, data=payload, method="POST",
                                     headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=90) as r:
            items = json.loads(r.read())
        if not isinstance(items, list):
            raise RuntimeError(str((items or {}).get("error", {}).get("message") or "Apify returned no data")[:200])
        out = []
        for it in items:
            cp = it.get("currentPoint") or {}
            game = [str(cp.get("player1", "")).strip(), str(cp.get("player2", "")).strip()] if cp else None
            gs, ps = _servers(it)
            out.append({"p1": (it.get("player1") or {}).get("name") or "", "p2": (it.get("player2") or {}).get("name") or "",
                        "status": (it.get("status") or {}).get("description") or "", "game": game,
                        "serve": ps, "game_serve": gs})
        body = json.dumps({"enabled": True, "source": "apify", "matches": out}).encode()
        _apify["t"][tour], _apify["body"][tour] = now, body
        return body


def points(tour="atp"):
    tok = apify_token()
    if tok:
        return apify_points(tour, tok)
    key = api_tennis_key()
    if not key:
        return json.dumps({"enabled": False, "matches": []}).encode()
    with _lock:
        if _pts["body"] and time.time() - _pts["t"] < PTS_TTL:
            return _pts["body"]
    req = urllib.request.Request(API_TENNIS.format(key=urllib.parse.quote(key)), headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=20) as r:
        d = json.loads(r.read())
    if not d.get("success"):
        res = d.get("result")
        msg = res[0].get("msg") if isinstance(res, list) and res and isinstance(res[0], dict) else None
        raise RuntimeError(str(msg or d.get("error") or "API-Tennis returned no data")[:200])
    out = []
    for m in d.get("result") or []:
        g = [x.strip() for x in (m.get("event_game_result") or "").split("-")]
        out.append({
            "p1": m.get("event_first_player") or "", "p2": m.get("event_second_player") or "",
            "type": m.get("event_type_type") or "", "status": m.get("event_status") or "",
            "game": g if len(g) == 2 else None, "serve": side(m.get("event_serve")),
        })
    body = json.dumps({"enabled": True, "matches": out}).encode()
    with _lock:
        _pts.update(t=time.time(), body=body)
    return body


# ---- prediction log: pre-match predictions from live.html, scored when the match ends ----
# A prediction is only accepted while the match has not started, and is never overwritten,
# so the track record can't be improved after the fact.
LOG = HERE / "predictions_log.json"
_log_lock = threading.Lock()
SURF = {"Hard", "Clay", "Grass"}


def _load_log():
    try:
        return json.loads(LOG.read_text())
    except (FileNotFoundError, ValueError):
        return []


def _save_log(rows):
    tmp = LOG.with_suffix(".tmp")
    tmp.write_text(json.dumps(rows, indent=1))
    tmp.replace(LOG)


def _s(v, n):
    return str(v)[:n] if v is not None else ""


def _ts(s):
    from datetime import datetime
    return datetime.fromisoformat(str(s).replace("Z", "+00:00")).timestamp()


def log_predictions(body):
    now = time.time()
    added = scored = 0
    with _log_lock:
        rows = _load_log()
        by_id = {r["id"]: r for r in rows}
        for p in body.get("predict") or []:
            mid = _s(p.get("id"), 40)
            try:
                start, pa = _ts(p["start"]), float(p["p_a"])
            except (KeyError, ValueError, TypeError):
                continue
            ok = (re.fullmatch(r"[\w-]{1,40}", mid) and mid not in by_id and 0 <= pa <= 1
                  and start > now - 300  # must be logged before the match starts (5 min clock slack)
                  and p.get("surface") in SURF and p.get("bo") in (3, 5)
                  and all(re.fullmatch(r"\d{1,9}", _s(p.get(k, {}).get("id"), 12)) for k in ("a", "b")))
            if not ok:
                continue
            r = {"id": mid, "event": _s(p.get("event"), 80), "round": _s(p.get("round"), 40), "start": _s(p["start"], 30),
                 "logged": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(now)),
                 "a": {"id": p["a"]["id"], "name": _s(p["a"].get("name"), 60)},
                 "b": {"id": p["b"]["id"], "name": _s(p["b"].get("name"), 60)},
                 "p_a": round(pa, 4), "surface": p["surface"], "bo": p["bo"], "model_asof": _s(p.get("model_asof"), 10),
                 "winner": None, "score": None, "status": None}
            rows.append(r); by_id[mid] = r; added += 1
        for x in body.get("result") or []:
            r = by_id.get(_s(x.get("id"), 40))
            if r and r["winner"] is None and x.get("winner") in ("a", "b"):
                r.update(winner=x["winner"], score=_s(x.get("score"), 40), status=_s(x.get("status"), 20))
                scored += 1
        if added or scored:
            _save_log(rows)
    return {"added": added, "scored": scored}


class Handler(http.server.SimpleHTTPRequestHandler):
    def do_POST(self):
        if urllib.parse.urlparse(self.path).path != "/api/predictions":
            return self._json(404, b'{"error":"not found"}')
        n = int(self.headers.get("Content-Length") or 0)
        if n <= 0 or n > 200_000:
            return self._json(400, b'{"error":"bad length"}')
        try:
            body = json.loads(self.rfile.read(n))
            assert isinstance(body, dict)
        except Exception:
            return self._json(400, b'{"error":"bad json"}')
        self._json(200, json.dumps(log_predictions(body)).encode())

    def do_GET(self):
        u = urllib.parse.urlparse(self.path)
        if u.path == "/api/predictions":
            with _log_lock:
                return self._json(200, json.dumps(_load_log()).encode())
        if u.path == "/predictions_log.json":
            return self._json(404, b'{"error":"use /api/predictions"}')
        if any(part.startswith(".") for part in u.path.split("/")):  # never serve key files (.apify_token etc.)
            return self._json(404, b'{"error":"not found"}')
        if u.path == "/api/points":
            tour = (urllib.parse.parse_qs(u.query).get("tour") or ["atp"])[0]
            if tour not in ("atp", "wta"):
                return self._json(400, b'{"error":"bad tour"}')
            try:
                return self._json(200, points(tour))
            except Exception as e:
                src = "Apify" if apify_token() else "API-Tennis"
                return self._json(502, json.dumps({"enabled": True, "error": f"{src} request failed: {e}"}).encode())
        if u.path != "/api/scoreboard":
            return super().do_GET()
        q = urllib.parse.parse_qs(u.query)
        tour = (q.get("tour") or ["atp"])[0]
        dates = (q.get("dates") or [""])[0]
        if tour not in ("atp", "wta") or (dates and not re.fullmatch(r"\d{8}", dates)):
            return self._json(400, b'{"error":"bad tour or dates"}')
        try:
            self._json(200, scoreboard(tour, dates))
        except Exception as e:  # ESPN down / no network
            self._json(502, json.dumps({"error": f"ESPN request failed: {e}"}).encode())

    def end_headers(self):
        # always revalidate pages/scripts so edits show up on a normal reload
        if not self.path.startswith("/img/"):
            self.send_header("Cache-Control", "no-cache")
        super().end_headers()

    def _json(self, code, body):
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, fmt, *args):  # quiet: only log errors
        if args and str(args[1])[:1] in "45":
            super().log_message(fmt, *args)


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8000
    http.server.ThreadingHTTPServer.request_queue_size = 128   # the default of 5 drops connections when a page asks for many photos at once
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", port), functools.partial(Handler, directory=str(HERE)))
    print(f"Tennis Pro running at http://127.0.0.1:{port}  (dashboard: /index.html, live: /live.html) - Ctrl+C to stop")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
