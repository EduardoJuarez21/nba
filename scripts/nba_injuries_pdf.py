#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
nba_injuries_pdf.py

Descarga y parsea el NBA Injury Report (PDF) y genera un JSON consistente para el pipeline.

OUTPUT (JSON):
{
  "league": "nba",
  "day": "YYYY-MM-DD",
  "injury_page_url": "...",
  "injury_report_url": "...",
  "injury_report_filename": "...",
  "injury_report_timestamp_local": "ISO8601" | null,
  "injury_report_timestamp_utc": "ISO8601Z" | null,
  "injuries_unknown": bool,
  "teams_not_submitted": ["Wizards", ...],
  "by_team": { "Lakers": [ {player,pos,status,notes}, ... ], ... },
  "teams": [ {team, not_submitted, injuries:[...]}, ... ]   # compat/legible
}

Notas:
- injuries_unknown = True SOLO si no se pudo obtener/parsear el PDF (no por "NOT YET SUBMITTED").
- Si un equipo tiene "NOT YET SUBMITTED", se agrega a teams_not_submitted.
"""

import json
import os
import re
import sys
from datetime import datetime
from io import BytesIO
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from zoneinfo import ZoneInfo

import requests
from PyPDF2 import PdfReader

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

from nba_utils import versioned_path  # noqa: E402


LEAGUE = os.getenv("LEAGUE", "nba")

# Si no te pasan DAY, usa fecha en NY (porque el Injury Report está “anclado” a Eastern)
DAY = os.getenv("DAY", "").strip()
if not DAY:
    DAY = datetime.now(tz=ZoneInfo("America/New_York")).strftime("%Y-%m-%d")

FIXTURES_PATH = os.getenv(
    "FIXTURES_PATH",
    versioned_path(LEAGUE, "fixtures", "fixtures", DAY)
)
OUT_PATH = os.getenv(
    "OUT_PATH",
    versioned_path(LEAGUE, "injuries", "injuries", DAY)
)

INJURY_PAGE_URL = os.getenv(
    "NBA_INJURY_PAGE",
    "https://official.nba.com/nba-injury-report-2025-26-season/"
)

UA = os.getenv(
    "HTTP_UA",
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/121 Safari/537.36"
)

STATUS_SET = {s.lower() for s in ["Out", "Doubtful", "Questionable", "Probable", "Available"]}
POS_RE = re.compile(r"^(G|F|C|G-F|F-G|F-C|C-F|G/C|C/G|F/C|C/F)$", re.I)

# Tokens de sufijos que aparecen como "Jr.,"
SUFFIX_TOKENS = {"jr.,", "sr.,", "ii,", "iii,", "iv,", "v,"}


NBA_TEAMS = [
    ("Atlanta Hawks", "Hawks"),
    ("Boston Celtics", "Celtics"),
    ("Brooklyn Nets", "Nets"),
    ("Charlotte Hornets", "Hornets"),
    ("Chicago Bulls", "Bulls"),
    ("Cleveland Cavaliers", "Cavaliers"),
    ("Dallas Mavericks", "Mavericks"),
    ("Denver Nuggets", "Nuggets"),
    ("Detroit Pistons", "Pistons"),
    ("Golden State Warriors", "Warriors"),
    ("Houston Rockets", "Rockets"),
    ("Indiana Pacers", "Pacers"),
    ("LA Clippers", "Clippers"),
    ("Los Angeles Lakers", "Lakers"),
    ("Memphis Grizzlies", "Grizzlies"),
    ("Miami Heat", "Heat"),
    ("Milwaukee Bucks", "Bucks"),
    ("Minnesota Timberwolves", "Timberwolves"),
    ("New Orleans Pelicans", "Pelicans"),
    ("New York Knicks", "Knicks"),
    ("Oklahoma City Thunder", "Thunder"),
    ("Orlando Magic", "Magic"),
    ("Philadelphia 76ers", "76ers"),
    ("Phoenix Suns", "Suns"),
    ("Portland Trail Blazers", "Trail Blazers"),
    ("Sacramento Kings", "Kings"),
    ("San Antonio Spurs", "Spurs"),
    ("Toronto Raptors", "Raptors"),
    ("Utah Jazz", "Jazz"),
    ("Washington Wizards", "Wizards"),
]


def _norm_phrase(s: str) -> str:
    s = s.lower()
    s = re.sub(r"[^\w\s]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _build_team_alias_map() -> Dict[str, str]:
    """
    alias(normalized) -> canonical nickname (como sale en fixtures: 'Lakers', 'Trail Blazers', etc.)
    """
    alias_to_team: Dict[str, str] = {}
    for full, nick in NBA_TEAMS:
        aliases = {full, nick, nick.split()[-1]}
        for a in aliases:
            alias_to_team[_norm_phrase(a)] = nick
    return alias_to_team


ALIAS_TO_TEAM = _build_team_alias_map()


def _read_fixtures_teams(fixtures_path: str) -> List[str]:
    """
    Regresa la lista de equipos que juegan ese día (según fixtures).
    Si no existe o no se puede leer, regresa lista vacía.
    """
    p = Path(fixtures_path)
    if not p.exists():
        return []
    try:
        fx = json.loads(p.read_text(encoding="utf-8"))
        teams = set()
        if isinstance(fx, list):
            for it in fx:
                if isinstance(it, dict):
                    h = it.get("home")
                    a = it.get("away")
                    if h:
                        teams.add(str(h))
                    if a:
                        teams.add(str(a))
        return sorted(teams)
    except Exception:
        return []


def _find_pdf_links(html: str) -> List[str]:
    """
    Extrae links a PDFs Injury-Report_*.pdf soportando comillas simples/dobles.
    """
    links = re.findall(
        r"""href\s*=\s*["']([^"']*Injury-Report_[^"']+\.pdf)["']""",
        html,
        flags=re.I,
    )
    seen = set()
    out = []
    for u in links:
        if u not in seen:
            seen.add(u)
            out.append(u)
    return out


def _parse_filename_ts_local_and_utc(filename: str) -> Tuple[Optional[str], Optional[str]]:
    """
    Injury-Report_YYYY-MM-DD_HH_MMAM.pdf -> dt local NY + dt UTC
    """
    m = re.search(r"Injury-Report_(\d{4}-\d{2}-\d{2})_(\d{2})_(\d{2})(AM|PM)\.pdf", filename, flags=re.I)
    if not m:
        return None, None
    d, hh, mm, ap = m.group(1), int(m.group(2)), int(m.group(3)), m.group(4).upper()
    if ap == "PM" and hh != 12:
        hh += 12
    if ap == "AM" and hh == 12:
        hh = 0

    tz_ny = ZoneInfo("America/New_York")
    dt_local = datetime.fromisoformat(d).replace(hour=hh, minute=mm, second=0, microsecond=0, tzinfo=tz_ny)
    dt_utc = dt_local.astimezone(ZoneInfo("UTC"))
    return dt_local.isoformat(), dt_utc.replace(tzinfo=ZoneInfo("UTC")).isoformat().replace("+00:00", "Z")


def _pick_best_pdf_url(urls: List[str], day: str) -> Optional[str]:
    """
    1) si hay un PDF que contiene Injury-Report_{day}_..., úsalo
    2) si no, toma el más reciente por timestamp en filename
    """
    if not urls:
        return None

    for u in urls:
        if f"Injury-Report_{day}_" in u:
            return u

    def key(u: str) -> Tuple[int, str]:
        fn = u.split("/")[-1]
        _, ts_utc = _parse_filename_ts_local_and_utc(fn)
        if ts_utc is None:
            return (0, u)
        return (1, ts_utc)

    urls_sorted = sorted(urls, key=key)
    return urls_sorted[-1]


def _http_get(url: str) -> str:
    r = requests.get(url, headers={"User-Agent": UA}, timeout=30)
    r.raise_for_status()
    return r.text


def _download_pdf(url: str) -> bytes:
    r = requests.get(url, headers={"User-Agent": UA}, timeout=60)
    r.raise_for_status()
    return r.content


def _is_suffix(tok: str) -> bool:
    return tok.strip().lower() in SUFFIX_TOKENS


def _is_player_start(tokens: List[str], i: int) -> Tuple[bool, List[str]]:
    """
    Detecta:
    - "Brown," (token termina con coma)
    - "Harper" + "Jr.," (sufijo como token aparte)
    """
    tok = tokens[i]
    if tok.endswith(",") and "," in tok and not _is_suffix(tok):
        return True, [tok]
    if i + 1 < len(tokens) and _is_suffix(tokens[i + 1]) and tokens[i + 1].endswith(","):
        return True, [tok, tokens[i + 1]]
    return False, []


def _parse_pdf(pdf_bytes: bytes) -> Tuple[Dict[str, List[dict]], List[str]]:
    """
    Regresa:
      by_team: team -> [injuries...]
      teams_not_submitted: [team...]
    """
    reader = PdfReader(BytesIO(pdf_bytes))
    toks: List[str] = []
    for pg in reader.pages:
        txt = pg.extract_text() or ""
        for ln in txt.splitlines():
            ln = ln.strip()
            if ln:
                toks.append(ln)

    by_team_full: Dict[str, List[dict]] = {nick: [] for _, nick in NBA_TEAMS}
    teams_not_submitted = set()

    cur_team: Optional[str] = None
    i = 0
    while i < len(toks):
        found_team = None
        found_n = 0
        for n in (3, 2, 1):
            if i + n <= len(toks):
                phrase = _norm_phrase(" ".join(toks[i:i + n]))
                if phrase in ALIAS_TO_TEAM:
                    found_team = ALIAS_TO_TEAM[phrase]
                    found_n = n
                    break
        if found_team:
            cur_team = found_team
            i += found_n
            continue

        if toks[i].upper() == "NOT" and i + 2 < len(toks) and toks[i + 1].upper() == "YET" and toks[i + 2].upper() == "SUBMITTED":
            if cur_team:
                teams_not_submitted.add(cur_team)
            i += 3
            continue

        if toks[i] == "Injury" and i + 1 < len(toks) and toks[i + 1].startswith("Report"):
            i += 1
            continue

        ok, name_prefix = _is_player_start(toks, i)
        if ok and cur_team:
            name_parts = list(name_prefix)
            i += len(name_prefix)

            position = None
            status = None

            while i < len(toks):
                t = toks[i].strip()
                t_norm = t.lower()

                if t_norm in STATUS_SET:
                    status = t
                    i += 1
                    break

                if POS_RE.match(t):
                    position = position or t
                    i += 1
                    continue

                ok2, _ = _is_player_start(toks, i)
                if ok2:
                    break

                maybe_team = None
                for n in (3, 2, 1):
                    if i + n <= len(toks):
                        ph = _norm_phrase(" ".join(toks[i:i + n]))
                        if ph in ALIAS_TO_TEAM:
                            maybe_team = ALIAS_TO_TEAM[ph]
                            break
                if maybe_team:
                    break

                name_parts.append(t)
                i += 1

            if status is None:
                j = i
                while j < min(len(toks), i + 6):
                    if toks[j].strip().lower() in STATUS_SET:
                        status = toks[j].strip()
                        for k in range(i, j):
                            if POS_RE.match(toks[k].strip()):
                                position = position or toks[k].strip()
                        i = j + 1
                        break
                    j += 1
            if status is None:
                continue

            if i < len(toks) and POS_RE.match(toks[i].strip()):
                position = position or toks[i].strip()
                i += 1

            notes: List[str] = []
            while i < len(toks):
                if toks[i].lower() == "page" and i + 2 < len(toks) and toks[i + 1].isdigit() and toks[i + 2].lower() == "of":
                    break
                if toks[i] == "Injury" and i + 1 < len(toks) and toks[i + 1].startswith("Report"):
                    break

                maybe_team = None
                for n in (3, 2, 1):
                    if i + n <= len(toks):
                        ph = _norm_phrase(" ".join(toks[i:i + n]))
                        if ph in ALIAS_TO_TEAM:
                            maybe_team = ALIAS_TO_TEAM[ph]
                            break
                if maybe_team:
                    break

                if toks[i].upper() == "NOT" and i + 2 < len(toks) and toks[i + 1].upper() == "YET" and toks[i + 2].upper() == "SUBMITTED":
                    break

                ok3, _ = _is_player_start(toks, i)
                if ok3:
                    break

                notes.append(toks[i])
                i += 1

            player = " ".join(name_parts)
            player = re.sub(r"\s+,", ",", player).strip()

            notes_txt = " ".join(notes)
            notes_txt = re.sub(r"(\w+)-\s+(\w+)", r"\1-\2", notes_txt)
            notes_txt = re.sub(r"\s+", " ", notes_txt).strip()

            by_team_full[cur_team].append({
                "player": player,
                "pos": position,
                "status": status.title(),
                "notes": notes_txt,
            })
            continue

        i += 1

    by_team = {t: v for t, v in by_team_full.items() if v}
    return by_team, sorted(teams_not_submitted)


def main() -> None:
    fixtures_teams = _read_fixtures_teams(FIXTURES_PATH)
    allowed_set = set(fixtures_teams) if fixtures_teams else set()

    out = {
        "league": LEAGUE,
        "day": DAY,
        "injury_page_url": INJURY_PAGE_URL,
        "injury_report_url": None,
        "injury_report_filename": None,
        "injury_report_timestamp_local": None,
        "injury_report_timestamp_utc": None,
        "injuries_unknown": True,
        "teams_not_submitted": [],
        "by_team": {},
        "teams": [],
    }

    try:
        html = _http_get(INJURY_PAGE_URL)
        links = _find_pdf_links(html)
        pdf_url = _pick_best_pdf_url(links, DAY)

        if not pdf_url:
            raise RuntimeError("No se encontró link al Injury-Report_*.pdf en la página.")

        if pdf_url.startswith("/"):
            base = "https://official.nba.com"
            pdf_url = base.rstrip("/") + pdf_url

        pdf_bytes = _download_pdf(pdf_url)

        by_team, teams_not_submitted = _parse_pdf(pdf_bytes)

        if allowed_set:
            by_team = {t: by_team.get(t, []) for t in sorted(allowed_set)}
            teams_not_submitted = sorted([t for t in teams_not_submitted if t in allowed_set])

        fn = pdf_url.split("/")[-1]
        ts_local, ts_utc = _parse_filename_ts_local_and_utc(fn)

        out.update({
            "injury_report_url": pdf_url,
            "injury_report_filename": fn,
            "injury_report_timestamp_local": ts_local,
            "injury_report_timestamp_utc": ts_utc,
            "injuries_unknown": False,
            "teams_not_submitted": teams_not_submitted,
            "by_team": by_team,
        })

        teams_list = []
        for team in sorted(by_team.keys()):
            teams_list.append({
                "team": team,
                "not_submitted": team in set(teams_not_submitted),
                "injuries": by_team.get(team, []),
            })
        out["teams"] = teams_list

    except Exception as e:
        if allowed_set:
            out["by_team"] = {t: [] for t in sorted(allowed_set)}
            out["teams"] = [{"team": t, "not_submitted": False, "injuries": []} for t in sorted(allowed_set)]
        out["injuries_unknown"] = True
        out["error"] = str(e)

    Path(OUT_PATH).parent.mkdir(parents=True, exist_ok=True)
    Path(OUT_PATH).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[OK] injuries -> {OUT_PATH} | unknown={out['injuries_unknown']} | teams_not_submitted={len(out.get('teams_not_submitted', []))}")


if __name__ == "__main__":
    main()
