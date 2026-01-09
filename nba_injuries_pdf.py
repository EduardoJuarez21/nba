import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

import requests
from PyPDF2 import PdfReader

from nba_utils import versioned_path

LEAGUE = os.getenv("LEAGUE", "nba")
DAY = os.getenv("DAY", "").strip()
if not DAY:
    raise SystemExit("Falta DAY en .env (YYYY-MM-DD)")

INJURY_PAGE_URL = os.getenv(
    "NBA_INJURY_PAGE_URL",
    "https://official.nba.com/nba-injury-report-2025-26-season/",
)
FIXTURES_PATH = os.getenv("FIXTURES_PATH", versioned_path(LEAGUE, "fixtures", "fixtures", DAY))
DEFAULT_PATH = versioned_path(LEAGUE, "injuries", "injuries", DAY)
OUT_PATH = os.getenv("OUT_PATH_INJURIES", DEFAULT_PATH)

CACHE_DIR = Path(os.getenv("NBA_INJURY_CACHE_DIR", "./cache/nba_injuries"))
CACHE_DIR.mkdir(parents=True, exist_ok=True)

STATUSES = {"OUT", "DOUBTFUL", "QUESTIONABLE", "PROBABLE", "AVAILABLE"}
DEBUG_INJ = True
DEBUG_MAX_LINES = int(os.getenv("NBA_INJURY_DEBUG_LINES", "80"))


def _read_fixtures(path: str) -> List[Dict[str, Any]]:
    if not Path(path).is_file():
        return []
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _find_pdf_url(html: str) -> Tuple[str | None, str | None]:
    links = re.findall(r'href="([^"]*Injury-Report_[^"]+\.pdf)"', html, re.IGNORECASE)
    if not links:
        return None, None
    best = None
    best_dt = None
    for url in links:
        fname = url.split("/")[-1]
        m = re.search(r"Injury-Report_(\d{4}-\d{2}-\d{2})_(\d{2})_(\d{2})(AM|PM)\.pdf", fname, re.IGNORECASE)
        if not m:
            continue
        date_str, hh, mm, ampm = m.group(1), m.group(2), m.group(3), m.group(4).upper()
        hour = int(hh)
        minute = int(mm)
        if ampm == "PM" and hour != 12:
            hour += 12
        if ampm == "AM" and hour == 12:
            hour = 0
        try:
            dt = datetime.fromisoformat(f"{date_str}T{hour:02d}:{minute:02d}:00").replace(tzinfo=timezone.utc)
        except Exception:
            continue
        if best_dt is None or dt > best_dt:
            best_dt = dt
            best = url
    if best_dt:
        return best, best_dt.isoformat().replace("+00:00", "Z")
    return links[0], None


def _normalize(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").strip().lower())


def _parse_pdf(pdf_path: Path, team_names: List[str]) -> Dict[str, List[Dict[str, Any]]]:
    reader = PdfReader(str(pdf_path))
    lines: List[str] = []
    for page in reader.pages:
        text = page.extract_text() or ""
        lines.extend(text.splitlines())
    if DEBUG_INJ:
        dump_path = CACHE_DIR / f"{pdf_path.stem}_text.txt"
        dump_path.write_text("\n".join(lines), encoding="utf-8")
        print(f"[injury_debug] pdf={pdf_path.name} lines={len(lines)} dump={dump_path}")
        for idx, line in enumerate(lines[:DEBUG_MAX_LINES], 1):
            print(f"[injury_debug] {idx:03d} {line}")

    team_map = { _normalize(t): t for t in team_names }
    team_keys = sorted(team_map.keys(), key=len, reverse=True)

    injuries: Dict[str, List[Dict[str, Any]]] = {t: [] for t in team_names}

    for raw in lines:
        line = _normalize(raw)
        if not line:
            continue
        status = None
        for st in STATUSES:
            if line.endswith(st.lower()):
                status = st
                break
        if not status:
            continue

        team_match = None
        for key in team_keys:
            if line.startswith(key + " "):
                team_match = team_map[key]
                rest = raw[len(team_match):].strip()
                break
        if not team_match:
            continue

        parts = re.split(r"\s{2,}", rest)
        parts = [p.strip() for p in parts if p.strip()]
        if len(parts) < 2:
            continue

        player = parts[0]
        reason = " ".join(parts[1:-1]).strip()
        injuries[team_match].append(
            {
                "player": player,
                "status": status,
                "reason": reason,
            }
        )

    if DEBUG_INJ:
        total = sum(len(v) for v in injuries.values())
        print(f"[injury_debug] parsed_items={total}")

    return injuries


def main() -> None:
    fixtures = _read_fixtures(FIXTURES_PATH)
    team_names = []
    for fx in fixtures:
        if fx.get("home"):
            team_names.append(fx["home"])
        if fx.get("away"):
            team_names.append(fx["away"])
    team_names = sorted(set(team_names))

    injuries_unknown = False
    pdf_url = None
    ts_utc = None

    try:
        html = requests.get(INJURY_PAGE_URL, timeout=20).text
        pdf_url, ts_utc = _find_pdf_url(html)
    except Exception:
        pdf_url = None

    injuries = {t: [] for t in team_names}
    if not pdf_url:
        injuries_unknown = True
    else:
        if pdf_url.startswith("/"):
            pdf_url = "https://official.nba.com" + pdf_url
        pdf_name = pdf_url.split("/")[-1]
        pdf_path = CACHE_DIR / pdf_name
        if not pdf_path.is_file():
            r = requests.get(pdf_url, timeout=30)
            if r.status_code >= 400:
                injuries_unknown = True
            else:
                pdf_path.write_bytes(r.content)
        if pdf_path.is_file() and not injuries_unknown:
            injuries = _parse_pdf(pdf_path, team_names)
        else:
            injuries_unknown = True

    out = {
        "injury_report_url": pdf_url,
        "injury_report_timestamp_utc": ts_utc,
        "injuries_unknown": injuries_unknown,
        "teams": injuries,
    }

    Path(OUT_PATH).parent.mkdir(parents=True, exist_ok=True)
    Path(OUT_PATH).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"OK -> {OUT_PATH} (teams={len(team_names)})")


if __name__ == "__main__":
    main()
