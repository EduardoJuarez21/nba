import json
import os
import re
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path
from typing import Any, Dict, List, Tuple, Optional, Set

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

# Opcional: si quieres forzar un PDF local (debug)
LOCAL_PDF_PATH = os.getenv("NBA_INJURY_PDF_LOCAL_PATH", "").strip()

FIXTURES_PATH = os.getenv("FIXTURES_PATH", versioned_path(LEAGUE, "fixtures", "fixtures", DAY))
DEFAULT_PATH = versioned_path(LEAGUE, "injuries", "injuries", DAY)
OUT_PATH = os.getenv("OUT_PATH_INJURIES", DEFAULT_PATH)

STATUSES = {"OUT", "DOUBTFUL", "QUESTIONABLE", "PROBABLE", "AVAILABLE"}

DEBUG_INJ = os.getenv("NBA_INJURY_DEBUG", "0").strip() in {"1", "true", "TRUE", "yes", "YES"}
DEBUG_MAX_TOKENS = int(os.getenv("NBA_INJURY_DEBUG_TOKENS", "180"))

# Tokens de sufijo que aparecen pegados a la coma en el PDF (ej: "Jr.,")
_LASTNAME_SUFFIX_RE = re.compile(r"^(JR\.|SR\.|II|III|IV|V)\,$", re.IGNORECASE)

# Matchup token como "LAL@WAS"
_MATCHUP_RE = re.compile(r"^[A-Z]{2,4}@{1}[A-Z]{2,4}$")

# Aliases para detectar equipos completos en el PDF, pero guardar por "nickname" (tu llave interna).
# Nota: mantenlo en sync con los nombres que usas en fixtures (Hawks, Lakers, Trail Blazers, etc.)
TEAM_FULL_ALIASES: Dict[str, List[str]] = {
    "Hawks": ["Atlanta Hawks"],
    "Celtics": ["Boston Celtics"],
    "Nets": ["Brooklyn Nets"],
    "Hornets": ["Charlotte Hornets"],
    "Bulls": ["Chicago Bulls"],
    "Cavaliers": ["Cleveland Cavaliers"],
    "Mavericks": ["Dallas Mavericks"],
    "Nuggets": ["Denver Nuggets"],
    "Pistons": ["Detroit Pistons"],
    "Warriors": ["Golden State Warriors"],
    "Rockets": ["Houston Rockets"],
    "Pacers": ["Indiana Pacers"],
    "Clippers": ["LA Clippers", "Los Angeles Clippers"],
    "Lakers": ["Los Angeles Lakers"],
    "Grizzlies": ["Memphis Grizzlies"],
    "Heat": ["Miami Heat"],
    "Bucks": ["Milwaukee Bucks"],
    "Timberwolves": ["Minnesota Timberwolves"],
    "Pelicans": ["New Orleans Pelicans"],
    "Knicks": ["New York Knicks"],
    "Thunder": ["Oklahoma City Thunder"],
    "Magic": ["Orlando Magic"],
    "76ers": ["Philadelphia 76ers"],
    "Suns": ["Phoenix Suns"],
    "Trail Blazers": ["Portland Trail Blazers"],
    "Kings": ["Sacramento Kings"],
    "Spurs": ["San Antonio Spurs"],
    "Raptors": ["Toronto Raptors"],
    "Jazz": ["Utah Jazz"],
    "Wizards": ["Washington Wizards"],
}


def _read_fixtures(path: str) -> List[Dict[str, Any]]:
    p = Path(path)
    if not p.is_file():
        return []
    return json.loads(p.read_text(encoding="utf-8"))


def _find_pdf_url(html: str) -> Tuple[Optional[str], Optional[str]]:
    """
    Regresa (url_pdf, timestamp_utc_iso_z) del reporte más reciente encontrado en la página.

    La página de NBA cambia de markup con frecuencia, por eso:
      - buscamos links con comillas simples o dobles
      - también buscamos URLs sueltas dentro de scripts/JSON
    """
    html = (html or "").replace("&amp;", "&")

    # 1) href='...pdf' / href="...pdf"
    href_links = re.findall(r"""href=['"]([^'"]+\.pdf)['"]""", html, re.IGNORECASE)

    # 2) URLs "sueltas" dentro del HTML / JS
    loose_links = re.findall(
        r"""(https?://[^\s"'<>]+\.pdf|/[^\s"'<>]+\.pdf)""",
        html,
        re.IGNORECASE,
    )

    links = []
    for u in (href_links + loose_links):
        if "Injury-Report_" in u or "injury-report_" in u:
            links.append(u)

    # unique (preserva orden)
    seen = set()
    links = [u for u in links if not (u in seen or seen.add(u))]

    if not links:
        return None, None

    best_url: Optional[str] = None
    best_dt: Optional[datetime] = None

    for url in links:
        fname = url.split("/")[-1]
        m = re.search(
            r"Injury-Report_(\d{4}-\d{2}-\d{2})_(\d{2})_(\d{2})(AM|PM)\.pdf",
            fname,
            re.IGNORECASE,
        )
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
            best_url = url

    if best_url and best_dt:
        return best_url, best_dt.isoformat().replace("+00:00", "Z")

    # Fallback: el primero que encontramos
    return links[0], None


def _normalize(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").strip().lower())


def _split_team_tokens(team: str) -> List[str]:
    return [t for t in _normalize(team).split(" ") if t]


def _match_team_at(
    tokens_norm: List[str],
    idx: int,
    team_tokens: List[List[str]],
    team_map: Dict[str, str],
) -> Tuple[Optional[str], int]:
    """
    Si tokens_norm[idx:idx+n] coincide con algún alias/nombre de equipo, regresa (team_key_interna, idx_end)
    """
    for tks in team_tokens:
        end = idx + len(tks)
        if end > len(tokens_norm):
            continue
        if tokens_norm[idx:end] == tks:
            key = " ".join(tks)
            return team_map.get(key), end
    return None, idx


def _extract_pdf_tokens(pdf_bytes: bytes, pdf_name: str) -> List[str]:
    """
    El PDF de NBA suele venir como palabras separadas por saltos de línea al hacer extract_text().
    Por eso aquí devolvemos una lista de tokens palabra-por-palabra (no líneas completas).
    """
    reader = PdfReader(BytesIO(pdf_bytes))
    tokens: List[str] = []
    for page in reader.pages:
        text = page.extract_text() or ""
        tokens.extend([t.strip() for t in text.splitlines() if t and t.strip()])

    if DEBUG_INJ:
        print(f"[injury_debug] pdf={pdf_name} tokens={len(tokens)}")
        for idx, tok in enumerate(tokens[:DEBUG_MAX_TOKENS], 1):
            print(f"[injury_debug] {idx:03d} {tok}")

    return tokens


def _is_suffix_token(tok: str) -> bool:
    # Ej: "Jr.," "III," "II,"
    return bool(_LASTNAME_SUFFIX_RE.match(tok))


def _build_team_alias_index(team_names: List[str]) -> Tuple[List[List[str]], Dict[str, str]]:
    """
    Construye:
      - team_token_lists: listas de tokens (ordenadas por longitud desc) para matching
      - team_map: "joined_tokens" -> team_key_interna (tu nombre corto del fixture)
    """
    alias_to_team: Dict[str, str] = {}

    for short in team_names:
        alias_to_team[_normalize(short)] = short
        for full in TEAM_FULL_ALIASES.get(short, []):
            alias_to_team[_normalize(full)] = short

    team_token_lists = sorted([_split_team_tokens(alias) for alias in alias_to_team.keys()], key=len, reverse=True)

    # team_map necesita llaves como "joined tokens"
    joined_map = {" ".join(_split_team_tokens(alias)): alias_to_team[alias] for alias in alias_to_team.keys()}

    return team_token_lists, joined_map


def _parse_pdf(
    pdf_bytes: bytes,
    pdf_name: str,
    team_names: List[str],
) -> Tuple[Dict[str, List[Dict[str, Any]]], Set[str]]:
    """
    Regresa:
      - injuries_by_team: { "Lakers": [ {player, status, reason}, ... ], ... }
      - teams_not_submitted: set de equipos que aparecen como "NOT YET SUBMITTED"
    """
    tokens = _extract_pdf_tokens(pdf_bytes, pdf_name)
    tokens_norm = [_normalize(t) for t in tokens]

    team_token_lists, team_map = _build_team_alias_index(team_names)
    status_set = {s.upper() for s in STATUSES}

    injuries: Dict[str, List[Dict[str, Any]]] = {t: [] for t in team_names}
    teams_not_submitted: Set[str] = set()

    cur_team: Optional[str] = None
    i = 0

    while i < len(tokens):
        # 1) Detecta cambio de equipo (preferimos alias largo "New Orleans Pelicans" vs solo "Pelicans")
        team_match, new_idx = _match_team_at(tokens_norm, i, team_token_lists, team_map)
        if team_match:
            cur_team = team_match
            i = new_idx
            continue

        tok = tokens[i]

        if not cur_team:
            i += 1
            continue

        # 2) Ignora matchups tipo LAL@WAS
        if _MATCHUP_RE.match(tok):
            i += 1
            continue

        # 3) "NOT YET SUBMITTED" (marca el equipo como no reportado)
        if i + 2 < len(tokens_norm) and tokens_norm[i] == "not" and tokens_norm[i + 1] == "yet" and tokens_norm[i + 2] == "submitted":
            teams_not_submitted.add(cur_team)
            i += 3
            continue

        # 4) Inicio de jugador: token que TERMINA en coma (apellido o sufijo pegado con coma)
        if not tok.endswith(","):
            i += 1
            continue

        # 4.1) Construye apellido (soporta "Pippen Jr.,", "Porter Jr.,", etc.)
        lastname_parts: List[str] = []
        lastname_token = tok.rstrip(",")
        if _is_suffix_token(tok) and i - 1 >= 0:
            prev = tokens[i - 1]
            if prev and prev[0].isalpha() and prev.upper() not in status_set and not _MATCHUP_RE.match(prev) and not prev.endswith(","):
                lastname_parts.append(prev)
            lastname_parts.append(lastname_token)
        else:
            lastname_parts.append(lastname_token)

        lastname = " ".join(lastname_parts).strip()

        # 4.2) Firstname(s) hasta llegar a STATUS
        j = i + 1
        first_parts: List[str] = []

        while j < len(tokens) and tokens[j].upper() not in status_set:
            tm, _ = _match_team_at(tokens_norm, j, team_token_lists, team_map)
            if tm:
                break
            if _MATCHUP_RE.match(tokens[j]):
                break
            if j + 2 < len(tokens_norm) and tokens_norm[j] == "not" and tokens_norm[j + 1] == "yet" and tokens_norm[j + 2] == "submitted":
                break

            first_parts.append(tokens[j])
            j += 1

        if j >= len(tokens) or tokens[j].upper() not in status_set:
            i += 1
            continue

        status = tokens[j].upper()
        player = f"{lastname}, {' '.join(first_parts)}".strip().strip(",")

        # 4.3) Reason: desde j+1 hasta que empiece otro jugador o cambie equipo o empiece un matchup
        k = j + 1
        reason_parts: List[str] = []
        while k < len(tokens):
            tm, _ = _match_team_at(tokens_norm, k, team_token_lists, team_map)
            if tm:
                break
            if tokens[k].endswith(","):
                break
            if _MATCHUP_RE.match(tokens[k]):
                break
            if k + 2 < len(tokens_norm) and tokens_norm[k] == "not" and tokens_norm[k + 1] == "yet" and tokens_norm[k + 2] == "submitted":
                break
            if tokens[k].upper() in status_set:
                break

            reason_parts.append(tokens[k])
            k += 1

        reason = " ".join(reason_parts).strip()

        injuries[cur_team].append(
            {
                "player": player,
                "status": status,
                "reason": reason,
            }
        )

        i = k
        continue

    if DEBUG_INJ:
        total = sum(len(v) for v in injuries.values())
        print(f"[injury_debug] parsed_items={total} teams_not_submitted={len(teams_not_submitted)}")

    return injuries, teams_not_submitted


def _http_get(url: str, timeout: int) -> requests.Response:
    # NBA a veces bloquea requests "vacías". Un User-Agent ayuda.
    headers = {
        "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120 Safari/537.36",
        "Accept": "text/html,application/pdf,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        "Accept-Language": "en-US,en;q=0.9",
    }
    return requests.get(url, timeout=timeout, headers=headers, allow_redirects=True)


def main() -> None:
    fixtures = _read_fixtures(FIXTURES_PATH)

    # Lista de equipos tomada de fixtures (tus llaves internas)
    team_names: List[str] = []
    for fx in fixtures:
        if fx.get("home"):
            team_names.append(fx["home"])
        if fx.get("away"):
            team_names.append(fx["away"])
    team_names = sorted(set(team_names))

    injuries_unknown = False
    pdf_url: Optional[str] = None
    ts_utc: Optional[str] = None

    pdf_bytes: Optional[bytes] = None
    pdf_name: str = ""

    # 1) Si hay PDF local, úsalo (debug/offline)
    if LOCAL_PDF_PATH and Path(LOCAL_PDF_PATH).is_file():
        pdf_name = Path(LOCAL_PDF_PATH).name
        pdf_bytes = Path(LOCAL_PDF_PATH).read_bytes()
        pdf_url = f"file://{Path(LOCAL_PDF_PATH).resolve()}"
        ts_utc = None
    else:
        # 2) Descarga del sitio oficial
        try:
            html = _http_get(INJURY_PAGE_URL, timeout=25).text
            pdf_url, ts_utc = _find_pdf_url(html)
        except Exception:
            pdf_url = None

        if not pdf_url:
            injuries_unknown = True
        else:
            if pdf_url.startswith("/"):
                pdf_url = "https://official.nba.com" + pdf_url
            pdf_name = pdf_url.split("/")[-1]
            try:
                r = _http_get(pdf_url, timeout=35)
                if r.status_code >= 400 or not r.content:
                    injuries_unknown = True
                else:
                    pdf_bytes = r.content
            except Exception:
                injuries_unknown = True

    injuries = {t: [] for t in team_names}
    teams_not_submitted: Set[str] = set()

    if not injuries_unknown and pdf_bytes is not None:
        injuries, teams_not_submitted = _parse_pdf(pdf_bytes, pdf_name, team_names)
    else:
        injuries_unknown = True

    out = {
        "injury_report_url": pdf_url,
        "injury_report_timestamp_utc": ts_utc,
        "injuries_unknown": injuries_unknown,
        "teams_not_submitted": sorted(teams_not_submitted),
        "teams": injuries,
    }

    Path(OUT_PATH).parent.mkdir(parents=True, exist_ok=True)
    Path(OUT_PATH).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"OK -> {OUT_PATH} (teams={len(team_names)})")


if __name__ == "__main__":
    main()
