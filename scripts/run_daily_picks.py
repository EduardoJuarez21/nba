import os
import subprocess
import sys
import json
import pandas as pd
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Dict, Any

# =========================
# Config
# =========================
LEAGUES = [
    "seriea",
    "epl",
    "bundesliga",
    "ligue1",
    "primeiraliga",
    "eredivisie",
    "brasileirao",
    "segundadivision",
    "ligamxfemenil",
    "ligamx",
    "nba",
]

# Scripts map (normalized league name -> script name)
SCRIPTS = {
    "seriea": "futbol_seriea_predicciones.py",
    "epl": "futbol_epl_predicciones.py",
    "bundesliga": "futbol_bundesliga_predicciones.py",
    "ligue1": "futbol_ligue1_predicciones.py",
    "primeiraliga": "futbol_primeiraliga_predicciones.py",
    "eredivisie": "futbol_eredivisie_predicciones.py",
    "brasileirao": "futbol_brasileirao_predicciones.py",
    "segundadivision": "futbol_segundadivision_predicciones.py",
    "ligamxfemenil": "futbol_ligamxfemenil_predicciones.py",
    "ligamx": "futbol_ligamx_predicciones.py",
    "nba": "predicciones_nba.py",
}

DATA_DIR = os.getenv("DATA_DIR", "data")
OUT_DIR = os.getenv("OUT_DIR", "out")

# =========================
# Helpers
# =========================
def get_today_str() -> str:
    """Returns YYYY-MM-DD for today (or overrides if needed)"""
    return datetime.now().strftime("%Y-%m-%d")

def run_script(league: str, script_name: str, day: str) -> bool:
    """Runs the prediction script for a league."""
    script_path = os.path.join("scripts", script_name)
    if not os.path.exists(script_path):
        print(f"❌ Script not found: {script_path}")
        return False

    print(f"[RUNNING] {league.upper()} predictions for {day}...")
    
    # Pass environment variables to the subprocess
    env = os.environ.copy()
    env["LEAGUE"] = league
    env["DAY"] = day
    # Force TSV output expected path
    env["OUT_TSV"] = f"./out/{league}/picks_{day}.tsv"

    try:
        result = subprocess.run(
            [sys.executable, script_path],
            env=env,
            capture_output=True,
            text=True,
            encoding='utf-8', # Force UTF-8 for subprocess capture
            check=True
        )
        # simplistic check: stdout should contain "OK ->" or similar
        if "OK ->" in result.stdout:
            print(f"[OK] {league.upper()} finished.")
            return True
        else:
            print(f"[WARN] {league.upper()} ran but output unclear:\n{result.stdout[-200:]}")
            return True
    except subprocess.CalledProcessError as e:
        print(f"[FAIL] {league.upper()} failed:\n{e.stderr}")
        return False

def load_picks(league: str, day: str) -> pd.DataFrame:
    """Loads the TSV picks for a specific league and day."""
    path = f"./out/{league}/picks_{day}.tsv"
    if not os.path.exists(path):
        return pd.DataFrame()
    
    try:
        df = pd.read_csv(path, sep="\t")
        if df.empty:
            return pd.DataFrame()
        
        # Add league column
        df["league"] = league
        return df
    except Exception as e:
        print(f"[ERROR] Error reading {path}: {e}")
        return pd.DataFrame()

def generate_report(all_picks: pd.DataFrame, day: str):
    """Generates a text report with the best bets."""
    if all_picks.empty:
        print("⚠️ No picks found for today.")
        return

    # Filter for BET decisions usually
    # But let's show top picks by EV regardless of "BET" flag if they have positive EV
    # Assuming 'ev' column exists and is numeric
    
    if "ev" not in all_picks.columns:
        print("❌ 'ev' column missing in aggregated data.")
        return

    # Ensure numeric
    all_picks["ev"] = pd.to_numeric(all_picks["ev"], errors="coerce").fillna(-9999.0)
    all_picks["p_hat"] = pd.to_numeric(all_picks["p_hat"], errors="coerce").fillna(0.0)
    
    # 1. Top EV Picks (Best Value)
    # Filter: EV > 0.02 (2%), Odds > 1.2
    value_bets = all_picks[
        (all_picks["ev"] > 0.02) & 
        (all_picks["decision"].str.contains("BET", na=False) | (all_picks["ev"] > 0.05))
    ].sort_values(by="ev", ascending=False)

    report_path = f"./out/daily_best_bets_{day}.md"
    
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(f"# 🎯 Daily Best Bets - {day}\n\n")
        f.write(f"Generated at: {datetime.now(timezone.utc).strftime('%H:%M UTC')}\n\n")
        
        f.write("## 🏆 Top Value Picks (Sorted by EV)\n")
        if value_bets.empty:
            f.write("No high-value bets found today (based on strict filtering).\n")
        else:
            f.write("| League | Match | Pick | Market | Odds | EV | Prob | Decision |\n")
            f.write("| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |\n")
            for _, row in value_bets.head(20).iterrows():
                match = f"{row['home']} vs {row['away']}"
                pick_str = f"{row['pick']} {row['line']}" if pd.notna(row.get('line')) else row['pick']
                ev_pct = f"{row['ev']*100:.1f}%"
                prob_pct = f"{row['p_hat']*100:.1f}%"
                f.write(f"| {row['league'].upper()} | {match} | {pick_str} | {row['market' if 'market' in row else 'pick_market']} | {row['odds']} | **{ev_pct}** | {prob_pct} | `{row['decision']}` |\n")
        
        f.write("\n---\n")
        f.write("## 📊 Summary by League\n")
        summary = all_picks.groupby("league")["decision"].value_counts().unstack().fillna(0)
        f.write(summary.to_markdown())
        f.write("\n")

    print(f"\n📄 Report generated: {report_path}")

# =========================
# Main
# =========================
def main():
    day = os.getenv("DAY", get_today_str())
    print(f"=== Starting Daily Predictions Run for {day} ===\n")

    # 1. Run all scripts
    results = {}
    for league in LEAGUES:
        script = SCRIPTS.get(league)
        if script:
            results[league] = run_script(league, script, day)
        else:
            print(f"⚠️ No script defined for {league}")

    # 2. Aggregate results
    print("\n=== Aggregating Results ===")
    all_picks = []
    for league in LEAGUES:
        if results.get(league):
            df = load_picks(league, day)
            if not df.empty:
                print(f"Found {len(df)} rows for {league}")
                all_picks.append(df)
            else:
                print(f"No output found for {league}")
    
    if all_picks:
        final_df = pd.concat(all_picks, ignore_index=True)
        generate_report(final_df, day)
    else:
        print("[INFO] No picks generated from any league.")

if __name__ == "__main__":
    main()
