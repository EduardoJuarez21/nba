
import sys
import os
import json
from pathlib import Path

# Add script dir to path
sys.path.append(str(Path(__file__).parent))

# Ensure KEY_PLAYERS is loaded
# We need to make sure the path is correct relative to where we run it
# predicciones_nba uses "./data/nba_key_players.json" by default
# If we run from project root, it should work.

from predicciones_nba import _key_player_impact, KEY_PLAYERS, _apply_injuries_bidirectional

def test_key_players():
    print(f"Loaded {len(KEY_PLAYERS)} teams in KEY_PLAYERS.")
    assert "Lakers" in KEY_PLAYERS, "Lakers should be in KEY_PLAYERS"
    assert "LeBron James" in KEY_PLAYERS["Lakers"], "LeBron should be a Lakers key player"

    # Test 1: LeBron OUT
    inj_list_1 = [{"player": "LeBron James", "status": "OUT"}]
    impact_1 = _key_player_impact(inj_list_1, "Lakers")
    print(f"Test 1 (LeBron OUT): {impact_1} (Expected 2.5)")
    assert impact_1 == 2.5, f"Expected 2.5, got {impact_1}"

    # Test 2: LeBron QUESTIONABLE
    inj_list_2 = [{"player": "LeBron James", "status": "QUESTIONABLE"}]
    impact_2 = _key_player_impact(inj_list_2, "Lakers")
    print(f"Test 2 (LeBron GTD): {impact_2} (Expected 0.5)")
    assert impact_2 == 0.5, f"Expected 0.5, got {impact_2}"

    # Test 3: Non-key player OUT
    inj_list_3 = [{"player": "Austin Reaves", "status": "OUT"}]
    impact_3 = _key_player_impact(inj_list_3, "Lakers")
    print(f"Test 3 (Role Player OUT): {impact_3} (Expected 0.0)")
    assert impact_3 == 0.0, f"Expected 0.0, got {impact_3}"

    # Test 4: Integration in bidirectional
    # Home has LeBron OUT (+2.5 penalty -> 0.6*1 (from count) + 2.5 = 3.1)
    # _injury_penalty caps at 3.0, but _key_player_impact adds separately.
    # _injury_penalty(OUT=1) -> 0.6
    # Total ph = 0.6 + 2.5 = 3.1
    # exp_home -= 0.7 * 3.1 = -2.17
    # exp_away += 0.3 * 3.1 = +0.93
    
    home_inj_flags = {"counts": {"OUT": 1}}
    home_inj_list = [{"player": "LeBron James", "status": "OUT"}]
    
    exp_h, exp_a = _apply_injuries_bidirectional(
        100.0, 100.0, 
        home_inj_flags, None, 
        home_inj_list, None, 
        "Lakers", "Celtics"
    )
    
    diff_h = 100.0 - exp_h
    diff_a = exp_a - 100.0
    
    print(f"Test 4 (Integration): Home Drop={diff_h:.2f}, Away Rise={diff_a:.2f}")
    
    # Expected: ph = 0.6 + 2.5 = 3.1
    # Drop = 0.7 * 3.1 = 2.17
    assert abs(diff_h - 2.17) < 0.01, f"Expected drop ~2.17, got {diff_h}"
    
    print("\nAll tests passed!")

if __name__ == "__main__":
    test_key_players()
