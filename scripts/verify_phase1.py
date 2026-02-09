
import sys
import os
from pathlib import Path

# Add script dir to path
sys.path.append(str(Path(__file__).parent))

from predicciones_nba import _candidate_status, P_MIN_TOTAL, EV_MIN_TOTAL

def test_filters():
    print(f"Checking constants...")
    print(f"P_MIN_TOTAL: {P_MIN_TOTAL} (Expected 0.56)")
    print(f"EV_MIN_TOTAL: {EV_MIN_TOTAL} (Expected 0.02)")
    
    assert P_MIN_TOTAL == 0.56, f"P_MIN_TOTAL should be 0.56, got {P_MIN_TOTAL}"
    assert EV_MIN_TOTAL == 0.02, f"EV_MIN_TOTAL should be 0.02, got {EV_MIN_TOTAL}"
    print("Constants OK.")

    # Test Case 1: TOTAL market with INJ_SEV2PLUS -> Should be NO_BET
    c1 = {
        "market": "TOTAL",
        "pick": "OVER",
        "p_hat": 0.60, # Good prob
        "ev": 0.05,    # Good EV
        "odds": 1.91,
        "line": 220.0,
        "books_count": 5
    }
    flags1 = ["INJ_SEV2PLUS", "PRIMARY"]
    status1 = _candidate_status(c1, flags1)
    print(f"Test 1 (TOTAL + INJ_SEV2PLUS): {status1}")
    assert status1 == "NO_BET", f"Test 1 failed: Expected NO_BET, got {status1}"

    # Test Case 2: TOTAL market without INJ_SEV2PLUS -> Should be BET
    c2 = c1.copy()
    flags2 = ["PRIMARY"]
    status2 = _candidate_status(c2, flags2)
    print(f"Test 2 (TOTAL + Clean): {status2}")
    assert status2 == "BET", f"Test 2 failed: Expected BET, got {status2}"

    # Test Case 3: TOTAL market with low P_HAT (<0.56) -> Should be NO_BET
    c3 = c1.copy()
    c3["p_hat"] = 0.55 # Below 0.56
    status3 = _candidate_status(c3, flags2)
    print(f"Test 3 (TOTAL + Low P): {status3}")
    assert status3 == "NO_BET", f"Test 3 failed: Expected NO_BET, got {status3}"
    
    # Test Case 4: TOTAL market with low EV (<0.02) -> Should be NO_BET
    c4 = c1.copy()
    c4["ev"] = 0.01 # Below 0.02
    status4 = _candidate_status(c4, flags2)
    print(f"Test 4 (TOTAL + Low EV): {status4}")
    assert status4 == "NO_BET", f"Test 4 failed: Expected NO_BET, got {status4}"

    print("\nAll tests passed!")

if __name__ == "__main__":
    test_filters()
