from typing import Any, Dict

def format_api_prediction(ctx: Dict[str, Any]) -> str:
    """
    Generates a short summary string of the API prediction.
    Example: "API: Home (60%) - Coincide ✅"
    """
    preds = ctx.get("api_predictions") or {}
    if not preds:
        return "API: N/A"

    winner_name = preds.get("api_winner_name") or "?"
    advice = preds.get("api_advice") or ""
    
    # Probabilities
    p_home = preds.get("api_prob_home")
    p_draw = preds.get("api_prob_draw")
    p_away = preds.get("api_prob_away")
    
    # Determine the API's top pick based on probability if winner_id is ambiguous
    # But usually api_winner_name is good enough.
    
    # Get the highest probability for display
    best_p = 0.0
    side = "?"
    if p_home is not None and p_home > best_p:
        best_p = p_home
        side = "Home"
    if p_away is not None and p_away > best_p:
        best_p = p_away
        side = "Away"
    if p_draw is not None and p_draw > best_p:
        best_p = p_draw
        side = "Draw"
        
    pct = int(best_p * 100)
    
    # Simple check for "Double Chance" in advice
    extra = ""
    if "double chance" in advice.lower():
        extra = " (DC)"
        
    return f"API: {side} ({pct}%){extra}"
