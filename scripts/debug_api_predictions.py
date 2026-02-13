
import os
import json
import requests
from dotenv import load_dotenv

def main():
    load_dotenv()
    api_key = os.getenv("API_FOOTBALL_KEY")
    base = os.getenv("API_FOOTBALL_BASE", "https://v3.football.api-sports.io").rstrip("/")
    
    # Man City vs Fulham (from previous view_file)
    fixture_id = "1379224" 
    
    url = f"{base}/predictions"
    params = {"fixture": fixture_id}
    headers = {"x-apisports-key": api_key}
    
    print(f"Fetching {url} for fixture {fixture_id}...")
    r = requests.get(url, params=params, headers=headers)
    
    if r.status_code != 200:
        print(f"Error: {r.status_code} {r.text}")
        return

    data = r.json()
    print(json.dumps(data, indent=2))

if __name__ == "__main__":
    main()
