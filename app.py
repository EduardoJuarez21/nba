import os
from flask import Flask, jsonify
from dotenv import load_dotenv

import main

load_dotenv()

app = Flask(__name__)

@app.get("/")
def root():
    return {"ok": True, "service": "epl-api"}

@app.post("/epl")
def run_epl():
    try:
        main.main()
        return jsonify({"status": "ok"})
    except Exception as exc:
        return jsonify({"status": "error", "error": str(exc)}), 500


if __name__ == "__main__":
    port = int(os.getenv("PORT", "5000"))
    app.run(host="0.0.0.0", port=port)
