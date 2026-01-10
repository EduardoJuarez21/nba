import os

from flask import Flask
from flask_cors import CORS
from dotenv import load_dotenv

from src.controllers import db_bp, jobs_bp, picks_bp

load_dotenv()

app = Flask(__name__)
CORS(app)

app.register_blueprint(jobs_bp)
app.register_blueprint(picks_bp)
app.register_blueprint(db_bp)


@app.get("/")
def root():
    return {"ok": True, "service": "picks-api"}


if __name__ == "__main__":
    port = int(os.getenv("PORT", "5000"))
    app.run(host="0.0.0.0", port=port)
