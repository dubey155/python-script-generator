
import os
import logging

from flask import Flask, render_template, request, jsonify
from agent import run_agent

# Initialize Flask application
app = Flask(__name__)

# Limit incoming request size to 10 KB
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024

# Configure logging
logging.basicConfig(level=logging.INFO)


# Home page
@app.route("/")
def home():
    return render_template("index.html")


# Generate Python script
@app.route("/generate", methods=["POST"])
def generate():
    try:
        data = request.get_json(silent=True) or {}
        task = data.get("task", "").strip()

        # Check empty input
        if not task:
            return jsonify({
                "success": False,
                "error": "Please enter a task."
            }), 400

        # Check input length
        if len(task) > 5000:
            return jsonify({
                "success": False,
                "error": "Task is too long. Maximum 5000 characters."
            }), 400

        # Call AI agent
        result = run_agent(task)

        return jsonify({
            "success": True,
            "result": result
        })

    except Exception:
        logging.exception("Error generating Python script")

        return jsonify({
            "success": False,
            "error": "Something went wrong while generating the script."
        }), 500


# Health check route
@app.route("/health")
def health():
    return jsonify({
        "status": "ok"
    })


# Run application
if __name__ == "__main__":
    app.run(
        host="0.0.0.0",
        port=int(os.environ.get("PORT", 5000)),
        debug=False
    )
