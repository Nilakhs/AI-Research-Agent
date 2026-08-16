from flask import Flask, request, jsonify, send_file
from flask_cors import CORS

from agent import research

app = Flask(__name__)
CORS(app)


@app.route("/")
def home():
    return send_file("dashboard.html")


@app.route("/research", methods=["POST"])
def run_research():
    data = request.get_json()
    question = data.get("question", "").strip()

    if not question:
        return jsonify({"error": "Please enter a research question."}), 400

    try:
        result = research(question)
        return jsonify({"result": result})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    app.run(debug=True)
