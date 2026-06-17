from flask import Flask
from flask import request
from flask import jsonify
from flask import render_template

from predict import predict_news

app = Flask(
    __name__,
    template_folder="../frontend/templates",
    static_folder="../frontend/static"
)

# HOME


@app.route("/")
def home():

    return jsonify({
        "message": "Fake News Detection API Running"
    })



# WEB APPLICATION


@app.route("/app")
def app_ui():

    return render_template("index.html")


# TEST ROUTE


@app.route("/test")
def test():

    result = predict_news(
        "Breaking News: Government announces new tax policy."
    )

    return jsonify(result)



# PREDICTION API


@app.route(
    "/predict",
    methods=["POST"]
)
def predict():

    try:

        data = request.get_json()

        if not data:

            return jsonify({
                "error": "No JSON received"
            }), 400

        news = data.get("news")

        if not news:

            return jsonify({
                "error": "News text is required"
            }), 400

        result = predict_news(news)

        return jsonify(result)

    except Exception as e:

        return jsonify({
            "error": str(e)
        }), 500



# RUN SERVER


if __name__ == "__main__":

    app.run(
        debug=True,
        host="0.0.0.0",
        port=5000
    )