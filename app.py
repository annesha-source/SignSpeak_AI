from flask import Flask, render_template, Response, jsonify
import traceback

from camera import generate_frames
import camera

print("Import finished")

app = Flask(__name__)


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/about")
def about():
    return render_template("about.html")


@app.route("/workflow")
def workflow():
    return render_template("workflow.html")


@app.route("/performance")
def performance():
    return render_template("performance.html")


@app.route("/contact")
def contact():
    return render_template("contact.html")


@app.route("/demo")
def demo():
    return render_template("demo.html")


@app.route("/video_feed")
def video_feed():

    print("video_feed route called")

    try:
        return Response(
            generate_frames(),
            mimetype="multipart/x-mixed-replace; boundary=frame"
        )
    except Exception as e:
        print("VIDEO FEED ERROR")
        traceback.print_exc()
        return str(e), 500


@app.route("/prediction")
def prediction():

    return jsonify({
        "word": camera.latest_prediction,
        "confidence": camera.latest_confidence
    })

@app.errorhandler(404)
def page_not_found(e):
    return render_template("404.html"), 404
@app.route("/results")
def results():
    return render_template("results.html")

if __name__ == "__main__":
    print("Flask Started")
    app.run(host="127.0.0.1", port=5000, debug=True)