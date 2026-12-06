import base64
import io
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from PIL import Image, ImageDraw  # noqa: E402

from app import app  # noqa: E402


def png_data_url(img):
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def make_digit_png():
    img = Image.new("L", (280, 280), 0)
    ImageDraw.Draw(img).line((140, 40, 140, 240), fill=255, width=20)  # a "1"
    return png_data_url(img)


def test_health():
    assert app.test_client().get("/api/health").json["status"] == "ok"


def test_pages():
    c = app.test_client()
    assert c.get("/").status_code == 200
    assert c.get("/insights").status_code == 200
    assert c.get("/does-not-exist").status_code == 404


def test_predict_one():
    r = app.test_client().post("/api/predict", json={"image": make_digit_png()})
    assert r.status_code == 200 and r.json["prediction"] == 1


def test_empty_image():
    data = png_data_url(Image.new("L", (280, 280), 0))
    assert app.test_client().post("/api/predict", json={"image": data}).status_code == 400


def test_unknown_model():
    r = app.test_client().post("/api/predict", json={"image": make_digit_png(), "model": "xyz"})
    assert r.status_code == 400


def test_feedback_bad_label():
    r = app.test_client().post("/api/feedback", json={"image": make_digit_png(), "label": 11})
    assert r.status_code == 400
