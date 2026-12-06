# DigitAI - Handwritten Digit Recognition

Draw a digit on the canvas and an ANN or CNN trained on MNIST predicts it. Built with Flask, TensorFlow/Keras, vanilla JS.

## Run in VS Code (Windows / macOS / Linux)

Open the `digit-recognition` folder in VS Code, open a terminal (Ctrl + `) and run:

```bash
# 1. create and activate a virtual environment
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # macOS / Linux

# 2. install packages (use Python 3.10 - 3.12)
pip install -r requirements.txt

# 3. train the models (downloads MNIST once)
python train_model.py           # ANN  -> model/mnist_ann.keras  (~1-2 min)
python train_cnn.py             # CNN  -> model/mnist_cnn.keras  (~5-10 min on CPU)

# 4. start the website
python app.py
```

Open http://127.0.0.1:5000. If you skip `train_cnn.py`, the app still works with the ANN only.

## What is included (from the enhancement pack)

| # | Feature | Where |
|---|---|---|
| 1 | CNN model + ANN/CNN selector | `train_cnn.py`, `app.py`, model dropdown |
| 2 | Prediction history (browser localStorage) | `static/js/main.js` |
| 3 | Brush size slider, Undo, keyboard shortcuts | Enter = predict, Esc = clear, Ctrl+Z = undo |
| 4 | Feedback loop saving corrected samples | `/api/feedback`, `feedback/`, `retrain_feedback.py` |
| 5 | Rate limiting, 2 MB request cap, security headers, CORS | `app.py` |
| 6 | Model Insights page (curves, confusion matrix, comparison) | `/insights` |
| 7 | Automated tests + GitHub Actions CI | `tests/`, `.github/workflows/ci.yml` |
| 8 | Live prediction while drawing | "Live mode" checkbox |
| 10 | PWA manifest, SEO tags, favicon, 404 page, spinner, ARIA labels | templates, `static/` |

Not included: #9 TensorFlow.js in-browser mode (marked optional; the Flask backend stays the main path).

## Project structure

```
app.py                  Flask server + API + preprocessing
train_model.py          trains ANN, saves charts + metrics
train_cnn.py            trains CNN, saves charts + metrics
insights_utils.py       charts, confusion matrix, metrics JSON
retrain_feedback.py     fine-tune ANN with saved feedback samples
templates/              base, index, insights, 404
static/                 css, js, img (generated charts), manifest, icons
tests/test_api.py       pytest suite
Dockerfile              container deployment (gunicorn)
```

## API

- `GET /api/health` -> `{"status": "ok", "models": [...]}`
- `POST /api/predict` `{image: <dataURL>, model: "ann"|"cnn"}` -> prediction, confidence, probabilities
- `POST /api/feedback` `{image: <dataURL>, label: 0-9}` -> saves a sample to `feedback/`

## Tests and Docker

```bash
pytest                                   # needs model/mnist_ann.keras
docker build -t digitai . && docker run -p 8000:8000 digitai
```

## Retraining with feedback

After collecting some samples via the website: `python retrain_feedback.py`, then restart the app.

## Viva / demo flow

1. Landing page; explain MNIST (60k train / 10k test).
2. Draw digits, show the probability bars.
3. Switch ANN vs CNN on an ambiguous digit (4/9, 3/5/8).
4. Open Model Insights: accuracy curves and confusion matrix.
5. Submit feedback on a wrong prediction.
6. Mention rate limiting, tests/CI and Docker.
