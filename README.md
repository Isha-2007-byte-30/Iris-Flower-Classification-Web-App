# Iris Flower Classification Web App

A professional web app to explore the Iris dataset, train a classifier, and predict iris species from feature inputs.

Getting started

1. Create and activate a Python environment (recommended):

```bash
python -m venv .venv
.venv\Scripts\activate
```

2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Train the model and generate EDA images:

```bash
python train.py
```

4. Run the web app:

```bash
set FLASK_APP=app.py
flask run
```

Open http://127.0.0.1:5000 in your browser.

Project layout

- `train.py` — data loading, EDA, training, evaluation, saves model to `models/` and images to `static/images/`.
- `app.py` — Flask web app with interactive form and prediction results.
- `templates/` — HTML templates.
- `static/` — CSS, JS, generated images.

If you'd like, I can run training locally (if you permit) and start the app to verify.
