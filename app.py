import os
from flask import Flask, render_template, request, redirect, url_for, send_from_directory, abort
import joblib
import numpy as np

app = Flask(__name__)
MODEL_PATH = os.path.join('models', 'iris_model.pkl')
REPORT_PATH = os.path.join('reports', 'classification_report.txt')
IMG_DIR = os.path.join('static', 'images')

# Load model if available
_model_bundle = None
if os.path.exists(MODEL_PATH):
    _model_bundle = joblib.load(MODEL_PATH)

species = ['setosa', 'versicolor', 'virginica']
feature_labels = ['sepal length (cm)', 'sepal width (cm)', 'petal length (cm)', 'petal width (cm)']

@app.route('/', methods=['GET'])
def index():
    images = []
    for name in ['pairplot.png', 'heatmap.png', 'confusion_matrix.png']:
        p = os.path.join(IMG_DIR, name)
        if os.path.exists(p):
            images.append(os.path.join('images', name))
    report_text = None
    if os.path.exists(REPORT_PATH):
        with open(REPORT_PATH, 'r') as f:
            report_text = f.read()
    return render_template('index.html', images=images, report=report_text, features=feature_labels)

@app.route('/predict', methods=['POST'])
def predict():
    # read features from form
    try:
        vals = [float(request.form.get(f'feature{i}')) for i in range(1, 5)]
    except Exception:
        return redirect(url_for('index'))

    if _model_bundle is None:
        return render_template('results.html', error='Model not trained. Run train.py first.')

    scaler = _model_bundle['scaler']
    model = _model_bundle['model']
    X = np.array(vals).reshape(1, -1)
    Xs = scaler.transform(X)
    pred = model.predict(Xs)[0]
    probs = model.predict_proba(Xs)[0]
    species_names = ['Iris-setosa', 'Iris-versicolor', 'Iris-virginica']
    predicted_name = species_names[pred]
    prob_pairs = list(zip(species_names, [float(p) for p in probs]))

    return render_template('results.html', prediction=predicted_name, probabilities=prob_pairs, features=vals)

# Serve model files for download (if present)
@app.route('/models/<path:filename>')
def download_model(filename):
    model_dir = os.path.abspath('models')
    file_path = os.path.join(model_dir, filename)
    if os.path.exists(file_path):
        return send_from_directory(model_dir, filename, as_attachment=True)
    abort(404)

# Serve report files for viewing
@app.route('/reports/<path:filename>')
def get_report(filename):
    rep_dir = os.path.abspath('reports')
    file_path = os.path.join(rep_dir, filename)
    if os.path.exists(file_path):
        return send_from_directory(rep_dir, filename)
    abort(404)

if __name__ == '__main__':
    # Print available routes for debugging
    print('Registered routes:')
    for rule in app.url_map.iter_rules():
        print(f"{rule.methods} -> {rule}")
    app.run(debug=True)
