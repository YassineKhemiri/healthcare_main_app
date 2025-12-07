# app.py
from flask import Flask, request, jsonify, send_from_directory
import os
import pandas as pd
from healthmind_analysis import *

app = Flask(__name__, static_folder='static')

@app.route('/')
def home():
    return send_from_directory(app.static_folder, 'index.html')

@app.route('/upload', methods=['POST'])
def upload_file():
    if 'file' not in request.files:
        return jsonify({'error': 'No file uploaded'}), 400
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No selected file'}), 400
    file_path = os.path.join('uploads', file.filename)
    file.save(file_path)
    return jsonify({'file_path': file_path})

@app.route('/load_preview', methods=['POST'])
def load_preview():
    data = request.json
    file_path = data.get('file_path')
    if not file_path:
        file_path = 'HealthMind_Mental_Health_Data_75k_MultiAlgo.csv'  # Default if empty
    result = load_and_preview_data(file_path)
    return jsonify(result)

@app.route('/missing_values', methods=['POST'])
def missing_values():
    data = request.json
    file_path = data['file_path']
    df = pd.read_csv(file_path)
    result = calculate_missing_values(df)
    return jsonify(result)

@app.route('/descriptive_stats', methods=['POST'])
def descriptive_stats():
    data = request.json
    file_path = data['file_path']
    df = pd.read_csv(file_path)
    result = get_descriptive_stats(df)
    return jsonify(result)

@app.route('/distributions', methods=['POST'])
def distributions():
    data = request.json
    file_path = data['file_path']
    df = pd.read_csv(file_path)
    result = get_distributions(df)
    return jsonify(result)

@app.route('/boxplots', methods=['POST'])
def boxplots():
    data = request.json
    file_path = data['file_path']
    df = pd.read_csv(file_path)
    result = get_boxplot_data(df)
    return jsonify(result)

@app.route('/risk_distribution', methods=['POST'])
def risk_distribution():
    data = request.json
    file_path = data['file_path']
    df = pd.read_csv(file_path)
    result = get_risk_distribution(df)
    return jsonify(result)

@app.route('/quartiles_iqr', methods=['POST'])
def quartiles_iqr():
    data = request.json
    file_path = data['file_path']
    df = pd.read_csv(file_path)
    result = calculate_quartiles_iqr(df)
    return jsonify(result)

@app.route('/clean', methods=['POST'])
def clean():
    data = request.json
    file_path = data['file_path']
    df = pd.read_csv(file_path)
    cleaned_df, summary = clean_data(df)
    cleaned_path = file_path.replace('.csv', '_cleaned.csv')
    cleaned_df.to_csv(cleaned_path, index=False)
    return jsonify({'cleaned_path': cleaned_path, 'summary': summary})

@app.route('/correlations', methods=['POST'])
def correlations():
    data = request.json
    file_path = data['file_path']
    df = pd.read_csv(file_path)
    result = calculate_correlations(df)
    return jsonify(result)

@app.route('/preprocess', methods=['POST'])
def preprocess():
    data = request.json
    file_path = data['file_path']
    df = pd.read_csv(file_path)
    X_preprocessed, feature_names = preprocess_data(df)
    preprocessed_path = file_path.replace('.csv', '_preprocessed.npy')
    np.save(preprocessed_path, X_preprocessed)
    return jsonify({'preprocessed_path': preprocessed_path, 'feature_names': feature_names})

@app.route('/pca', methods=['POST'])
def pca():
    data = request.json
    preprocessed_path = data['preprocessed_path']
    X_preprocessed = np.load(preprocessed_path)
    result = perform_pca(X_preprocessed)
    return jsonify(result)

@app.route('/kmeans', methods=['POST'])
def kmeans():
    data = request.json
    preprocessed_path = data['preprocessed_path']
    X_preprocessed = np.load(preprocessed_path)
    pca_result = perform_pca(X_preprocessed)  # Run PCA first if not done
    Z = np.array(pca_result['Z'])
    kmeans_result = perform_kmeans(Z)
    return jsonify(kmeans_result)

@app.route('/profile_clusters', methods=['POST'])
def profile_clusters():
    data = request.json
    file_path = data['file_path']
    labels = data['labels']  # From KMeans result
    df = pd.read_csv(file_path)
    result = profile_clusters(df, labels)
    return jsonify(result)

if __name__ == '__main__':
    app.run(debug=True)