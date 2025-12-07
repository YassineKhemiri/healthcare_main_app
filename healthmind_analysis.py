import warnings
warnings.filterwarnings('ignore')

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, RobustScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import io
import base64
import re
np.set_printoptions(suppress=True)
# Fix all JSON serialization issues globally
import flask.json.provider
flask.json.provider.DefaultJSONProvider.ensure_ascii = False
flask.json.provider.DefaultJSONProvider.sort_keys = True

plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")
pd.set_option('display.max_columns', 200)
pd.set_option('display.max_rows', 100)
pd.set_option('display.float_format', '{:.2f}'.format)
RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

def load_and_preview_data(file_path):
    df = pd.read_csv(file_path)
    if 'User_ID' in df.columns:
        df = df.drop('User_ID', axis=1)
    shape = df.shape
    head = df.head(5).to_dict(orient='records')
    dtypes = {k: str(v) for k, v in df.dtypes.items()}  # Convert dtypes to strings
    nunique = df.nunique().sort_values(ascending=False).to_dict()
    return {
        'shape': shape,
        'head': head,
        'dtypes': dtypes,
        'nunique': nunique
    }

def calculate_missing_values(df):
    missing_count = df.isnull().sum()
    missing_pct = (missing_count / len(df)) * 100
    missing_summary = pd.DataFrame({'Missing_Count': missing_count, 'Missing_Pct': missing_pct})
    missing_summary = missing_summary[missing_summary['Missing_Count'] > 0].sort_values('Missing_Count', ascending=False)
    return missing_summary.to_dict(orient='records')

def get_descriptive_stats(df):
    num_stats = df.describe().T.to_dict()
    cat_cols = df.select_dtypes(include=['object']).columns
    cat_stats = {}
    for col in cat_cols:
        cat_stats[col] = {
            'value_counts': df[col].value_counts().to_dict(),
            'unique': df[col].nunique()
        }
    return {'numerical': num_stats, 'categorical': cat_stats}

def get_distributions(df):
    num_cols = df.select_dtypes(include=['int64', 'float64']).columns.tolist()
    dist_data = {}
    for col in num_cols:
        hist, bins = np.histogram(df[col].dropna(), bins=30)
        dist_data[col] = {'bins': bins.tolist(), 'counts': hist.tolist()}
    return dist_data

def get_boxplot_data(df):
    num_cols = df.select_dtypes(include=['int64', 'float64']).columns.tolist()
    box_data = {}
    for col in num_cols:
        series = df[col].dropna()
        q1 = float(series.quantile(0.25))
        q3 = float(series.quantile(0.75))
        median = float(series.median())
        lower_bound = q1 - 1.5 * (q3 - q1)
        upper_bound = q3 + 1.5 * (q3 - q1)
        
        box_data[col] = {
            'min': float(series.min()),
            'q1': q1,
            'median': median,
            'q3': q3,
            'max': float(series.max()),
            'lower_fence': lower_bound,
            'upper_fence': upper_bound,
            'outliers': series[(series < lower_bound) | (series > upper_bound)].tolist()
        }
    return box_data
def get_risk_distribution(df):
    if 'Risk_Level' in df.columns:
        counts = df['Risk_Level'].value_counts().to_dict()
        percentages = (df['Risk_Level'].value_counts(normalize=True) * 100).round(2).to_dict()
        return {
            'counts': {k: int(v) for k, v in counts.items()},
            'percentages': {k: float(v) for k, v in percentages.items()}
        }
    return None
def calculate_quartiles_iqr(df):
    num_cols = df.select_dtypes(include=['float64', 'int64']).columns
    iqr_report = []
    for col in num_cols:
        s = df[col].dropna()
        if len(s) == 0:
            continue
        Q1 = float(s.quantile(0.25))
        Q2 = float(s.quantile(0.50))
        Q3 = float(s.quantile(0.75))
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        outliers = ((s < lower_bound) | (s > upper_bound))
        outlier_count = int(outliers.sum())
        outlier_pct = float(outlier_count / len(s) * 100)

        iqr_report.append({
            'Variable': col,
            'Q1': Q1,
            'Median': Q2,
            'Q3': Q3,
            'IQR': IQR,
            'Lower_Bound': lower_bound,
            'Upper_Bound': upper_bound,
            'Outliers_Count': outlier_count,
            'Outliers_Pct': round(outlier_pct, 2)
        })
    return sorted(iqr_report, key=lambda x: x['Outliers_Count'], reverse=True)

def clean_data(df):
    n_before = len(df)
    df = df.drop_duplicates(ignore_index=True)
    n_after = len(df)
    duplicates_removed = int(n_before - n_after)  # <-- convert to Python int

    rules_clip = {
        "Work_Hours_Week": (0, 100),
        "Sleep_Hours_Night": (0, 12),
        "Exercise_Freq_Week": (0, 7),
        "Stress_Level_Scale": (1, 8),
        "Age": (16, 80),
    }

    clipped = {}
    for col, (lo, hi) in rules_clip.items():
        if col in df.columns:
            n_clipped = int(((df[col] < lo) | (df[col] > hi)).sum())  # <-- convert to int
            if n_clipped > 0:
                df[col] = df[col].clip(lower=lo, upper=hi)
            clipped[col] = n_clipped

    if 'Sleep_Hours_Night' in df.columns:
        n_invalid_sleep = int((df['Sleep_Hours_Night'] < 0).sum())
        if n_invalid_sleep > 0:
            df.loc[df['Sleep_Hours_Night'] < 0, 'Sleep_Hours_Night'] = np.nan

    if 'Exercise_Freq_Week' in df.columns:
        n_invalid_ex = int((df['Exercise_Freq_Week'] > 7).sum())
        if n_invalid_ex > 0:
            df.loc[df['Exercise_Freq_Week'] > 7, 'Exercise_Freq_Week'] = np.nan

    num_cols = df.select_dtypes(include='number').columns.tolist()
    cat_cols = df.select_dtypes(exclude='number').columns.tolist()

    if num_cols:
        imputer_num = SimpleImputer(strategy='median')
        df[num_cols] = imputer_num.fit_transform(df[num_cols])

    if cat_cols:
        imputer_cat = SimpleImputer(strategy='most_frequent')
        df[cat_cols] = imputer_cat.fit_transform(df[cat_cols])

    remaining_missing = int(df.isna().sum().sum())  # <-- convert to Python int

    summary = {
        'duplicates_removed': duplicates_removed,
        'clipped': clipped,
        'remaining_missing': remaining_missing
    }

    return df, summary
    n_before = len(df)
    df = df.drop_duplicates(ignore_index=True)
    n_after = len(df)
    duplicates_removed = n_before - n_after

    rules_clip = {
        "Work_Hours_Week": (0, 100),
        "Sleep_Hours_Night": (0, 12),
        "Exercise_Freq_Week": (0, 7),
        "Stress_Level_Scale": (1, 8),
        "Age": (16, 80),
    }

    clipped = {}
    for col, (lo, hi) in rules_clip.items():
        if col in df.columns:
            n_clipped = ((df[col] < lo) | (df[col] > hi)).sum()
            if n_clipped > 0:
                df[col] = df[col].clip(lower=lo, upper=hi)
            clipped[col] = n_clipped

    if 'Sleep_Hours_Night' in df.columns:
        n_invalid_sleep = (df['Sleep_Hours_Night'] < 0).sum()
        if n_invalid_sleep > 0:
            df.loc[df['Sleep_Hours_Night'] < 0, 'Sleep_Hours_Night'] = np.nan

    if 'Exercise_Freq_Week' in df.columns:
        n_invalid_ex = (df['Exercise_Freq_Week'] > 7).sum()
        if n_invalid_ex > 0:
            df.loc[df['Exercise_Freq_Week'] > 7, 'Exercise_Freq_Week'] = np.nan

    num_cols = df.select_dtypes(include='number').columns.tolist()
    cat_cols = df.select_dtypes(exclude='number').columns.tolist()

    if num_cols:
        imputer_num = SimpleImputer(strategy='median')
        df[num_cols] = imputer_num.fit_transform(df[num_cols])

    if cat_cols:
        imputer_cat = SimpleImputer(strategy='most_frequent')
        df[cat_cols] = imputer_cat.fit_transform(df[cat_cols])

    return df, {
        'duplicates_removed': duplicates_removed,
        'clipped': clipped,
        'remaining_missing': df.isna().sum().sum()
    }
def calculate_correlations(df):
    drop_cols = []
    if 'User_ID' in df.columns:
        drop_cols.append('User_ID')
    if 'Risk_Level' in df.columns:
        drop_cols.append('Risk_Level')
    X = df.drop(columns=drop_cols, errors='ignore')
    num_only = X.select_dtypes(include=['int64', 'float64'])
    corr_pearson = num_only.corr(method='pearson').to_dict()
    corr_spearman = num_only.corr(method='spearman').to_dict()

    high_corr_pairs = []
    for i in range(len(num_only.columns)):
        for j in range(i+1, len(num_only.columns)):
            if abs(corr_pearson[num_only.columns[i]][num_only.columns[j]]) > 0.8:
                high_corr_pairs.append({
                    'Var1': num_only.columns[i],
                    'Var2': num_only.columns[j],
                    'Correlation': corr_pearson[num_only.columns[i]][num_only.columns[j]]
                })

    return {'pearson': corr_pearson, 'spearman': corr_spearman, 'high_corr_pairs': high_corr_pairs}

def preprocess_data(df):
    drop_cols = []
    if 'User_ID' in df.columns:
        drop_cols.append('User_ID')
    if 'Risk_Level' in df.columns:
        drop_cols.append('Risk_Level')
    X = df.drop(columns=drop_cols, errors='ignore')

    num_features = X.select_dtypes(include=['int64', 'float64']).columns.tolist()
    cat_features = X.select_dtypes(exclude=['int64', 'float64']).columns.tolist()

    num_pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', RobustScaler())
    ])

    cat_pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
    ])

    preprocessor = ColumnTransformer([
        ('num', num_pipeline, num_features),
        ('cat', cat_pipeline, cat_features)
    ])

    X_preprocessed = preprocessor.fit_transform(X)
    feature_names = preprocessor.get_feature_names_out().tolist()

    return X_preprocessed, feature_names

def perform_pca(X_preprocessed, variance_threshold=0.8):
    # X_preprocessed is a NumPy array from np.load()
    n_components_max = min(20, X_preprocessed.shape[1])
    pca_init = PCA(n_components=n_components_max, random_state=RANDOM_STATE)
    pca_init.fit(X_preprocessed)

    explained_variance = pca_init.explained_variance_ratio_
    cumulative_variance = np.cumsum(explained_variance)

    # Find how many components explain ≥80%
    n_components_80 = np.argmax(cumulative_variance >= variance_threshold) + 1
    if cumulative_variance[-1] < variance_threshold:
        n_components_80 = len(cumulative_variance)

    # Final PCA with optimal number
    pca_final = PCA(n_components=n_components_80, random_state=RANDOM_STATE)
    Z = pca_final.fit_transform(X_preprocessed)

    # Convert EVERYTHING to pure Python types (no numpy types!)
    result = {
        'n_components': int(n_components_80),
        'explained_variance': [float(x) for x in explained_variance.tolist()],
        'cumulative_variance': [float(x) for x in cumulative_variance.tolist()],
        'Z': Z.tolist(),  # 2D list of floats
        'loadings': (pca_final.components_.T * np.sqrt(pca_final.explained_variance_)).tolist()
    }

    return result

def perform_kmeans(Z, max_k=10):
    import os
    os.environ["LOKY_MAX_CPU_COUNT"] = "4"   # <-- THIS LINE FIXES THE ERROR

    silhouette_scores = []
    inertias = []
    k_range = range(2, max_k + 1)

    for k in k_range:
        # Force single-thread to avoid the Windows bug
        kmeans = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE, algorithm='lloyd')
        labels = kmeans.fit_predict(Z)
        silhouette_scores.append(float(silhouette_score(Z, labels)))
        inertias.append(float(kmeans.inertia_))

    best_k = int(np.argmax(silhouette_scores) + 2)

    # Final model (still single-thread = safe)
    kmeans_final = KMeans(n_clusters=best_k, n_init=10, random_state=RANDOM_STATE, algorithm='lloyd')
    labels_final = kmeans_final.fit_predict(Z)

    return {
        'k_range': list(k_range),
        'silhouette_scores': silhouette_scores,
        'inertias': inertias,
        'best_k': best_k,
        'labels': [int(x) for x in labels_final.tolist()],
        'centroids': kmeans_final.cluster_centers_.tolist()
    }


def profile_clusters(df, labels):
    df_copy = df.copy()
    df_copy['cluster'] = labels
    num_cols = df_copy.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = df_copy.select_dtypes(exclude=[np.number]).columns.tolist()

    profiles_num = df_copy.groupby('cluster')[num_cols].mean().to_dict(orient='records')
    profiles_cat = {}
    for col in cat_cols:
        profiles_cat[col] = df_copy.groupby('cluster')[col].agg(lambda x: x.mode()[0] if not x.empty else None).to_dict()

    if 'Risk_Level' in df_copy.columns:
        risk_dist = df_copy.groupby('cluster')['Risk_Level'].value_counts(normalize=True).unstack().fillna(0).to_dict(orient='records')
    else:
        risk_dist = None

    cluster_sizes = df_copy['cluster'].value_counts().sort_index().to_dict()

    return {
        'numerical_profiles': profiles_num,
        'categorical_profiles': profiles_cat,
        'risk_distribution': risk_dist,
        'cluster_sizes': cluster_sizes
    }

def generate_plot_base64(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format='png', bbox_inches='tight')
    buf.seek(0)
    return base64.b64encode(buf.read()).decode('utf-8')