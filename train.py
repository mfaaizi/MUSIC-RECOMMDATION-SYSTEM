# kkbox_replay_predictor.py

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_auc_score, roc_curve
from xgboost import XGBClassifier

# ----------------------------
# STEP 1: LOAD DATA
# ----------------------------

print("📥 Loading CSV files...")
train = pd.read_csv("train.csv")
songs = pd.read_csv("songs.csv")
members = pd.read_csv("members.csv")
song_extra = pd.read_csv("song_extra_info.csv")

# ----------------------------
# STEP 2: MERGE DATA
# ----------------------------

print("🔗 Merging datasets...")
train = train.merge(songs, on='song_id', how='left')
train = train.merge(song_extra, on='song_id', how='left')
train = train.merge(members, on='msno', how='left')

# ----------------------------
# STEP 3: HANDLE DATES
# ----------------------------

print("📅 Converting date columns...")
train['registration_init_time'] = pd.to_datetime(train['registration_init_time'], format='%Y%m%d')
train['expiration_date'] = pd.to_datetime(train['expiration_date'], format='%Y%m%d')

# ----------------------------
# STEP 4: MISSING VALUE HANDLING
# ----------------------------

print("🧹 Cleaning missing values...")

# Convert song_length to numeric
train['song_length'] = pd.to_numeric(train['song_length'], errors='coerce')

# Fill missing numeric columns with 0
numeric_cols = train.select_dtypes(include=['float64', 'int64']).columns
train[numeric_cols] = train[numeric_cols].fillna(0)

# Fill missing object columns with 'unknown'
object_cols = train.select_dtypes(include='object').columns
train[object_cols] = train[object_cols].fillna('unknown')

# ----------------------------
# STEP 5: FEATURE ENGINEERING
# ----------------------------

print("⚙️ Engineering features...")
train['membership_days'] = (train['expiration_date'] - train['registration_init_time']).dt.days
train['song_length_minutes'] = train['song_length'] / 60000
train['registration_year'] = train['registration_init_time'].dt.year

# Drop columns that are unnecessary or redundant
train.drop(columns=['song_length', 'name', 'isrc', 'registration_init_time', 'expiration_date'], inplace=True)

# ----------------------------
# STEP 6: ENCODING CATEGORICAL FEATURES
# ----------------------------

print("🔤 Encoding categorical features...")
label_encoder = LabelEncoder()
for col in train.select_dtypes(include='object').columns:
    train[col] = label_encoder.fit_transform(train[col])

# ----------------------------
# STEP 7: SPLIT DATA
# ----------------------------

print("🧪 Splitting data...")
X = train.drop(columns=['target'])
y = train['target']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# ----------------------------
# STEP 8: TRAIN MODEL
# ----------------------------

print("🚀 Training XGBoost model...")
model = XGBClassifier(use_label_encoder=False, eval_metric='logloss', n_estimators=150, max_depth=6, learning_rate=0.1)
model.fit(X_train, y_train)

# ----------------------------
# STEP 9: EVALUATE
# ----------------------------

print("📊 Evaluating model...")
y_pred = model.predict(X_test)
y_proba = model.predict_proba(X_test)[:, 1]

acc = accuracy_score(y_test, y_pred)
roc_auc = roc_auc_score(y_test, y_proba)

print(f"\n✅ Accuracy: {acc:.4f}")
print(f"✅ ROC AUC Score: {roc_auc:.4f}")
print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))

# ----------------------------
# STEP 10: CONFUSION MATRIX
# ----------------------------

print("📈 Plotting Confusion Matrix...")
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['Not Replayed', 'Replayed'], yticklabels=['Not Replayed', 'Replayed'])
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title('Confusion Matrix')
plt.tight_layout()
plt.show()

# ----------------------------
# STEP 11: ROC CURVE
# ----------------------------

print("📉 Plotting ROC Curve...")
fpr, tpr, thresholds = roc_curve(y_test, y_proba)
plt.figure(figsize=(6, 5))
plt.plot(fpr, tpr, label=f'AUC = {roc_auc:.4f}')
plt.plot([0, 1], [0, 1], linestyle='--', color='gray')
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")
plt.legend(loc="lower right")
plt.tight_layout()
plt.show()

print("\n✅ Model pipeline complete!")


import joblib
joblib.dump(model, "spotify_model.pkl")