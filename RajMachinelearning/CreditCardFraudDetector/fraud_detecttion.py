# =====================================
# Credit Card Fraud Detection ML System
# =====================================

import pandas as pd
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    roc_auc_score,
    roc_curve,
    ConfusionMatrixDisplay
)

# 1. Load dataset
df = pd.read_csv("dataset.csv")
df = df.dropna()

# 2. Separate features and target
X = df.drop(columns=["is_fraud", "transaction_id"])
y = df["is_fraud"]

# 3. Feature groups
numerical_features = [
    "transaction_amount",
    "transaction_time",
    "cardholder_age",
    "previous_transactions_24h"
]

categorical_features = [
    "merchant_category",
    "transaction_location",
    "card_present"
]

# 4. Preprocessing
preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numerical_features),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features)
    ]
)

# 5. Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

# 6. Model
model = RandomForestClassifier(
    n_estimators=200,
    max_depth=12,
    class_weight="balanced",
    random_state=42
)

# 7. Pipeline
pipeline = Pipeline(steps=[
    ("preprocessing", preprocessor),
    ("classifier", model)
])

# 8. Train
pipeline.fit(X_train, y_train)

# 9. Predict
y_pred = pipeline.predict(X_test)
y_prob = pipeline.predict_proba(X_test)[:, 1]

# ===============================
# 10. CONFUSION MATRIX IMAGE
# ===============================
cm = confusion_matrix(y_test, y_pred)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Legit", "Fraud"])

plt.figure()
disp.plot(cmap="Blues")
plt.title("Confusion Matrix")
plt.savefig("confusion_matrix.png", dpi=300)
plt.close()

# ===============================
# 11. ROC CURVE IMAGE
# ===============================
fpr, tpr, _ = roc_curve(y_test, y_prob)
auc_score = roc_auc_score(y_test, y_prob)

plt.figure()
plt.plot(fpr, tpr, label=f"AUC = {auc_score:.3f}")
plt.plot([0, 1], [0, 1], linestyle="--")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")
plt.legend()
plt.savefig("roc_curve.png", dpi=300)
plt.close()

# ===============================
# 12. FEATURE IMPORTANCE IMAGE
# ===============================
# Get feature names after preprocessing
feature_names = (
    numerical_features +
    list(
        pipeline.named_steps["preprocessing"]
        .named_transformers_["cat"]
        .get_feature_names_out(categorical_features)
    )
)

importances = pipeline.named_steps["classifier"].feature_importances_
indices = np.argsort(importances)[-15:]  # top 15 features

plt.figure(figsize=(10, 6))
plt.barh(range(len(indices)), importances[indices])
plt.yticks(range(len(indices)), [feature_names[i] for i in indices])
plt.xlabel("Importance Score")
plt.title("Top 15 Feature Importances")
plt.tight_layout()
plt.savefig("feature_importance.png", dpi=300)
plt.close()

# ===============================
# 13. TEXT METRICS
# ===============================
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("ROC-AUC Score:", auc_score)
