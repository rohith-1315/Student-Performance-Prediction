# Project_Final.py
# =====================================================
# ADAPTIVE LEARNING SYSTEM - Hebbian + ART1 + MLP
# =====================================================
# SYSTEM WORKFLOW IMPLEMENTATION:
# 1. Input: Student behavior data (UCI Student Performance)
# 2. Preprocessing: Normalization & One-Hot Encoding
# 3. Hebbian Learning: Weighted correlation features
# 4. ART1 Network: Clustering behavioral patterns
# 5. MLP: Final prediction based on all features
# =====================================================

import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import random
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.utils import class_weight

import tensorflow as tf
from tensorflow.keras import layers, models, callbacks, optimizers

# ---------------- USER CONFIG ----------------
# Use relative path for portability
BASE_DIR = Path(__file__).resolve().parent.parent
CSV_PATH = BASE_DIR / "Dataset" / "student-por.csv"

RANDOM_SEED = 42

PASS_THRESHOLD = 10 #
ART1_BINS = 3
ART1_VIGILANCE = 0.85 #
ART1_ALPHA = 1e-4
ART1_MAX_CLUSTERS = 60
ART1_EPOCHS = 7

TEST_SIZE = 0.25 
VAL_SPLIT = 0.20 
EPOCHS = 150
BATCH_SIZE = 64
LR = 0.0005

ARTIFACTS = BASE_DIR / "artifacts"
PLOTS = ARTIFACTS / "plots"
os.makedirs(PLOTS, exist_ok=True)
# ------------------------------------------------

def set_seeds(seed=42):
    np.random.seed(seed)
    random.seed(seed)
    tf.random.set_seed(seed)

set_seeds(RANDOM_SEED)

# ------------------ 3. Hebbian Learning Component ------------------
class HebbianExtractor:
    """
    Implements Hebbian Learning to build feature associations.
    Generates weighted correlation features.
    """
    def __init__(self):
        self.W = None
        self.mean = None
        self.std = None

    def fit(self, X):
        """Compute Hebbian weight matrix (Correlation associations)."""
        if X.shape[1] == 0:
            return self
        N = X.shape[0]
        # Hebbian rule: W = (X^T * X) / N
        # Captures the correlation between features
        self.W = (X.T @ X) / N
        
        # Compute stats for normalization
        h = X @ self.W
        self.mean = h.mean(axis=0)
        self.std = h.std(axis=0)
        return self

    def transform(self, X):
        """Apply Hebbian projection to generate weighted features."""
        if self.W is None or X.shape[1] == 0:
            return np.zeros((X.shape[0], 0))
        
        h = X @ self.W
        # Normalize
        h = (h - self.mean) / (self.std + 1e-9)
        return h

# ------------------ 4. ART1 Network Component ------------------
class ART1:
    """
    Adaptive Resonance Theory 1 (ART1) for clustering.
    Clusters similar behavioral patterns into categories.
    """
    def __init__(self, rho=0.85, alpha=1e-4, max_clusters=60, epochs=1):
        self.rho = rho # Vigilance parameter
        self.alpha = alpha
        self.max_clusters = max_clusters
        self.epochs = epochs
        self.prototypes = []

    def _calculate_match(self, I, w):
        return np.minimum(I, w).sum() / (self.alpha + w.sum())

    def _calculate_vigilance(self, I, w):
        return np.minimum(I, w).sum() / (I.sum() + 1e-9)

    def fit(self, X):
        """Learn prototypes (categories) from behavioral data."""
        N, D = X.shape
        self.prototypes = [] 
        
        if N > 0:
             self.prototypes.append(X[0].copy())

        for epoch in range(self.epochs):
            indices = np.random.permutation(N)
            for i in indices:
                I = X[i]
                if len(self.prototypes) == 0:
                    self.prototypes.append(I.copy())
                    continue

                best = None
                best_score = -1.0

                for idx, w in enumerate(self.prototypes):
                    score = self._calculate_match(I, w)
                    if score > best_score:
                        vig = self._calculate_vigilance(I, w)
                        if vig >= self.rho:
                            best_score = score
                            best = idx

                if best is not None:
                    self.prototypes[best] = np.minimum(I, self.prototypes[best])
                else:
                    if len(self.prototypes) < self.max_clusters:
                        self.prototypes.append(I.copy())
        
        print(f"ART1: Clustered data into {len(self.prototypes)} categories.")
        return self

    def predict(self, X):
        """Assign new data to learned categories."""
        N = X.shape[0]
        clusters = []
        if len(self.prototypes) == 0: return np.zeros(N, dtype=int)

        for i in range(N):
            I = X[i]
            best = 0
            best_score = -1.0
            
            for idx, w in enumerate(self.prototypes):
                vig = self._calculate_vigilance(I, w)
                if vig >= self.rho:
                    score = self._calculate_match(I, w)
                    if score > best_score:
                        best_score = score
                        best = idx
            clusters.append(best)
        return np.array(clusters)

# ------------------ 5. Recommendation System ------------------
def recommend_from_prediction(prob_pass, threshold=0.5):
    """
    Global recommendation based on predicted pass probability.
    Adapted from G3 prediction logic:
    - prob < 0.2 (~ G3 < 7): Low performance
    - prob < 0.5 (~ G3 < 10): Near threshold/Fail
    - prob >= 0.5 (~ G3 >= 10): Good
    """
    recs = []
    if prob_pass < 0.2:
        recs.append("Overall performance is low. Increase study hours; assign weekly short quizzes; schedule tutoring.")
        recs.append("Focus on weak topics detected by correlations and past performance.")
    elif prob_pass < threshold:
        recs.append("Performance is near the passing threshold. Boost revision & practice tests; monitor attendance and engagement.")
    else:
        recs.append("Overall performance is good. Maintain current routine; propose advanced materials/challenges.")
    return recs

def generate_student_recommendations(student_row, g3_pred=None, pass_threshold=0.5):
    """
    Generate personalised recommendations by inspecting all important features.
    NOTE: g3_pred here is expected to be the PASS PROBABILITY (0.0 to 1.0).
    """
    recs = []

    # 1) Global recommendation from predicted probability
    if g3_pred is not None:
        recs.extend(recommend_from_prediction(g3_pred, threshold=pass_threshold))

    # Helper to safely get a value
    def get(col, default=None):
        return student_row[col] if col in student_row.index else default

    # 2) Study time vs performance
    studytime = get('studytime')
    # UCI meaning: 1=<2h, 2=2–5h, 3=5–10h, 4=>10h
    if pd.notna(studytime):
        if studytime <= 2:
            recs.append("Your weekly study time is low. Try to move to at least level 3 (5–10 hours per week) with a fixed timetable.")
        elif studytime == 3 and (g3_pred is not None and g3_pred < pass_threshold):
            recs.append("You already study a moderate amount. Focus on quality of study: practice past papers, active recall, and spaced repetition.")

    # 3) Past failures
    failures = get('failures')
    if pd.notna(failures) and failures > 0:
        recs.append(f"You have {int(failures)} past class failure(s). Consider reviewing fundamental concepts and scheduling regular remedial sessions.")

    # 4) Absences
    absences = get('absences')
    if pd.notna(absences):
        if absences >= 15:
            recs.append(f"Your absences ({int(absences)}) are quite high. Try to reduce missed classes and maintain consistent attendance.")
        elif absences >= 8:
            recs.append(f"Your absences ({int(absences)}) are moderate. Keep an eye on this and avoid skipping important lectures.")

    # 5) Travel time
    traveltime = get('traveltime')
    # UCI meaning: 1=<15min, 2=15–30, 3=30–60, 4=>60
    if pd.notna(traveltime) and traveltime >= 3 and (g3_pred is not None and g3_pred < pass_threshold):
        recs.append("You spend a lot of time travelling to school. Use travel time for light revision (flashcards, summary reading) if possible.")

    # 6) Going out with friends
    goout = get('goout')
    # UCI: 1=very low, 5=very high
    if pd.notna(goout) and goout >= 4 and (g3_pred is not None and g3_pred < pass_threshold + 0.2): # +0.2 buffer
        recs.append("You often go out with friends. Try balancing social time with focused study sessions during weekdays.")

    # 7) Alcohol consumption
    dalc = get('Dalc')
    walc = get('Walc')
    # UCI: 1=very low, 5=very high
    if pd.notna(dalc) and dalc >= 3:
        recs.append("Daily alcohol consumption seems high. Reducing it can improve concentration and academic performance.")
    if pd.notna(walc) and walc >= 4:
        recs.append("Weekend alcohol use is high. Try moderating it, especially before important study or exam periods.")

    # 8) Family support and relation
    famrel = get('famrel')  # 1=very bad, 5=excellent
    famsup = get('famsup')  # yes/no
    if pd.notna(famrel) and famrel <= 2:
        recs.append("Family relationship score is low. If possible, try to reduce conflicts at home and create a quiet study space.")
    if famsup == 'no' and (g3_pred is not None and g3_pred < pass_threshold):
        recs.append("You currently do not report extra family support for your studies. Consider discussing your goals with family and seeking encouragement.")

    # 9) School support / extra classes
    schoolsup = get('schoolsup')  # yes/no
    paid = get('paid')            # extra paid classes
    if schoolsup == 'no' and (g3_pred is not None and g3_pred < pass_threshold):
        recs.append("You do not have extra school support classes. Joining school support sessions may help strengthen your weak areas.")
    if paid == 'no' and (g3_pred is not None and g3_pred < pass_threshold - 0.2):
        recs.append("You are not attending extra paid classes. If possible, consider joining tuition for difficult subjects.")

    # 10) Internet access
    internet = get('internet')  # yes/no
    if internet == 'no':
        recs.append("You do not have internet access at home. Try to use school/library/computer lab resources for online learning materials.")

    # 11) Health and freetime
    health = get('health')    # 1=very bad, 5=very good
    freetime = get('freetime')  # 1=very low, 5=very high
    if pd.notna(health) and health <= 2:
        recs.append("Your health rating is low. Prioritize sleep, nutrition, and regular breaks; poor health directly affects learning.")
    if pd.notna(freetime) and freetime <= 2 and (g3_pred is not None and g3_pred < pass_threshold):
        recs.append("You have very little free time. Ensure you schedule short breaks to avoid burnout and improve focus during study.")

    # 12) Prior grades G1 and G2 (trend analysis)
    G1 = get('G1')
    G2 = get('G2')
    if pd.notna(G1) and pd.notna(G2) and g3_pred is not None:
        # Adapted logic: if trend is down and predicted fail
        if (G2 < G1) and (g3_pred < pass_threshold):
            recs.append("Your grades are decreasing over the year. Review your study habits and identify what changed recently.")
        # Adapted logic: if trend is up and predicted pass
        elif (G2 > G1) and (g3_pred >= pass_threshold):
            recs.append("Your grades are improving. Keep using the strategies that are working for you.")

    # 13) If no specific recommendations were triggered
    if not recs:
        recs.append("You are doing reasonably well across most tracked behaviours. Maintain your current routine and keep setting small, clear goals.")

    # Remove duplicates and return
    recs = list(dict.fromkeys(recs))
    return recs

# ------------------ Helpers ------------------
def load_csv(path):
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")
    text = path.read_text(encoding='utf-8').splitlines()[0]
    sep = ";" if ";" in text else ","
    df = pd.read_csv(path, sep=sep)
    if df.shape[1] == 1:
        df = pd.read_csv(path, sep=",")
    return df

def binarize(X, bins=3):
    """Binarize numerical data for ART1 input."""
    N, D = X.shape
    edges = np.linspace(-2, 2, bins+1)
    blocks = []
    for j in range(D):
        col_bin = np.zeros((N, bins))
        idx = np.searchsorted(edges, X[:,j], side="right") - 1
        idx = np.clip(idx, 0, bins-1)
        col_bin[np.arange(N), idx] = 1
        blocks.append(col_bin)
    return np.hstack(blocks)

# ------------------ MAIN PIPELINE ------------------
def main():
    # 1. Input
    print("--- Step 1: Input Data ---")
    print(f"Loading dataset from {CSV_PATH}...")
    df = load_csv(CSV_PATH)
    
    df.columns = [c.strip() for c in df.columns]
    if "G3" not in df.columns: raise RuntimeError("Column 'G3' missing.")

    # Target: Pass/Fail
    df["pass"] = (df["G3"] >= PASS_THRESHOLD).astype(int)
    print("Class distribution:\n", df["pass"].value_counts())

    # Features Selection
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    
    # NOTE: Including G1/G2 for 'Final Term Prediction' (High Accuracy Variant).
    # CRITICAL: Still removing 'pass' and 'G3' (Target) to prevent leakage.
    for col in ["G3", "pass"]:
        if col in num_cols: num_cols.remove(col)
        
    cat_cols = df.select_dtypes(include=[object]).columns.tolist()

    X_num_df = df[num_cols]
    X_cat_df = df[cat_cols]
    y = df["pass"].values

    print(f"DEBUG: Features used: {len(num_cols) + len(cat_cols)}")
    print(f"DEBUG: Is G3 in features? {'G3' in num_cols or 'G3' in cat_cols}")
    print(f"DEBUG: Is G1 in features? {'G1' in num_cols or 'G1' in cat_cols}")
    print(f"DEBUG: Is G2 in features? {'G2' in num_cols or 'G2' in cat_cols}")
    print(f"DEBUG: Is pass in features? {'pass' in num_cols}")

    print("\nSplitting data (Train/Test)...")
    # REFACTOR: Split the whole DF first to keep raw values for recommendations
    df_train, df_test = train_test_split(df, test_size=TEST_SIZE, random_state=RANDOM_SEED, stratify=y)
    
    y_train = df_train["pass"].values
    y_test = df_test["pass"].values
    
    X_num_train = df_train[num_cols]
    X_num_test = df_test[num_cols]
    X_cat_train = df_train[cat_cols]
    X_cat_test = df_test[cat_cols]

    # 2. Preprocessing
    print("\n--- Step 2: Preprocessing ---")
    scaler = StandardScaler()
    X_num_train_sc = scaler.fit_transform(X_num_train)
    X_num_test_sc = scaler.transform(X_num_test)

    ohe = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
    X_cat_train_oh = ohe.fit_transform(X_cat_train)
    X_cat_test_oh = ohe.transform(X_cat_test)

    X_train_basic = np.hstack([X_num_train_sc, X_cat_train_oh])
    X_test_basic = np.hstack([X_num_test_sc, X_cat_test_oh])
    print(f"\n[DEBUG] Step 2 (Basic Features) Shape: {X_train_basic.shape}")

    # --- DATA AUGMENTATION REMOVED ---
    # We will handle balancing inside the Cross-Validation loop to avoid leakage.
    print("\n--- Step 2.5: Data Augmentation ---")
    print("Skipping Gaussian Noise to prevent data leakage in Cross-Validation.")


    # 3. Hebbian Learning
    print("\n--- Step 3: Hebbian Learning (Feature Associations) ---")
    hebb = HebbianExtractor()
    hebb.fit(X_train_basic)
    
    X_train_hebb = hebb.transform(X_train_basic)
    X_test_hebb = hebb.transform(X_test_basic)
    print(f"[DEBUG] Step 3 (Hebbian Features) Shape: {X_train_hebb.shape}")
    print(f"Generated {X_train_hebb.shape[1]} Hebbian features.")

    # 4. ART1 Network
    print("\n--- Step 4: ART1 Network (Clustering Patterns) ---")
    
    # Revert to using original scaled data since augmentation is removed
    X_train_art_bin = binarize(X_num_train_sc, ART1_BINS)
    X_test_art_bin = binarize(X_num_test_sc, ART1_BINS)

    
    X_train_art_in = np.hstack([X_train_art_bin, 1 - X_train_art_bin])
    X_test_art_in = np.hstack([X_test_art_bin, 1 - X_test_art_bin])

    art = ART1(rho=ART1_VIGILANCE, alpha=ART1_ALPHA, max_clusters=ART1_MAX_CLUSTERS, epochs=ART1_EPOCHS)
    art.fit(X_train_art_in)
    
    train_clusters = art.predict(X_train_art_in)
    test_clusters = art.predict(X_test_art_in)

    #[0,1,2,2,1,0,1]...etc 


    cluster_enc = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
    #[[0,1,0],[0,0,1],[1,0,0]]
    X_train_clusters = cluster_enc.fit_transform(train_clusters.reshape(-1, 1))
    X_test_clusters = cluster_enc.transform(test_clusters.reshape(-1, 1))
    print(f"[DEBUG] Step 4 (ART1 Cluster Features) Shape: {X_train_clusters.shape}")

    # Assemble All Features #91
    X_train_final = np.hstack([X_train_basic, X_train_hebb, X_train_clusters])
    X_test_final = np.hstack([X_test_basic, X_test_hebb, X_test_clusters])
    print(f"[DEBUG] Step 5 (Final Assembled Input) Shape: {X_train_final.shape}")

    final_scaler = StandardScaler()
    X_train_final = final_scaler.fit_transform(X_train_final)
    X_test_final = final_scaler.transform(X_test_final)

    # 5. MLP Prediction with 10-Fold Ensemble (High Overlap)
    print("\n--- Step 5: MLP Ensemble (10-Fold Cross Validation) ---")
    print(f"DEBUG: Total Input Features for MLP: {X_train_final.shape[1]}")
    print("Strategy: 10-Fold CV (90% Training Overlap) + Minority Oversampling")
    
    from sklearn.model_selection import StratifiedKFold
    
    # 10-Fold = Train on 90%, Validate on 10% (High Overlap)
    kfold = StratifiedKFold(n_splits=10, shuffle=True, random_state=RANDOM_SEED)
    
    models_list = []
    fold_accuracies = []

    def build_mlp(input_dim):
        inp = layers.Input(shape=(input_dim,))
        # MODERATE MODEL for G1/G2 Variant
        x = layers.Dense(32, activation="relu", kernel_regularizer=tf.keras.regularizers.l2(0.02))(inp)
        x = layers.Dropout(0.5)(x)
        x = layers.Dense(16, activation="relu", kernel_regularizer=tf.keras.regularizers.l2(0.02))(x)
        x = layers.Dropout(0.5)(x)
        out = layers.Dense(1, activation="sigmoid")(x)
        return models.Model(inp, out)

    # Train 10 models
    for fold, (train_idx, val_idx) in enumerate(kfold.split(X_train_final, y_train)):
        print(f"\nTraining Fold {fold+1}/10...")
        
        X_fold_train, X_fold_val = X_train_final[train_idx], X_train_final[val_idx]
        y_fold_train, y_fold_val = y_train[train_idx], y_train[val_idx]
        
        # --- BALANCING WITH SMOTE (Better Generalization) ---
        from imblearn.over_sampling import SMOTE
        sm = SMOTE(random_state=RANDOM_SEED)
        X_balanced, y_balanced = sm.fit_resample(X_fold_train, y_fold_train)
        
        # Shuffle
        shuffle_idx = np.random.permutation(len(y_balanced))
        X_balanced = X_balanced[shuffle_idx]
        y_balanced = y_balanced[shuffle_idx]
        
        model = build_mlp(X_train_final.shape[1])
        model.compile(optimizer=optimizers.Adam(learning_rate=0.0005), loss="binary_crossentropy", metrics=["accuracy"])
        
        cb = [
            callbacks.EarlyStopping(monitor="val_loss", patience=20, restore_best_weights=True)
        ]
        
        # Train on BALANCED data
        history = model.fit(
            X_balanced, y_balanced,
            epochs=200,
            batch_size=16, #changed from 64 to 16
            validation_data=(X_fold_val, y_fold_val),
            callbacks=cb,
            verbose=0
        )
        
        # Evaluate fold
        val_pred = (model.predict(X_fold_val) >= 0.5).astype(int)
        acc = accuracy_score(y_fold_val, val_pred)
        print(f"Fold {fold+1} Accuracy: {acc*100:.2f}%")
        fold_accuracies.append(acc)
        models_list.append(model)

    print(f"\nAverage Cross-Validation Accuracy: {np.mean(fold_accuracies)*100:.2f}%")

    # Evaluation on strict TEST set (Ensemble Prediction)
    print("\n--- Final Evaluation on Test Set ---")
    # Average predictions from all 10 models
    y_prob_sum = np.zeros(len(X_test_final))
    for m in models_list:
        y_prob_sum += m.predict(X_test_final).ravel()
    
    y_prob = y_prob_sum / len(models_list)
    y_pred = (y_prob >= 0.5).astype(int)
    
    # No history plot for ensemble, just final results
    acc = accuracy_score(y_test, y_pred)
    print("\n===========================================")
    print(f" FINAL TEST ACCURACY: {acc*100:.2f}%")
    print("===========================================\n")
    print(classification_report(y_test, y_pred))

    # Plotting
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.plot(history.history['accuracy'], label='Train Accuracy')
    plt.plot(history.history['val_accuracy'], label='Val Accuracy')
    plt.title('Model Accuracy')
    plt.legend()
    
    plt.subplot(1, 2, 2)
    plt.plot(history.history['loss'], label='Train Loss')
    plt.plot(history.history['val_loss'], label='Val Loss')
    plt.title('Model Loss')
    plt.legend()
    
    plt.tight_layout()
    plt.savefig(f"{PLOTS}/training_history.png")
    plt.close()

    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(6,5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
    plt.title("Confusion Matrix")
    plt.ylabel("True")
    plt.xlabel("Predicted")
    plt.tight_layout()
    plt.savefig(f"{PLOTS}/confusion_matrix.png")
    plt.close()
    
    print(f"Saved plots (History + Confusion Matrix) to {PLOTS}")

    # 6. Personalized Recommendations
    print("\n--- Step 6: Personalized Recommendations ---")
    print("\nSample personalised recommendations (first 5 test students):")
    
    # We use df_test (raw data) and y_prob (predictions)
    # y_prob is already computed for X_test_final
    
    for i in range(min(5, len(df_test))):
        # 1) Get original row (for feature-based analysis)
        student_row = df_test.iloc[i]
        
        # 2) Get predicted probability (using our Classifier)
        prob = y_prob[i]
        
        # 3) Generate recommendations
        recs = generate_student_recommendations(student_row, g3_pred=prob, pass_threshold=0.5)
        
        print(f"\nStudent index {df_test.index[i]}")
        print(f"  Actual Pass: {student_row['pass']} (G3={student_row.get('G3', 'N/A')}), Predicted Prob: {prob:.2f}")
        print("  Recommendations:")
        for r in recs:
            print("   -", r)

if __name__ == "__main__":
    main()
