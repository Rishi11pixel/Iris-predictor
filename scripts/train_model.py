import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
import pickle
import os

def train_and_save_model():
    # === Load dataset ===
    data_path = "data/iris.csv"
    df = pd.read_csv(data_path)

    # === Rename columns for consistency ===
    df.columns = ['sepal_length', 'sepal_width', 'petal_length', 'petal_width', 'species']

    # === Separate features and target ===
    X = df[['sepal_length', 'sepal_width', 'petal_length', 'petal_width']]
    y = df['species']

    # === Encode labels ===
    le = LabelEncoder()
    y_encoded = le.fit_transform(y)

    # === Split dataset ===
    X_train, X_test, y_train, y_test = train_test_split(X, y_encoded, test_size=0.2, random_state=42)

    # === Standardize features ===
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # === Train model ===
    model = LogisticRegression(max_iter=200)
    model.fit(X_train_scaled, y_train)

    # === Evaluate ===
    acc = model.score(X_test_scaled, y_test)
    print(f"✅ Model trained successfully with accuracy: {acc:.2f}")

    # === Create model folder if not exists ===
    os.makedirs("model", exist_ok=True)

    # === Save model, encoder, and scaler ===
    pickle.dump(model, open("model/iris_model.pkl", "wb"))
    pickle.dump(le, open("model/label_encoder.pkl", "wb"))
    pickle.dump(scaler, open("model/scaler.pkl", "wb"))

    print("💾 Model, encoder, and scaler saved successfully in 'model/' folder.")

if __name__ == "__main__":
    train_and_save_model()
