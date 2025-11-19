import pickle
import pandas as pd
import os

# === Load model, label encoder, and scaler ===
MODEL_PATH = "model/iris_model.pkl"
ENCODER_PATH = "model/label_encoder.pkl"
SCALER_PATH = "model/scaler.pkl"

# Check if all necessary files exist
for file_path in [MODEL_PATH, ENCODER_PATH, SCALER_PATH]:
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Required file '{file_path}' not found. Please train the model first.")

model = pickle.load(open(MODEL_PATH, "rb"))
le = pickle.load(open(ENCODER_PATH, "rb"))
scaler = pickle.load(open(SCALER_PATH, "rb"))

# === Feature order expected by the model ===
features = ['sepal_length', 'sepal_width', 'petal_length', 'petal_width']


# === Single Entry Prediction ===
def single_entry_prediction():
    print("\nEnter flower measurements:")
    try:
        data = [float(input(f"{f}: ")) for f in features]
        df = pd.DataFrame([data], columns=features)
        scaled_data = scaler.transform(df)
        prediction = model.predict(scaled_data)
        species = le.inverse_transform(prediction)
        print(f"\nPredicted Species: {species[0]}")
    except ValueError:
        print("❌ Invalid input. Please enter valid numeric values.")


# === Manual Multiple Predictions ===
def manual_multiple_prediction():
    print("\nEnter flower measurements for multiple entries.")
    print("Type 'done' when finished.\n")

    entries = []
    while True:
        entry = []
        for f in features:
            val = input(f"{f}: ")
            if val.lower() == "done":
                break
            try:
                entry.append(float(val))
            except ValueError:
                print("❌ Invalid value, please re-enter.")
                break
        else:
            entries.append(entry)
            print("✅ Entry added.\n")
            continue
        break

    if not entries:
        print("⚠️ No entries provided.")
        return

    df = pd.DataFrame(entries, columns=features)
    scaled_data = scaler.transform(df)
    predictions = model.predict(scaled_data)
    species = le.inverse_transform(predictions)
    df["Predicted_Species"] = species

    print("\n=== Prediction Results ===")
    print(df)
    print()


# === CSV File Prediction ===
def csv_prediction():
    file_path = input("\nEnter path of the CSV file: ").strip('"')

    if not os.path.exists(file_path):
        print("❌ File not found. Please check the path and try again.")
        return

    df = pd.read_csv(file_path)

    # Ensure required columns exist
    missing_cols = [f for f in features if f not in df.columns]
    if missing_cols:
        print(f"❌ Missing columns in CSV: {missing_cols}")
        return

    scaled_data = scaler.transform(df[features])
    predictions = model.predict(scaled_data)
    species = le.inverse_transform(predictions)
    df["Predicted_Species"] = species

    output_path = os.path.splitext(file_path)[0] + "_predicted.csv"
    df.to_csv(output_path, index=False)

    print(f"\n✅ Predictions saved to: {output_path}")
