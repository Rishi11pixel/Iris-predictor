import sys
import os
import pandas as pd
# Add project root to path (for imports to work no matter where you run)
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from utils.data_cleaner import clean_data

def clean_csv():
    file_path = input("Enter path of the CSV to clean: ").strip().strip('"')

    if not os.path.exists(file_path):
        print("❌ Error: File not found. Please check the path and try again.")
        return

    try:
        cleaned_path = clean_data(file_path)
        print(f"🎉 Cleaning successful! Cleaned file saved at:\n{cleaned_path}")
        df_cleaned = pd.read_csv(cleaned_path)
        print(df_cleaned.head())
    except Exception as e:
        print(f"❌ Error while cleaning: {e}")

if __name__ == "__main__":
    clean_csv()
