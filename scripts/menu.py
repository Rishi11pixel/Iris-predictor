import sys
import os
import pandas as pd
# Add src to Python path so imports work
sys.path.append(os.path.join(os.path.dirname(__file__), "../"))

from scripts.predict_sample import single_entry_prediction, manual_multiple_prediction, csv_prediction
from utils.data_cleaner import clean_data

def main_menu():
    while True:
        print("\n🌸 Iris Prediction & Data Utility Suite 🌸")
        print("------------------------------------------")
        print("1. Single Entry Prediction")
        print("2. Manual Multiple Prediction")
        print("3. CSV Prediction")
        print("4. CSV Cleaning")
        print("5. Exit")

        choice = input("\nEnter your choice (1-5): ").strip()

        if choice == '1':
            single_entry_prediction()

        elif choice == '2':
            manual_multiple_prediction()

        elif choice == '3':
            csv_prediction()

        elif choice == '4':
            path = input("Enter path of the CSV to clean: ").strip().strip('"')
            try:
                df = pd.read_csv(clean_data(path))
                print("\n✅ CSV cleaned successfully. Preview:")
                print(df.head())
            except Exception as e:
                print(f"\n❌ Error: {e}")

        elif choice == '5':
            print("\n👋 Exiting program. Goodbye!")
            break

        else:
            print("\n⚠️ Invalid choice. Please enter a number between 1 and 5.")

if __name__ == "__main__":
    main_menu()