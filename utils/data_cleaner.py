import pandas as pd
import os

def clean_data(input_path):
    """
    Cleans a CSV file by:
    - Removing duplicate rows
    - Dropping rows with missing values
    - Stripping whitespace from column names
    - Saving the cleaned version in the same directory
    """

    # ✅ Read the CSV into DataFrame
    df = pd.read_csv(input_path)

    # ✅ Basic cleaning
    df.columns = df.columns.str.strip()          # remove stray spaces in headers
    df = df.drop_duplicates()                    # remove duplicates
    df = df.dropna()                             # remove missing rows
    df.reset_index(drop=True, inplace=True)      # reset index

    # ✅ Save cleaned version
    base, ext = os.path.splitext(input_path)
    output_path = f"{base}_cleaned{ext}"
    df.to_csv(output_path, index=False)

    print(f"✅ Cleaned CSV saved to: {output_path}")
    print(f"📊 Rows before: {len(df.index)}")
    print(f"📊 Columns: {len(df.columns)}")

    return output_path
