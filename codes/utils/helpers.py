# utils/helpers.py
# Purpose: Provides common utility functions for data I/O, ensuring
# consistent data handling across all scripts.

import json
import pandas as pd
from typing import List, Dict, Any

def load_excel_to_lod(file_path: str) -> List[Dict[str, Any]]:
    """
    Reads an Excel file and converts it into a list of dictionaries.
    Each row in the Excel sheet becomes a dictionary in the list.

    Args:
        file_path (str): The path to the .xlsx file.

    Returns:
        List[Dict[str, Any]]: A list of dictionaries representing the data.
    """
    try:
        df = pd.read_excel(file_path)
        # Convert DataFrame to a list of dictionaries, handling potential NaN values
        return df.where(pd.notna(df), None).to_dict('records')
    except FileNotFoundError:
        print(f"Error: The file '{file_path}' was not found.")
        return []
    except Exception as e:
        print(f"An error occurred while reading the Excel file '{file_path}': {e}")
        return []

def save_jsonl(data: List[Dict[str, Any]], file_path: str):
    """Saves a list of dictionaries to a .jsonl file, one JSON object per line."""
    try:
        with open(file_path, 'w', encoding='utf-8') as f:
            for item in data:
                f.write(json.dumps(item, ensure_ascii=False) + '\n')
    except Exception as e:
        print(f"An error occurred while saving to .jsonl file '{file_path}': {e}")


def save_to_csv(data: List[Dict[str, Any]], file_path: str):
    """Saves a list of dictionaries to a .csv file using pandas for robustness."""
    try:
        df = pd.DataFrame(data)
        df.to_csv(file_path, index=False, encoding='utf-8-sig')
    except Exception as e:
        print(f"An error occurred while saving to .csv file '{file_path}': {e}")