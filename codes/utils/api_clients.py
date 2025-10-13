# utils/api_clients.py
# Purpose: Centralized client for interacting with various LLM APIs.
# Handles API keys, requests, and basic retry logic.

import os
import time
from openai import OpenAI
# import anthropic  # Example for another provider
# import google.generativeai as genai # Example for another provider

# --- Initialize clients from environment variables for security ---
# Ensure you have OPENAI_API_KEY set in your environment
client_openai = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
# client_anthropic = anthropic.Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))

def get_model_response(model_name: str, prompt: str, temperature: float = 0.0, max_retries: int = 5) -> str:
    """
    Gets a response from a specified large language model with retry logic.
    This function is designed to be extensible for various models.

    Args:
        model_name (str): The identifier for the model (e.g., 'gpt-4o').
        prompt (str): The input prompt for the model.
        temperature (float): The sampling temperature. Defaults to 0.0 for deterministic output.
        max_retries (int): Maximum number of retries on transient errors.

    Returns:
        str: The model's response text, or an error message if all retries fail.
    """
    retries = 0
    while retries < max_retries:
        try:
            # --- OpenAI Models ---
            if model_name.startswith('gpt'):
                response = client_openai.chat.completions.create(
                    model=model_name,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=temperature,
                )
                return response.choices[0].message.content.strip()

            # --- Placeholder for other models ---
            # elif model_name.startswith('claude'):
            #     # ... Claude API call logic ...
            #     pass

            else:
                raise ValueError(f"Model '{model_name}' is not supported in this client.")

        except Exception as e:
            retries += 1
            print(f"Error calling model {model_name}: {e}. Retrying ({retries}/{max_retries})...")
            time.sleep(2 ** retries) # Exponential backoff

    return f"ERROR: Failed to get response from {model_name} after {max_retries} retries."