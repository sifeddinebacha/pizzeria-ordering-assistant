import os

# Application Configuration
MODEL_NAME = "gpt-4o" # Placeholder, can be swapped for Ollama/HF
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
RESTAURANTS_FILE = os.path.join(DATA_DIR, "restaurants.json")
TEST_SET_FILE = os.path.join(DATA_DIR, "test_set.json")

# Multilingual Settings
SUPPORTED_LANGUAGES = ["fr", "ar", "dz"]
DEFAULT_LANG = "fr"
