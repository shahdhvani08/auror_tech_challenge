import os
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# Data structure definition with environment variable fallbacks
class Config:
    # Directory paths
    ROOT_DIR = Path(os.getenv('ROOT_DIR', '.'))
    DATA_DIR = ROOT_DIR / 'data'
    OUTPUT_DIR = ROOT_DIR / 'output'

    # Input CSV file path
    INPUT_CSV = os.getenv('INPUT_CSV', 'data/raw/data-scientist-challenge-dataset.csv')

    # Optional: Add more configuration as needed
    DEBUG = os.getenv('DEBUG', 'False').lower() == 'true'
    LOG_LEVEL = os.getenv('LOG_LEVEL', 'INFO')

# Create directories if they don't exist
Config.DATA_DIR.mkdir(parents=True, exist_ok=True)
Config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)