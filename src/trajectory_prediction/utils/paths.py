from pathlib import Path
from dotenv import load_dotenv
import os


# Предоставляет удобный доступ к полным путям
BASE_DIR = Path(__file__).resolve().parents[3]
PARAMS_DIR = BASE_DIR.joinpath("params")
load_dotenv(PARAMS_DIR.joinpath(".env.params"))
DATA_DIR = BASE_DIR.joinpath("data")
ARTIFACTS_DIR = BASE_DIR.joinpath(os.getenv("SAVE_DIR"))

