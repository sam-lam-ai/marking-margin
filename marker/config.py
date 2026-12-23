"""Constants and paths shared by training, evaluation and the site build."""
from pathlib import Path

MARKS = (1, 2, 3, 4, 5, 6)
SKILLS = ("cohesion", "syntax", "vocabulary", "phraseology", "grammar", "conventions")
SEED = 7
MIN_WORDS = 50
MAX_TOKENS = 1024
SIZE = "68m"  # the Ettin encoder, chosen by the speed test (docs/decisions.md)
COVERAGE = 0.90
HANDOVER_SHARE = 0.30
DEV_SIZE = 1000
LLM_PROMPT_DEV = 200
LLM_TEST = 600
MIN_GROUP = 200
TOP = 20  # the teachers' scale for the Chinese students' exam essays runs from 0 to 20
RUN_LIMIT = 40
LOOK_LIMIT = 2
TEST_TOPICS = ("Driverless cars", "Facial action coding system", "Exploring Venus", "The Face on Mars",
               '"A Cowboy Who Rode the Waves"')
OLDER_ONLY_TOPICS = ("Car-free cities", "Does the electoral college work?")

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
VAR = ROOT / "var"
RESULTS = ROOT / "eval" / "results"
