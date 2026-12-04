"""Fixed settings shared by the experiment runner and report."""

POOL = 60
BUDGET = 5
CANDIDATES = 32
SEEDS = (17, 29, 43)
DENSE_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
PAIR_MODEL = "cross-encoder/ms-marco-MiniLM-L6-v2"
READER_MODEL = "google/flan-t5-base"
DENSE_LIMIT = 192
PAIR_LIMIT = 224
READER_DOC_LIMIT = 148
CELLS = {"A": (False, "regular"), "B": (False, "mixed"),
         "C": (True, "regular"), "D": (True, "mixed")}
VARIANTS = ("bm25", "dense", "hybrid", "sparse2", "sparse4", "hybrid2", "hybrid4")
