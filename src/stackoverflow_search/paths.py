"""Project paths and the pinned source dataset."""
from dataclasses import dataclass
from pathlib import Path

MODEL_NAME = "sentence-transformers/all-mpnet-base-v2"
DATASET = "stackoverflow/stacksample/versions/2"
DIMENSIONS = 768


@dataclass(frozen=True)
class ProjectPaths:
    root: Path

    def __post_init__(self):
        object.__setattr__(self, "root", Path(self.root).resolve())

    @property
    def embeddings(self):
        return self.root / "data" / "embeddings"

    @property
    def cache(self):
        return self.root / "data" / "cache"

    @property
    def results(self):
        return self.root / "results"

    def questions_file(self):
        local = self.root / "data" / "raw" / "Questions.csv"
        if local.is_file():
            return local
        import kagglehub
        return Path(kagglehub.dataset_download(DATASET)) / "Questions.csv"
