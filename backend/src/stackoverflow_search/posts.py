"""Load full question posts after ranking, without keeping all bodies in RAM."""
import pandas as pd

from . import paths


def load_posts(hits, csv_path=None):
    """Add raw bodies and post links while preserving the ranked result order."""
    posts = hits.copy()
    bodies = {}
    wanted = set(posts["question_id"])
    if wanted:
        source = csv_path if csv_path is not None else paths.questions_path()
        with pd.read_csv(source, encoding="ISO-8859-1", usecols=["Id", "Body"],
                         keep_default_na=False, chunksize=8192) as chunks:
            for chunk in chunks:
                selected = chunk[chunk["Id"].isin(wanted)]
                bodies.update(zip(selected["Id"], selected["Body"]))
                wanted.difference_update(selected["Id"])
                if not wanted:
                    break
        if wanted:
            raise ValueError("Some ranked posts are missing from the raw dataset.")
    posts["body"] = posts["question_id"].map(bodies)
    posts["url"] = posts["question_id"].map(lambda question_id: f"https://stackoverflow.com/questions/{question_id}")
    return posts
