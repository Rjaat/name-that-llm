"""Measure grouping coverage and purity using training prompts only."""
import pandas as pd

from topic_groups import topic_groups


def audit(frame):
    groups = topic_groups(frame.text)
    covered = sum(map(len, groups))
    pure = sum(len(rows) for rows in groups if frame.prompt_id.iloc[rows].nunique() == 1)
    print(f"rows={len(frame)} groups={len(groups)} covered={covered} in_pure_groups={pure}")


if __name__ == "__main__":
    train = pd.read_csv("data/train.csv")
    audit(train)
    for size in (2, 4, 8):
        audit(train.groupby("prompt_id").sample(n=size, random_state=42))
