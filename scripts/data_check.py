import pandas as pd

train = pd.read_csv("data/raw/train.csv")
test = pd.read_csv("data/raw/test.csv")

print("rows:", len(train), len(test))
print("nulls:", train.isna().sum().to_dict(), test.isna().sum().to_dict())
print(
    "empty text:",
    (train["text"].str.strip() == "").sum(),
    (test["text"].str.strip() == "").sum(),
)
print("dup rows:", train.duplicated().sum(), test.duplicated().sum())
print(
    "dup texts:",
    train["text"].duplicated().sum(),
    test["text"].duplicated().sum(),
)
print("labels:", train["category"].nunique(), test["category"].nunique())
print("same label set:", set(train["category"]) == set(test["category"]))
overlap = test["text"].str.strip().isin(train["text"].str.strip()).sum()
print("test texts also in train:", overlap)
vc = train["category"].value_counts()
print("class size min/max:", vc.min(), vc.max())
