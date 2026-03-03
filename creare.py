import pandas as pd
from sklearn.model_selection import train_test_split

DATASET_PATH = "RT_IOT2022.csv"  
TEST_PATH = "data/test.csv"

df = pd.read_csv(DATASET_PATH)

# stratified split 
train_df, test_df = train_test_split(
    df,
    test_size=0.2,
    random_state=42,
    stratify=df["Attack_type"]
)

test_df.to_csv(TEST_PATH, index=False)

print(f"[OK] test.csv created with {len(test_df)} samples")