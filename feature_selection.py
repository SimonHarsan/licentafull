import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier


def select_important_features(df, target_col="Attack_type", top_k=40):
    print("\n Starting feature selection using Random Forest...")

    
    data = df.copy()

    categorical_cols = ["proto", "service"]
    data = pd.get_dummies(data, columns=categorical_cols, drop_first=False)

    X = data.drop(columns=[target_col, "Unnamed: 0"], errors="ignore")
    y = data[target_col]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    rf = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)
    rf.fit(X_train, y_train)

    importances = rf.feature_importances_
    feature_names = X.columns

    importance_df = pd.DataFrame({
        "feature": feature_names,
        "importance": importances
    }).sort_values(by="importance", ascending=False)

    print("\n Top 15 features by importance:")
    print(importance_df.head(15).to_string(index=False))

    selected_features = importance_df.head(top_k)["feature"].tolist()

    print(f"\n Selected top {top_k} features for the neural network.")

    return selected_features, X_train, X_test, y_train, y_test
