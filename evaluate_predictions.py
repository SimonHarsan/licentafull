import pandas as pd
import matplotlib.pyplot as plt


# Load predictions

PRED_PATH = "results/predictions.csv"
df = pd.read_csv(PRED_PATH)

assert "predicted_label" in df.columns, "Missing predicted_label column!"


# Distribution

counts = df["predicted_label"].value_counts()
percent = counts / counts.sum() * 100

summary = pd.DataFrame({
    "count": counts,
    "percentage (%)": percent.round(2)
})

print("\n===== Prediction Distribution =====\n")
print(summary)

# Save summary
summary.to_csv("results/prediction_distribution.csv")


# Plot

plt.figure(figsize=(10, 6))
counts.plot(kind="bar")
plt.title("Prediction Distribution on Test Set")
plt.xlabel("Predicted Class")
plt.ylabel("Number of Samples")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig("results/prediction_distribution.png")
plt.show()

print("\n✔ Distribution saved to results/prediction_distribution.csv")
print("✔ Plot saved to results/prediction_distribution.png")