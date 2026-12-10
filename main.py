"""Train loan approval models and export the leaderboard, review queue and chart."""
from pathlib import Path
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.data_loader import load_data
from src.model import train_and_evaluate

ROOT = Path(__file__).resolve().parent
OUT, MODELS = ROOT / "outputs", ROOT / "models"


def main():
    OUT.mkdir(exist_ok=True)
    MODELS.mkdir(exist_ok=True)
    board, best_name, best, results = train_and_evaluate(load_data())
    review = results[results["decision"] == "Manual Review"]
    board.to_csv(OUT / "model_leaderboard.csv", index=False)
    review.to_csv(OUT / "manual_review_queue.csv", index=False)
    joblib.dump(best, MODELS / "best_loan_model.joblib")

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.barh(board["model"][::-1], board["roc_auc"][::-1])
    ax.set(title="Loan Model Comparison (ROC-AUC)", xlabel="ROC-AUC")
    fig.tight_layout()
    fig.savefig(OUT / "model_comparison.png", dpi=150)

    print(board.to_string(index=False))
    print(f"\nBest model: {best_name} | Manual reviews: {len(review)}")


if __name__ == "__main__":
    main()
