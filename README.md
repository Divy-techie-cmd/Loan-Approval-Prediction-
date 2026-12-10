# 🏦 Loan Approval Prediction

Predict loan approval with Python, Scikit-learn and Streamlit. Compares four classification models on synthetic applicant data such as income, credit score and EMI, gives an instant eligibility score in an interactive dashboard and flags borderline cases for review.

## Features & Workflow
* **Synthetic Data (`src/generate_data.py`):** 5,000 loan applications.
* **Modelling (`src/model.py`):** Adds `loan_to_income` and `emi_to_income`, then compares Logistic Regression, Random Forest, Extra Trees and Gradient Boosting by ROC-AUC.
* **Decisions (`main.py` & `app.py`):** Exports a manual review queue and provides an eligibility scorer.

## Project Structure
```
Loan-Approval-Prediction/
├── app.py
├── main.py
├── requirements.txt
├── LICENSE
├── src/
│   ├── generate_data.py
│   ├── data_loader.py
│   └── model.py
└── outputs/
```

## Run Locally
```bash
git clone https://github.com/Divya-techie-cmd/Loan-Approval-Prediction.git
cd Loan-Approval-Prediction
python -m venv .venv
.venv\Scripts\activate     # Windows (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
python src/generate_data.py
python main.py
streamlit run app.py
```

## Author
**Divytosh Upadhyay** — [GitHub](https://github.com/Divya-techie-cmd)
