
# Kestrel Home — Returns Risk Model

A machine-learning prototype that ranks orders by their relative likelihood of being returned, helping the operations team prioritise pre-dispatch customer confirmation calls.

## Business objective

Reduce avoidable return-related costs by identifying orders that may benefit from a confirmation call before dispatch.

The model is a decision-support tool. It does not automatically reject, cancel, or hold orders.

## Model approach

- Logistic Regression was selected as the primary ranking model.
- Random Forest was evaluated as a comparison model.
- Validation used a chronological train/validation split.
- Features include order details, product information, customer history, and selected location information.
- Post-outcome fields, private delivery notes, and direct identifiers are excluded from model features.

## Validation results

| Metric | Logistic Regression |
|---|---:|
| ROC AUC | 0.7823 |
| Average Precision | 0.4062 |
| Validation records | 2,126 |
| Validation return rate | 11.52% |
| Top 10% precision | 41.51% |

These are historical validation results, not a guarantee of future performance. The model score is a ranking score, not a calibrated probability.

See [model evaluation](reports/model_evaluation.md) for details, assumptions, limitations, and the financial scenario.

## Project structure

```text
Kestrel-Returns-Risk/
│
├── src/
│   ├── inspect_data.py
│   ├── read_policy.py
│   ├── deep_audit.py
│   ├── train_model.py
│   └── predict.py
│
├── app/
│   ├── main.py
│   └── index.html
│
├── reports/
│   └── model_evaluation.md
│
├── README.md
├── requirements.txt
├── memo_to_ritu.md
└── .gitignore
```

## Setup

Use Python 3.10 or later with compatible package versions.

Create and activate a virtual environment:

```bash
python -m venv .venv
```

Windows:

```cmd
.venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Data and model setup

The original customer and operational datasets are confidential and are not included in this public repository.

To train and generate predictions, obtain the authorised input datasets through the approved engagement-team channel and place them in the expected local `data/raw/` directory.

Run the model pipeline:

```bash
python src/train_model.py
python src/predict.py
```

The prediction script generates `predictions.csv` locally. This file contains order identifiers and must only be shared through an approved private submission channel. It is intentionally not published in this repository.

The trained model artifact is also generated locally and is not committed.

## Run the API

After the model artifact has been generated locally:

```bash
python -m uvicorn app.main:app --reload
```

Open the application:

- Interface: http://127.0.0.1:8000
- API documentation: http://127.0.0.1:8000/docs
- Health check: http://127.0.0.1:8000/health

The interface demonstrates a manually entered order. It is a prototype and is not connected to a live order-management system.

## Business recommendation

Pilot the model as a prioritisation aid for confirmation calls. Start with a manageable group of high-ranking orders, monitor actual returns and operational outcomes, and review the results before expanding.

Do not introduce automatic dispatch holds based solely on the model score.

## Limitations

- Historical patterns may change over time.
- Model scores are not calibrated probabilities.
- Feature associations do not establish causation.
- The estimated financial benefit depends on assumptions about call effectiveness and avoided return costs.
- Customer and operational data must remain confidential.

## Privacy

Do not upload raw customer data, operational records, real order identifiers, private screenshots, or generated prediction files to this public repository.

## Author

Returns Risk Project — Kestrel Home take-home assignment.
