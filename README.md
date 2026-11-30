

\# Kestrel Home — Returns Risk Prediction



A machine-learning system that ranks orders by their relative likelihood of being returned before dispatch.



The system is designed to help operations teams prioritise pre-dispatch confirmation calls. It is not an automatic order-hold or cancellation system.



\## 1. Business Problem



Kestrel Home wants to reduce the operational cost of product returns.



The operations policy estimates:

\- Average return handling cost: ₹1,150 per returned order.

\- Pre-dispatch confirmation call: ₹45 per completed call.

\- Historical confirmation-call pilot: approximately 35% of otherwise expected returns prevented on called orders.



The model produces a ranking score so the operations team can focus attention on higher-risk orders.



\## 2. Model and Validation



Two models were evaluated:

\- Logistic Regression

\- Random Forest



Logistic Regression was selected based on its stronger chronological validation ranking performance.



Validation design:

\- Training period: orders before 1 April 2026.

\- Validation period: 1 April to 30 June 2026.

\- Training observations after duplicate removal: 8,378.

\- Validation observations: 2,126.



Validation results:



| Metric | Logistic Regression |

|---|---:|

| ROC AUC | 0.7823 |

| Average Precision | 0.4062 |

| Precision at 0.50 | 26.04% |

| Recall at 0.50 | 66.53% |

| Top 10% risk-group return rate | 41.51% |

| Overall validation return rate | 11.52% |



The top 10% risk group had approximately 3.6 times the return rate of the overall validation population.



The model does not achieve or claim 95% accuracy. ROC AUC measures ranking ability, not classification accuracy.



The model's output is not a calibrated probability.



\## 3. Data Quality and Feature Decisions



The data audit identified:

\- 651 duplicated order IDs caused by CRM and partner-feed re-imports.

\- October 2025 order values recorded at approximately 100 times the expected amount.

\- Service and reverse-pickup fields containing information recorded after the dispatch decision.

\- Delivery notes containing private customer and operational information.



Actions:

\- Duplicate orders were reduced to one record per order, preferring CRM.

\- Order value was recomputed using product list price, quantity and discount.

\- Post-outcome service and pickup fields were excluded.

\- Delivery notes and direct customer/order identifiers were excluded from model features.



Customer and product attributes were joined for model development.



\## 4. Project Structure



```text

Kestrel-Returns-Risk/

│

├── app/

│   ├── main.py

│   └── index.html

│

├── data/

│   ├── raw/

│   └── processed/

│

├── models/

│   └── logistic\_regression.joblib

│

├── reports/

│   ├── validation\_model\_comparison.csv

│   └── evidence/

│

├── src/

│   ├── inspect\_data.py

│   ├── read\_policy.py

│   ├── deep\_audit.py

│   ├── train\_model.py

│   └── predict.py

│

├── predictions.csv

├── README.md

└── requirements.txt

```



Raw customer and operational data must remain private and must not be committed to a public repository.



\## 5. Installation



Requirements:

\- Python 3.10 or later, subject to package compatibility.

\- pip.



Create and activate a virtual environment.



Windows:



```cmd

python -m venv .venv

.venv\\Scripts\\activate

```



Install dependencies:



```cmd

pip install -r requirements.txt

```



\## 6. Train and Generate Predictions



Place the authorised input files in `data/raw/`:



\- train.csv

\- test\_unlabelled.csv

\- customers.csv

\- products.csv

\- sample\_submission.csv



Run:



```cmd

python src/predict.py

```



This trains the final Logistic Regression pipeline and generates:



\- `models/logistic\_regression.joblib`

\- `predictions.csv`



The prediction file contains one score for each unlabelled order.



A higher score indicates higher relative return risk.



\## 7. Start the API and Employee Screen



From the project root:



```cmd

python -m uvicorn app.main:app --reload

```



Open the employee screen:



http://127.0.0.1:8000



API health check:



http://127.0.0.1:8000/health



Interactive API documentation:



http://127.0.0.1:8000/docs



\## 8. API Endpoint



Endpoint:



`POST /predict`



The request contains a `features` object with the model's required engineered input fields.



Example request structure:



```json

{

&#x20; "features": {

&#x20;   "discount\_pct": 10,

&#x20;   "qty": 1,

&#x20;   "corrected\_order\_value": 22500,

&#x20;   "promised\_delivery\_days": 4,

&#x20;   "customer\_prior\_orders": 3,

&#x20;   "customer\_prior\_returns": 0,

&#x20;   "prior\_return\_rate": 0,

&#x20;   "order\_month": 7,

&#x20;   "order\_dayofweek": 2,

&#x20;   "order\_is\_weekend": 0,

&#x20;   "customer\_tenure\_days": 912,

&#x20;   "product\_age\_days": 546,

&#x20;   "warranty\_months": 12,

&#x20;   "sales\_channel": "app",

&#x20;   "payment\_mode": "prepaid\_upi",

&#x20;   "is\_gift": "N",

&#x20;   "pincode\_region": "62",

&#x20;   "city": "Nagercoil",

&#x20;   "state": "Tamil Nadu",

&#x20;   "shield\_member": "N",

&#x20;   "family": "Refrigerator",

&#x20;   "sku": "SKU001"

&#x20; }

}

```



Successful response includes:

\- `risk\_score`

\- `score\_type`

\- `interpretation`

\- `top\_model\_contributions`



The explanations show positive model contributions. They are model associations, not causal explanations.



\## 9. Business Recommendation



Use the model to prioritise confirmation calls rather than automatically holding orders.



A historical validation scenario for the top 20% risk group estimated:

\- 425 calls.

\- 31.06% observed return rate.

\- Approximately 46 returns potentially prevented, assuming the historical 35% call-pilot effect applies.

\- Estimated call cost: ₹19,125.

\- Estimated net benefit: ₹34,005.



This is a scenario estimate, not proven realised savings. A controlled operational pilot is required.



Shield customers should receive additional safeguards because they are a high-lifetime-value segment.



\## 10. Limitations



\- Validation covers one chronological holdout period.

\- The hidden test outcomes are not available.

\- Risk scores are not calibrated probabilities.

\- The historical call-pilot effect may not transfer to the current population.

\- Shield membership may represent a current customer snapshot rather than membership at the order date.

\- Manual UI input is used for the demonstration; live customer and product database integration is not included.

\- No automatic dispatch holds are implemented.

\- Model performance should be monitored for changes in customer, product and channel behaviour.



\## 11. Privacy and Data Handling



The source policy prohibits publishing customer and operational data in public repositories.



Do not commit raw source files, private delivery notes, customer records, or other sensitive operational information.



Obtain written approval or an approved private submission route before publishing prediction outputs containing real order identifiers.



\## 12. Cost



The system uses local Python inference and does not require a paid external AI API.



External API cost per prediction: ₹0.



At 700 predictions per month:



700 × ₹0 = ₹0 external API cost.



This excludes hosting, infrastructure, maintenance and staff time.



