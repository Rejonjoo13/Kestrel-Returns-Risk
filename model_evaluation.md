\# Kestrel Home — Returns Risk Model Evaluation



\*\*Project:\*\* Pre-dispatch Returns Risk Prediction  

\*\*Evaluation date:\*\* 30 November 2026



\## 1. Objective



Build a machine-learning model that ranks orders by their likelihood of being returned, allowing operations teams to prioritise pre-dispatch confirmation calls.



The model is intended as a decision-support tool, not an automatic dispatch-blocking system.



\## 2. Dataset



| Description | Records |

|---|---:|

| Original labelled training records | 11,155 |

| Records after duplicate removal | 10,504 |

| Training records before validation cutoff | 8,378 |

| Chronological validation records | 2,126 |

| Unlabelled test records scored | 2,096 |



The validation period covers April–June 2026. The training period ends before April 2026.



The return rate was 11.40% in training and 11.52% in validation.



\## 3. Data preparation



The following data-quality steps were performed:



\- Removed duplicate order records, preferring CRM records over partner-feed duplicates.

\- Corrected inconsistent order values using product price, quantity and discount.

\- Joined customer and product attributes.

\- Created customer history, product age, order timing and regional features.

\- Excluded order and customer identifiers from model features.

\- Excluded delivery notes because they may contain private delivery information.

\- Excluded post-outcome service events and pickup timestamps to prevent data leakage.



\## 4. Model comparison



Two models were evaluated using the same chronological validation split.



| Metric | Logistic Regression | Random Forest |

|---|---:|---:|

| ROC AUC | 0.7823 | 0.7639 |

| Average Precision | 0.4062 | 0.3613 |

| Precision at 0.50 | 0.2604 | 0.3535 |

| Recall at 0.50 | 0.6653 | 0.4286 |

| Precision in top 10% ranked orders | 0.4151 | 0.4057 |



Logistic Regression was selected because it achieved better ROC AUC, average precision and top-10% ranking performance.



\## 5. Ranking performance



The validation return rate was 11.52%.



Among the highest-risk 10% of validation orders, the observed return rate was 41.51%.



This is approximately 3.6 times the overall validation return rate.



The result suggests that the model can help prioritise orders for additional confirmation.



The model score is a ranking score and must not be interpreted as a calibrated probability of return.



\## 6. Illustrative business impact



Business assumptions supplied for the exercise:



\- Average return handling cost: ₹1,150.

\- Pre-dispatch confirmation call cost: ₹45.

\- Historical confirmation-call pilot prevention assumption: 35% of returns among called orders.



For the top 10% of validation orders:



\- Orders selected: 212.

\- Observed return rate: 41.51%.

\- Estimated returns potentially prevented: approximately 31.

\- Estimated avoided return handling cost: approximately ₹35,420.

\- Estimated call cost: ₹9,540.

\- Illustrative net benefit: approximately ₹25,880.



These are scenario estimates, not proven realised savings. The 35% prevention assumption requires a controlled pilot to validate.



\## 7. Limitations and risks



\- Only one chronological validation period was evaluated.

\- The model has not been tested on future production outcomes.

\- Class-weighted Logistic Regression scores are not calibrated probabilities.

\- Customer Shield status may represent a current snapshot rather than status at order time.

\- Customer behaviour and product return patterns may change.

\- The historical call-prevention estimate is not a causal estimate from this model.

\- The financial cost of cancellations caused by dispatch holds is not fully known.

\- A 95% accuracy target was not achieved or claimed.



\## 8. Recommendation



Use the model to prioritise pre-dispatch confirmation calls rather than automatically holding or rejecting orders.



Start with a controlled pilot, compare called orders against a suitable control group, and monitor:



\- Actual returns prevented.

\- Call completion and cost.

\- Customer cancellations.

\- Shield-member outcomes.

\- Net financial benefit.



Review model performance regularly before expanding operational use.



\## 9. Reproducibility



The project includes:



\- Python data preparation and training scripts.

\- A prediction-generation script.

\- FastAPI prediction endpoint.

\- Employee-facing web interface.

\- Dependency list and README instructions.



The final prediction file contains 2,096 scored test orders. Customer and operational data must remain private and must not be published without authorisation.

