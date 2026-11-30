\# Kestrel Home — Returns Risk Pilot Recommendation



\*\*To:\*\* Ritu Deshpande, Head of D2C Operations  

\*\*From:\*\* Returns Risk Project Team  

\*\*Date:\*\* 30 November 2026  

\*\*Subject:\*\* Pre-dispatch returns-risk model — recommended pilot



\## Recommendation



Deploy the returns-risk model initially as a decision-support tool for prioritising pre-dispatch confirmation calls. Do not automatically hold or reject orders based on its score.



The requested 95% accuracy target was not supported by the available validation evidence. The selected Logistic Regression model achieved a ROC AUC of \*\*0.7823\*\* and Average Precision of \*\*0.4062\*\* on a chronological holdout of 2,126 orders.



The overall validation return rate was 11.52%. The highest-risk 10% of orders had a 41.51% return rate, approximately 3.6 times the overall rate. This demonstrates useful ranking ability, not certainty about individual orders.



\## Financial case



The operations policy reports an average return handling cost of ₹1,150 and a completed confirmation-call cost of ₹45.



In the validation period, the top 20% risk group contained 425 orders with an observed return rate of 31.06%.



Assuming the historical confirmation-call pilot effect of 35% transfers to this group:



\- Estimated returns potentially prevented: 425 × 31.06% × 35% = approximately 46.

\- Estimated avoided return handling cost: approximately ₹53,130.

\- Confirmation-call cost: 425 × ₹45 = ₹19,125.

\- \*\*Estimated net benefit: approximately ₹34,005.\*\*



This is a scenario estimate, not guaranteed or realised savings. It assumes the historical pilot effect applies to the selected orders and excludes other operational costs.



\## Why not automatic holds?



Orders held for more than 24 hours are cancelled by customers approximately 12% of the time. The financial impact of those cancellations has not been provided. A blanket hold policy could therefore create additional customer and revenue losses.



Shield members are a high-lifetime-value segment with free returns and additional benefits. They should not be automatically held; their treatment should be reviewed separately.



\## Next-week action plan



1\. Run a controlled pilot on a manageable share of high-ranked orders, beginning with the top 10% if calling capacity is limited.

2\. Use confirmation calls to verify product selection, address and purchase intent.

3\. Record completed calls, customer responses, cancellations and eventual returns.

4\. Compare outcomes against a suitable control group to measure incremental returns prevented.

5\. Review Shield customer impact separately and monitor call costs, return rates and customer complaints.



\## Data and model safeguards



Duplicate CRM/partner-feed records were removed, October 2025 order values were corrected using product price, quantity and discount, and post-outcome service/pickup fields were excluded to reduce leakage.



The score is a relative ranking signal, not a calibrated return probability. The system should support employee judgement, not replace it. Model performance and data quality should be reviewed regularly.



\*\*Decision requested:\*\* Approve a controlled confirmation-call pilot, not blanket dispatch holds.

