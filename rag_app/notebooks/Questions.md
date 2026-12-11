### **Tier 1: Single-Point Factual Retrieval**  
*(Tests basic chunk retrieval and entity extraction)*

1. Who is the City Manager of Toronto as of the 2024 Annual Financial Report?
2. What credit rating did S&P Global assign to the City of Toronto in 2024?
3. How many new electric vehicle chargers did the City add to its corporate charging network in 2024?
4. What is the City’s target year for achieving net-zero community-wide GHG emissions under the TransformTO Net Zero Strategy?
5. Which firm audited the City of Toronto’s 2024 consolidated financial statements?
6. What was the total number of trees and shrubs planted by the City in 2024?

---

### **Tier 2: Numerical & Tabular Extraction**  
*(Tests ability to parse tables, units, and exact figures)*

7. What was the City’s total revenue for 2024, and what was the percentage increase from 2023?
8. What was the net book value of the City’s tangible capital assets (TCAs) as of December 31, 2024?
9. How much did the City’s long-term debt increase by in 2024 (in millions), and what was the primary driver?
10. What was the annual surplus for 2024 under the accrual basis, and what was the budgeted surplus under the PSAS-adjusted budget?
11. What was the balance of the City’s investments in Government Business Enterprises (GBEs) at year-end 2024?
12. What was the total amount of deferred revenue at the end of 2024, and what was the opening balance?

---

### **Tier 3: Comparative & Temporal Reasoning**  
*(Tests cross-year retrieval and calculation)*

13. By how much did the annual surplus increase in 2024 compared to 2023, and what percentage increase does that represent?
14. Compare the 2024 and 2023 net debt figures. What was the dollar increase in net debt, and what were the two main components driving the change?
15. How did the City’s property tax revenue change from 2023 to 2024, and what was the primary reason cited for the increase?
16. What was the difference between the 2024 actual total expenses and the 2024 PSAS-adjusted budget total expenses?
17. Compare the TTC pension plan’s actual rate of return on plan assets in 2024 versus 2023.

---

### **Tier 4: Multi-Hop & Cross-Section Synthesis**  
*(Tests ability to connect disparate sections—e.g., linking operational highlights to financial statements)*

18. The City issued $200 million in green bonds in 2024. What interest rate did these bonds bear, and what were three specific capital projects funded by the proceeds?
19. The City secured $1.2 billion in operating support over three years through the “New Deal” with Ontario. How much of this was recognized as revenue in 2024, and under which deferred revenue or government transfer line item was it reported?
20. The City moved 3,808 people out of shelters into permanent housing in 2024. Which divisional expense line item on the consolidated statement of operations would most likely capture the costs associated with this initiative, and what was the total expense for that division?
21. How does the City’s cash basis budget surplus/deficit differ from the accrual basis annual surplus, and why does the budget table show a $150M surplus while the consolidated statement of operations shows a $2,016M surplus?
22. The City planted 130,303 trees in 2024. Explain how this operational metric connects to the City’s climate-related financial disclosures and financial strategy.

---

### **Tier 5: Adversarial & Hallucination-Resistant Questions**  
*(Tests whether the pipeline stays grounded or invents answers)*

23. What was the City of Toronto’s credit rating from Moody’s in 2024? *(Trick: only S&P Global is mentioned; Moody’s is not cited.)*
24. How much did the City spend on the Eglinton Crosstown LRT (Line 5) construction in 2024? *(Trick: the document mentions a TOSA operating agreement but does not break out construction spending for this project.)*
25. What was the total revenue from the Vacant Home Tax in 2024? *(Trick: the document discusses the tax mechanism but does not state the total revenue collected in 2024.)*
26. Did the City of Toronto win the GFOA Canadian Award for Financial Reporting for its 2024 annual financial report? *(Trick: the award mentioned is for the 2023 report, not 2024.)*
27. What is the City’s debt service ratio limit set by Council, and what was the actual ratio in 2024? *(Trick: the limit of 15% is stated, but the actual ratio is only partially visible/fragmented in the OCR.)*

---

### **Tier 6: Policy & Methodology Reasoning**  
*(Tests understanding of accounting narratives and governance structure)*

28. Explain the difference between the City’s “accumulated surplus” and its “reserves and discretionary reserve funds,” and why the accumulated surplus cannot be used to fund future budgets.
29. What are the three newly adopted accounting standards mentioned in the financial highlights, and why did PS 3160 (Public Private Partnerships) not result in significant financial impacts?
30. Describe the City’s governance structure for climate-related risks under the TCFD framework. Which committee oversees infrastructure and environmental issues, and which body has ultimate approval authority?
31. Why are the Toronto Hydro Corporation and Toronto Parking Authority accounted for using the modified equity basis rather than full consolidation?
