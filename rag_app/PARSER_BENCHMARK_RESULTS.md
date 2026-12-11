# Parser Benchmark Results

## Test scope

- Run date: 2026-09-28
- Compared parsers: Cohere Parse, LlamaParse, IBM Docling
- Questions per contract: 5
- Successfully tested contracts: 9
- Total answer attempts: 135 (45 questions × 3 parser indexes)
- Retrieval was constrained by both the selected filename and parser index.
- `02_consulting_services_agreement.pdf` was not tested because it was not present in the indexed-document selector. The app contained contracts 01 and 03–10 plus `test2.pdf`.

## Average response time by contract

| Contract | Cohere Parse | LlamaParse | IBM Docling | Quality summary |
|---|---:|---:|---:|---|
| 01 Software Development | 2.12s | 2.63s | 3.10s | All five answers materially matched |
| 03 Supply & Purchase | 3.14s | 2.53s | 2.69s | Docling missed the products/goods question; other answers matched |
| 04 Equipment Lease | 2.97s | 6.64s | 3.55s | All five matched; one 19.1s LlamaParse response inflated its average |
| 05 Facilities Maintenance | 1.60s | 1.75s | 2.05s | Four matched; the shared guardrail blocked the emergency-call-rate question for all parsers |
| 06 Software License & Support | 2.23s | 1.85s | 2.67s | Key facts matched; Docling misstated which party's breach triggers 90-day export access |
| 07 Renovation Subcontract | 3.09s | 3.20s | 3.37s | All five materially matched |
| 08 Marketing Services | 2.39s | 2.76s | 2.36s | Four matched; the guardrail blocked only the Docling attempt for question 1 |
| 09 Data Processing | 4.50s | 3.12s | 3.43s | All five materially matched |
| 10 Professional Retainer | 2.82s | 2.12s | 2.40s | All five materially matched; the contract is silent on carry-forward hours |
| **Mean across contracts** | **2.76s** | **2.96s** | **2.85s** | |

## Main findings

1. **Answer quality was generally close.** Because retrieval, reranking, and generation were shared, most final answers differed mainly in wording and detail rather than their core facts.
2. **Cohere Parse had the lowest mean total time** across the nine tested contracts (2.76s), followed by Docling (2.85s) and LlamaParse (2.96s). The differences are small, and LlamaParse's mean includes one 19.1s outlier.
3. **The clearest parser-specific miss was Docling on contract 03, question 2.** It answered with generic intellectual-property/deliverable language instead of identifying hotel-grade bed linen, bath towels, table linen, and related textile goods.
4. **Docling had a smaller factual attribution error on contract 06, question 5.** It returned the correct 90-day period but said the customer breached; the clause applies when the licensor materially breaches and fails to cure.
5. **Guardrails affected the benchmark independently of parsing.** All three attempts for the facilities emergency-call hourly rate were blocked, and one Docling attempt for the marketing-services scope was blocked even though the other parsers answered the same question. These should be recorded as pipeline failures, not parser failures.
6. **The free Cohere trial limit affected wall-clock run time.** HTTP 429 responses triggered 20/40-second retries. The response-time figures above are backend success latencies and do not include the frontend retry waiting time.

## Conclusion

For these mostly text-based synthetic contracts, the three parsers performed similarly overall. Cohere Parse was marginally fastest and had no observed parser-specific factual miss in this sample. LlamaParse also had strong answer consistency but one latency outlier. Docling was competitive on speed and table extraction, but it produced one material retrieval/answer miss and one smaller attribution error. A stronger production evaluation should add ground-truth answers and score exact factual correctness, citation support, table preservation, and failure rate separately from latency.

## Benchmark integrity fix applied

Before the valid run, the `/api/query` agent path was found to ignore the `parser`, `doc_id`, and `filename` fields sent by the UI. The backend was corrected so those filters are added to agent state and passed into hybrid retrieval. Without this fix, results could mix chunks from different contracts and parser indexes.
