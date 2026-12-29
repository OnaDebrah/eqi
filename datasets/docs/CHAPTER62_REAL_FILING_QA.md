# Chapter 62 real-filing QA case

## Experiment record

- **ID:** C62-REAL-SEC-01
- **Source:** Apple FY2025 Form 10-K, accession 0000320193-25-000079; filed 2025-10-31; fiscal year ended 2025-09-27.
- **Document scope:** A short excerpt from the SEC filing's product and service sales table, services gross-margin table, and operating-expense table. Only the excerpt needed for six questions was sent to the model.
- **Model:** DeepSeek API alias `deepseek-flash`; one request, temperature 0, JSON response mode. The alias is not an immutable checkpoint identifier.
- **Tasks:** Five answerable numeric extraction or calculation questions and one unsupported question requiring abstention.
- **Evaluation:** Numeric normalization against a manually specified answer key; citation check tests whether each returned quote exactly occurs in the supplied excerpt. No human semantic-entailment review was performed.

## Result

All six answers matched the expected value or abstention. Each of the five answerable items had an exact quote span in the supplied excerpt. Services sales growth computed from the reported values is 13.506%, or 13.5% to one decimal place; the filing's table reports the change rounded to 14%.

The single response used 1,843 total tokens and took 3.88 seconds in this run. These figures are descriptive for one API call, not stable latency or cost estimates. Since the excerpt is provided directly, this case tests extraction, arithmetic, citation formatting, and abstention, but not retrieval, long-context reasoning, or point-in-time model knowledge. The model may have seen the public filing in training, and no evidence-free control was run. Six questions on one issuer and one filing do not establish general model accuracy.

## Reproduction

With `DEEPSEEK_API_KEY` set in the local environment or root `.env`:

```sh
MPLCONFIGDIR=/tmp/qie-mpl .venv/bin/python research/experiments/ch62/run_filing_qa.py
```

The runner writes the exact request, response, scored output, and input/output hashes under `research/experiments/ch62/real_filing/`. It does not write the API key into any artifact. The source filing is available at [SEC EDGAR](https://www.sec.gov/Archives/edgar/data/320193/000032019325000079/aapl-20250927.htm).
