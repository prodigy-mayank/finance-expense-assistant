---
license: mit
task_categories:
- text-classification
language:
- en
tags:
- finance
- india
- upi
- transaction-categorization
---

# Synthetic Indian Bank Transaction Narrations

970 synthetic (text, category) pairs mimicking Indian bank/credit-card statement narrations —
built to train the [Sumeetgpt/indian-transaction-categorizer](https://huggingface.co/Sumeetgpt/indian-transaction-categorizer)
SetFit model.

## Why this exists

While building a personal finance app, we searched for a public dataset pairing real Indian
transaction narration formats (UPI, NEFT, IMPS, ACH) with spending-category labels, and found
none: datasets with real-looking Indian narration text have no category labels (built for
OCR/document-AI), and datasets with category labels use generic Western merchant names with an
"India" tag that doesn't reflect the actual narration shape. This dataset fills that specific gap.

## What's new in this version (v3)

Three categories added, driven by real gaps found running the trained model in production:
`Salary` (split out of `Income & Deposits` so recurring paycheck income is trackable on its own),
`Internal Transfer` (money moved between two accounts the same person/household owns), and
`Loan Payment` (loan EMI repayments, deliberately modeled as numeric-reference-only narrations so
a retail purchase paid via no-cost EMI, e.g. `EMI Uniqlo`, still maps to the actual thing bought
rather than to this category). See the model repo's card for the breaking-change note.

## How it was built

Entirely synthetically generated — see `synthetic_indian_generator.py` in this repo:
- **Real public brand names** (Swiggy, Zomato, BigBasket, PharmEasy, Netflix, Zerodha, IRCTC,
  etc.) and **real company names used only as generic employer examples** (Infosys, TCS, Akamai,
  etc.) — facts about which businesses/employers exist, not personal data.
- **Randomly generated** reference numbers, UPI VPAs, and person names (from a generic name
  pool) — nothing corresponds to any real person or transaction.
- Narration *shapes* mirror patterns reverse-engineered while building statement parsers for
  ICICI, HDFC, Axis, and Scapia, and while building a real-time bank-alert-email parser — not
  copied from any real statement or email content.
- ~65% bank-narration-code style (e.g. `UPI/Swiggy Instamart/swiggy@ybl/Payment/HDFC`), ~35%
  plain-language style (e.g. `"paid electricity bill BESCOM online"`), so a model trained on it
  handles both input styles.

**No real transaction data of any kind is included.**

## Schema

CSV with two columns:
- `text` — the synthetic narration/description
- `category` — one of 21 categories (Groceries, Eating Out, Kids Activities, Shopping &
  Clothing, Medicine & Pharmacy, Hospital & Medical, Utilities, Rent & Mortgage, Loan Payment,
  Transportation & Gas, Entertainment & Subscriptions, Travel, Insurance, Education, Personal
  Care, Investments & Savings Transfer, ATM & Cash, Fees & Interest, Salary, Income & Deposits,
  Internal Transfer)

## Regenerating / extending

```python
from synthetic_indian_generator import generate_dataset, write_csv

# more examples per category, and/or a different style mix
rows = generate_dataset(examples_per_category=100, natural_fraction=0.4, seed=1)
```

Add merchants to `MERCHANTS_BY_CATEGORY` or phrasings to `NATURAL_PHRASES_BY_CATEGORY` to extend
coverage. **Before publishing a retrained model from an edit**, re-run `scripts/evaluate_setfit.py`
and compare against the previous version — some plausible-looking additions (e.g. mixing
near-content-free reference-code narrations into a class that previously had clearer semantic
anchors) measurably hurt accuracy and confident-wrong rate in practice, not just in theory.

## License

MIT.
