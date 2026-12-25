# Known Data Issues in FinBase Knowledge Base PDFs

All six PDFs (`sample_1.pdf` – `sample_6.pdf`) have Effective Date: October 1, 2026. These issues must **not** be silently altered; conflicts must be stated and cited, malformed amounts flagged as unclear, and all items covered in the Phase 4 evaluation set.

---

## Global / Cross-Document Issues
1. **Broken Rupee Symbol (`₹` → `■`)** — *All 6 PDFs, all pages*
   - The Indian Rupee symbol (`₹`) renders and extracts as `■` (U+25A0), e.g., `■1,000`. Cleaning converts `■` before numeric amounts to `₹`.
2. **Literal Markdown Syntax** — *All 6 PDFs, multiple pages*
   - Raw `**bold**` markers, TOC anchor links (`[Section 1: ...](#section-1)`), and backticks appear in the PDF text.
3. **Massive Boilerplate & FAQ Repetition** — *All 6 PDFs*
   - Sections 4–20 (or 6–20 / 7–20) repeat near-identical standards 14–17 times per PDF, differing only by section number and standard/rule/metric codes.
   - Section 23 in each PDF repeats 10 unique FAQs 10 times (`Q001`–`Q100`), differing only by clause IDs and rotating metadata footer codes (e.g., `PL-01`–`PL-04` and `Risk Level 1`–`3` in `sample_5.pdf`, `WLT-CAT-01`–`04` in `sample_1.pdf`, `node 1`–`5` in `sample_2.pdf`, `SAV-CAT-01`–`03` in `sample_4.pdf`, `KYC-SEC-DIR-01`–`03` in `sample_6.pdf`).
   - *Rule*: Merge FAQ entries whose question and answer match (ignoring clause numbers, line wrapping, and the bulleted footer), keeping all codes and pages in metadata. Merge repeated sections identical apart from section number or clause code, keeping all sections, codes, and pages in metadata. Preserve FAQ-only facts (e.g., UPI fees, cancelling a UPI payment, DICGC insurance).

---

## `sample_1.pdf` (Fixed Deposits & Wealth Products)
- **3-Year FD Rate Overlap** — *Section 1, p. 1*
  - The FD rate table lists both `2 years to 3 years` (`7.25% p.a.` regular / `7.75% p.a.` senior) and `3 years to 5 years` (`7.00% p.a.` regular / `7.50% p.a.` senior). A **3-year FD** falls into two rate rows without specifying whether 3 years exactly belongs to the lower or upper bucket.
- **Missing TOC Section** — *TOC p. 1 vs body p. 8*
  - Table of Contents lists `Section 21: Master Fixed Deposit Interest Rate Matrix`, but the body jumps from Section 20 directly to Section 22.

---

## `sample_2.pdf` (Payments, UPI & Refund Settlement)
- **Conflicting Delay Compensation Trigger & SLA** — *Section 2 (p. 2) vs Section 21 (p. 8)*
  - Section 2 states delayed reversal compensation (`₹100` per calendar day) starts after `T+2 business days`.
  - Section 21 (Master Auto-Reversal SLA and Compensation Matrix) lists `T+5` as the delay compensation trigger for **P2M Merchant Online Debit Failed**, **ATM Cash Not Dispensed**, and **POS Card Transaction Failed**, and gives **POS Card Transaction Failed** a `T+3 Business Days` FinBase Standard SLA (while Regulatory SLA is `T+5 Days`).
- **Missing TOC Section** — *TOC p. 1 vs body p. 8*
  - Table of Contents lists `Section 22: Dispute Arbitration and Chargeback Workflow`, but the body jumps from Section 21 directly to Section 23.

---

## `sample_3.pdf` (Credit Cards)
- **Late Payment Fee Gap at Exactly `₹500`** — *Section 21, p. 9*
  - The Master Schedule of Credit Card Fees lists `Late Payment Fee (< ₹500 balance)` (`₹0`) and `Late Payment Fee (₹501 - ₹5,000)` (`₹400 + GST`), leaving a balance of **exactly `₹500`** uncovered.
- **Forex Markup GST Omission in Section 1** — *Section 1.2 & 1.3 (p. 2) vs Section 21 (p. 9)*
  - Section 1.2 (Luxe: `1.50%`) and Section 1.3 (Metal: `1.00%`) omit `+ GST`, whereas Section 21 specifies `3.50% + GST` (Neo), `1.50% + GST` (Luxe), and `1.00% + GST` (Metal). *Rule*: State the GST as given in Section 21 and cite it.
- **Annual Fee Waiver Period Wording** — *Section 1.2 (p. 2) vs Section 23 FAQ Q002 (p. 10)*
  - Section 1.2 states spend is measured "in the preceding membership year", while FAQ Q002 states "in the previous calendar year".
- **Missing TOC Section** — *TOC p. 1 vs body p. 9*
  - Table of Contents lists `Section 22: Reward Points Accrual and Redemption Matrix`, but the body jumps from Section 21 directly to Section 23.

---

## `sample_4.pdf` (Savings Accounts & Banking Operations)
- **Malformed Contactless Tap Daily Limit** — *Sections 4–20 tables, pp. 2–8*
  - `SAV-OPS-*03` (Contactless Tap) Daily Limit reads `■5,00,0` (missing digit / malformed Indian numbering; Monthly Cap is `■25,000`). *Rule*: Flag `₹5,00,0` as unclear.
- **Missing TOC Section** — *TOC p. 1 vs body p. 9*
  - Table of Contents lists `Section 22: Electronic Fund Transfer Limits and Cutoff Times`, but the body jumps from Section 21 directly to Section 23.

---

## `sample_5.pdf` (Personal Loans)
- **Conflicting Stamp Duty Ranges** — *Section 4.2 (p. 2) vs Section 21 (p. 9)*
  - Section 4.2 states stamp duty and e-mandate registration fees are `■150 to ■400` depending on state of execution, whereas Section 21 states `■150 - ■350 (State Stamp Duty)`.
- **Malformed Loan Cancellation / Reversal Fee** — *Section 21, p. 9*
  - Reads `■1,00,0 + Interest accrued during cooling days` (malformed amount). *Rule*: Flag `₹1,00,0` as unclear.
- **Wrong Section References in FAQs** — *Section 23 FAQs Q001–Q004 (pp. 9–26)*
  - FAQs cite `Section 4.1` (part-prepayment) and `Section 4.2` (foreclosure), whereas those rules are actually in **Section 6.1** and **Section 6.2** (p. 3). Section 4 covers Interest Rate Mechanics & Processing Fees. *Rule*: Cite where the text actually is.
- **Incomplete Tenure List in FAQ** — *Section 3 (p. 2) vs Section 23 FAQ Q009 (p. 11)*
  - Section 3 includes `18` months for `PL-MICRO` (`12, 18, 24`), whereas FAQ Q009 lists only `12, 24, 36, 48, and 60 months`.

---

## `sample_6.pdf` (KYC, Compliance & Security)
- **Missing TOC Sections** — *TOC p. 1 vs body p. 8*
  - Table of Contents lists `Section 21: Zero Liability Fraud Policy & Reporting Timelines` and `Section 22: Video KYC Operating Standards & Technical Prerequisites`, but the body jumps from Section 20 directly to Section 23 (these topics appear in Section 5 and Section 3 on p. 2).
