# Failure Analysis — Ask the Prospectus

This document records the **10 observed failure and partial-success cases** from the current evaluation benchmark ([data/eval_results.json](file:///c:/Users/EASYSKILL/Documents/Neel/Project_3_Ask_the_Prospectus/data/eval_results.json)) and live application testing ([data/feedback.db](file:///c:/Users/EASYSKILL/Documents/Neel/Project_3_Ask_the_Prospectus/data/feedback.db)):
- **3 `Wrong` cases** from the 45-question evaluation run (`Q21`, `Q28`, `Q29`)
- **6 `Partly Right` cases** from the 45-question evaluation run (`Q07`, `Q08`, `Q27`, `Q32`, `Q34`, `Q35`)
- **1 separate live refusal failure** observed in Streamlit and rated `down` (`id=21` in `data/feedback.db`)

All results below are taken directly from actual runs in offline local extractive mode (`extractive_local`, `use_gemini=False`, `use_online_translator=False`).

---

## Executive Summary: Genuine Failures vs. Scoring Limitations

From the latest 45-question run (`Right`: 29, `Partly Right`: 6, `Wrong`: 3, `Correctly Refused`: 7; strict accuracy `80.0%`, weighted score `86.7%`) plus live testing:

| Category | Count | Cases | Genuine System Issue? |
| --- | --- | --- | --- |
| **Genuine Wrong Answers** | 3 | `Q21`, `Q28`, `Q29` | Yes — retrieval ranking miss, glossary/institution bleed, or table-row omission during extractive synthesis. |
| **Genuine Partial Answers** | 5 | `Q07`, `Q08`, `Q32`, `Q34`, `Q35` | Yes (note: `Q07` missed both expected dates entirely and only scored `Partly Right` via doc + token recall; `Q08`, `Q32`, `Q34`, `Q35` answered one part of a multi-part query while missing another). |
| **Scoring Limitation (Semantically Correct)** | 1 | `Q27` | **No** — CUAP backlog answer is **likely semantically correct** verbatim from p. 3 (`recall=0.92`); auto-scorer failed only on `"50%"` vs `"50 %"` spacing. |
| **Genuine Live Refusal Failure** | 1 | Live Log `#21` | Yes — out-of-scope query (`"What is the hostel Wi-Fi password?"`) passed the evidence gate (`conf=0.538`) because `"hostel"` and `"password"` appeared separately in unrelated contexts. |

---

## Overview Table of All 10 Cases

| Case ID | Source | Language | Recorded Outcome | True Technical Classification | Primary Root Cause |
| --- | --- | --- | --- | --- | --- |
| `Q21` | Eval Run | `en` | `Wrong` | Genuine Retrieval Ranking Failure | Boilerplate/overview pages (`p. 18, 40, 19, 41`) outranked itemized list on `p. 20`. |
| `Q28` | Eval Run | `hi` | `Wrong` | Genuine Multilingual Retrieval & Synthesis Failure | Offline Hindi glossary gap (`आवेदन शुल्क` vs `Registration-cum-Allocation Fee`) + cross-doc bleed. |
| `Q29` | Eval Run | `hi` | `Wrong` | Genuine Synthesis & Retrieval Failure | `p. 12` ranked #1, but fee table lost to prose bullets; `p. 9` eligibility missed. |
| `Q07` | Eval Run | `en` | `Partly Right` | Genuine Extractive Selection Failure (masked as Partial by scorer) | `p. 5` retrieved at rank #5, but 6 bullets came from `p. 10–13`; both dates omitted. |
| `Q08` | Eval Run | `en` | `Partly Right` | Genuine Partial-Success (Multi-Part Omission) | Answered CLAT-2026 (`p. 9, 10`), missed 45% / 40% Class XII aggregate (`p. 9`). |
| `Q27` | Eval Run | `en` | `Partly Right` | **Auto-Scorer Limitation (Likely Semantically Correct)** | Verbatim rule from `p. 3` matched (`recall=0.92`); `"50%"` missed `"50 %"` (space). |
| `Q32` | Eval Run | `hi` | `Partly Right` | Genuine Partial-Success (Extractive Omission) | Answered UGCF 2022 eligibility (`p. 10`), missed Rs. 250 / Rs. 100 fee (`p. 10`). |
| `Q34` | Eval Run | `hinglish` | `Partly Right` | Genuine Partial-Success (3-Part Composite Miss) | Answered JEE Main CRL (`p. 8`), missed 60%/55% PCM (`p. 7`) and Rs. 1500/1200 fee (`p. 10`). |
| `Q35` | Eval Run | `hinglish` | `Partly Right` | Genuine Partial-Success (Cross-Doc Bleed + Fee Miss) | Answered LLB dates (`p. 5`), also pulled B.Tech dates (`p. 3`), missed LLB fee table (`p. 12`). |
| Live `#21` | `feedback.db` | `en` | `answered` (`👎`) | Genuine Live Refusal Failure (False Positive) | `"hostel"` + `"password"` matched unrelated lines (`conf=0.538`); missing `"wi-fi"` not caught. |

---

## Detailed Case-by-Case Analysis

### Part 1: 3 `Wrong` Cases (Evaluation Benchmark)

#### 1. `Q21` — IGNOU MBA Specialization Areas (`table_lookup`, English)
- **Question:** `What are the specialization areas listed in the IGNOU MBA Online prospectus?`
- **Expected answer:** Financial Management Area, Human Resource Management Area, Marketing Management Area, Operations Management Area, and Services Management Area (`ignou_mba_ol_prospectus_2026.pdf`, p. 20; continuing on p. 21).
- **Actual behavior:** Status `answered` (`confidence=0.697`). Retrieved `ignou_mba_ol_prospectus_2026.pdf` pages `18, 40, 19, 41`, missing page `20`. The answer returned programme structure rules (28 courses, 4 credits, project LMS upload) and project guide specialization rules (`keywords=0/4`, `recall=0.12`).
- **Failure or partial-success classification:** **Genuine Failure — Retrieval Ranking Miss.** Page `20` presents the specialization area headings inline with course codes (`MMPF-001`, `MMPH-001`, `MMPM-001`, `MMPO-001`), whereas pages `18`, `40`, and `41` repeat the exact query phrase `"area of specialisation"` and `"Student Handbook and Prospectus"` header text more frequently.
- **Lesson learned:** Generic document words like `"prospectus"` and `"listed"` should carry lower weight than rare domain nouns (`"specialization"`), and pages containing structured multi-area headings or itemized tables need stronger structural/section-heading signals so overview pages do not bury the actual directory page.

#### 2. `Q28` — DU B.Tech. Entrance Exam & Application Fee (`multilingual_hi`, Hindi)
- **Question:** `डीयू बीटेक में प्रवेश के लिए कौन सी परीक्षा और आवेदन शुल्क निर्धारित है?`
- **Expected answer:** JEE (Main)-2026 CRL rank is used; registration-cum-allocation fee is Rs. 1500 (UR/OBC-NCL/EWS) and Rs. 1200 (SC/ST/PwBD) (`du_btech_boi_2026.pdf`, p. 8 & p. 10).
- **Actual behavior:** Status `answered` (`confidence=0.731`). Retrieved `du_btech_boi_2026.pdf` pp. `16, 31, 22`, `cuap_teaching_eval_regulations.pdf` p. `4`, and `du_llb_bba_llb_boi_2026.pdf` p. `17`. Returned EWS/income-based admission fee waivers (p. 16), CUAP supplementary exam fee rules (p. 4), and hostel/admission fee lines (`Rs. 10.00`, p. 31), missing both JEE (Main) and the Rs. 1500 / Rs. 1200 registration-cum-allocation fee (`keywords=0/2`, `recall=0.15`).
- **Failure or partial-success classification:** **Genuine Failure — Offline Multilingual Vocabulary Gap & Cross-Document Bleed.** In offline mode (`use_online_translator=False`), `DOMAIN_GLOSSARY` mapped `"आवेदन"` to `"application"` and `"शुल्क"` to `"fee fees"`, while DU B.Tech. calls this fee **"Registration-cum-Allocation Fee"** (p. 10) rather than `"application fee"`. Meanwhile `"परीक्षा"` (`"examination exam"`) pulled in CUAP's supplementary examination fee paragraph (`cuap_teaching_eval_regulations.pdf`, p. 4).
- **Lesson learned:** Multilingual glossaries must include multi-term domain synonyms (`आवेदन शुल्क` -> `application registration allocation fee`), and when a query explicitly names an institution/programme (`डीयू बीटेक` -> `DU B.Tech`), retrieval should strongly penalize chunks from unrelated institutions such as CUAP.

#### 3. `Q29` — DU B.A. LL.B. & B.B.A. LL.B. Eligibility and Registration Fee (`multilingual_hi`, Hindi)
- **Question:** `डीयू बीए एलएलबी और बीबीए एलएलबी में प्रवेश के लिए पात्रता और पंजीकरण शुल्क क्या है?`
- **Expected answer:** Class XII with 45% (UR/EWS/OBC-NCL) or 40% (SC/ST/PwBD) and CLAT-2026; registration fee is Rs. 1500 or Rs. 1000 (`du_llb_bba_llb_boi_2026.pdf`, p. 9 & p. 12).
- **Actual behavior:** Status `answered` (`confidence=0.852`). Retrieved `du_llb_bba_llb_boi_2026.pdf` pages `12, 22, 11, 10`. **Page 12 was ranked #1**, and the answer included the lead-in sentence (*"the candidate will have to pay a one-time Registration Fee (non-refundable):"*), plus refund rules (p. 22) and general portal rules (p. 10–11), but omitted the actual fee table (`Rs. 1500.00` / `Rs. 1000.00`) on p. 12 and missed p. 9 eligibility (`keywords=0/2`, `recall=0.22`).
- **Failure or partial-success classification:** **Genuine Failure — Extractive Table Selection & Secondary Page Miss.** The compact fee table on p. 12 (`| Category of the Candidate | Registration Fee ... | UR/OBC-NCL/EWS | Rs. 1500.00 |`) only matched 2 query tokens (`registration`, `fee`), so prose sentences repeating `"B.A. LL.B. (Hons.)"`, `"B.B.A. LL.B. (Hons.)"`, `"eligibility"`, and `"registration fee"` outscored the table block.
- **Lesson learned:** When a selected prose sentence ends with a colon (`:`) introducing a fee or seat schedule, or when a fee-intent query retrieves a page containing an `[Extracted Table]`, the synthesizer should automatically include the paired table block instead of ranking it independently by raw keyword count.

---

### Part 2: 6 `Partly Right` Cases (Evaluation Benchmark)

#### 4. `Q07` — DU B.A. LL.B. & B.B.A. LL.B. Registration Dates (`table_lookup`, English)
- **Question:** `When does registration begin and close for DU B.A. LL.B. (Hons.) and B.B.A. LL.B. (Hons.) 2026-27?`
- **Expected answer:** Registration begins on Thursday, April 30, 2026 and closes on Monday, May 18, 2026 at 11:59 pm (`du_llb_bba_llb_boi_2026.pdf`, p. 5).
- **Actual behavior:** Status `answered` (`confidence=0.841`). Retrieved `du_llb_bba_llb_boi_2026.pdf` pages `12, 11, 10, 13, 5`. Even though **page 5 was retrieved at rank #5**, all 6 selected bullets came from pages `12, 10, 13, 11` (fee rules, CLAT requirement, required registration fields, portal validity) and omitted both dates (`keywords=0/2`, `recall=0.25`).
- **Failure or partial-success classification:** **Genuine Extractive Selection Failure (Scored `Partly Right` due to Scoring Limitation).** Practically, this answer failed to give the user either registration date. It was scored `Partly Right` only because `score_response` awards `Partly Right` whenever `doc_match=True` and `token_recall >= 0.25`, even when `keywords=0/2`.
- **Lesson learned:**
  1. For extractive synthesis: short schedule pages like p. 5 lose out when penalized by rank (`rank_weight`) against verbose policy pages repeating `"2026-27"` and `"B.A. LL.B."`; date-intent boosting should inspect top-5 pages fairly and prioritize `"Registration Begins / Closes"` tables.
  2. For evaluation: `Partly Right` should not be awarded when `required_keywords` hits are `0` on a factual date/fee lookup.

#### 5. `Q08` — DU Law Entrance Test & Minimum Class XII Percentage (`policy_rule`, English)
- **Question:** `Which entrance test score is used for DU B.A. LL.B. (Hons.) and B.B.A. LL.B. (Hons.) admissions and what is the minimum Class XII percentage?`
- **Expected answer:** Admissions are based on CLAT-2026 scores; minimum Class XII aggregate is 45% for UR/EWS/OBC-NCL and 40% for SC/ST/PwBD (`du_llb_bba_llb_boi_2026.pdf`, p. 9).
- **Actual behavior:** Status `answered` (`confidence=0.774`). Retrieved `du_llb_bba_llb_boi_2026.pdf` pages `21, 9, 10, 31`. Correctly answered **CLAT-2026** (from p. 10 and p. 9) and included Class XII tie-breaking (`Best 3 subjects`, p. 21), but omitted the 45% / 40% eligibility sentence on p. 9 (`keywords=1/3`, `recall=0.44`).
- **Failure or partial-success classification:** **Genuine Partial-Success Failure (Multi-Part Query Omission).** The 6-bullet budget filled up with 4 bullets saying CLAT-2026 is used and 1 bullet mentioning Class XII tie-breaking, pushing out sentence #2 on p. 9 containing `45%` and `40%`.
- **Lesson learned:** Deduplicating redundant bullets that make the same point (e.g., 3 separate sentences all stating "admissions are based on CLAT-2026") frees space in the top-6 bullets for the second part of a multi-part question (`45%` / `40%`).

#### 6. `Q27` — CUAP Maximum Backlogs for Promotion (`policy_rule`, English)
- **Question:** `How many backlogs are permitted for promotion to the next semester in CUAP regulations?`
- **Expected answer:** A student must clear more than 50% of courses and may have a maximum of two backlogs (when 4 courses) or three backlogs (when more than 4 courses) (`cuap_teaching_eval_regulations.pdf`, p. 3).
- **Actual behavior:** Status `answered` (`confidence=0.831`). Retrieved `cuap_teaching_eval_regulations.pdf` pages `3, 2, 5`. The **very first bullet** quoted the exact rule from p. 3: *"A student of UG/ PG, is expected to clear more than 50 % of the courses offered in that semester in order to be promoted to the next semester A student may have a maximum of two backlogs where the number of the courses in a semester are four and a maximum of three backlogs where the number of courses in a semester are more than four at any given point of time..."* (`keywords=1/2`, `recall=0.92`).
- **Failure or partial-success classification:** **Scoring Limitation — Marked as Likely Semantically Correct (`Right`).** Despite `recall=0.92` and an exact verbatim answer in bullet 1, the auto-scorer marked this `Partly Right` solely because `eval_questions.json` specified `"50%"` without a space, whereas the PDF text contains `"50 %"` with a space before `%`. `_normalize_for_match` in `src/evaluator.py` did not normalize whitespace before `%`.
- **Lesson learned:** Unit/symbol formatting differences (`"50 %"` vs `"50%"`) cause false downgrades in exact-substring keyword evaluators. Normalizing spaces before `%` (and currency/punctuation) in the evaluator—and verifying via manual review overrides—prevents misclassifying semantically complete answers.

#### 7. `Q32` — DU One-Year PG Application Fee & Eligibility (`multilingual_hi`, Hindi)
- **Question:** `डीयू वन-ईयर पीजी प्रोग्राम में आवेदन शुल्क और पात्रता क्या है?`
- **Expected answer:** For DU 4-year UGCF 2022 graduates; application fee is Rs. 250 (UR/OBC-NCL/EWS) and Rs. 100 (SC/ST/PwBD) (`du_one_year_pg_boi_2026.pdf`, p. 10).
- **Actual behavior:** Status `answered` (`confidence=0.869`). Retrieved `du_one_year_pg_boi_2026.pdf` pages `10` and `11`. Correctly answered the **eligibility** part (Four-Year Undergraduate Programme under UGCF 2022 / NEP 2020 from University of Delhi, plus `pgportal.uod.ac.in`), but omitted the Rs. 250 / Rs. 100 fee lines at the top of p. 10 (`keywords=0/2`, `recall=0.35`).
- **Failure or partial-success classification:** **Genuine Partial-Success Failure (Extractive Unit Ranking on Target Page).** On p. 10, the fee lines use `₹ 250.00` / `₹ 100.00` inside a compact header block without repeating `"One-Year PG"` or `"eligibility"`, so numbered rules `2, 4, 7, 8, 10` on the same page outranked it.
- **Lesson learned:** Same root pattern as `Q08` and `Q29`: when a multi-part query asks for both eligibility and fee on the same page, extractive synthesis needs sub-topic coverage (at least one top fee/amount unit alongside top eligibility units) rather than picking 6 bullets mostly from one sub-topic.

#### 8. `Q34` — DU B.Tech. Exam, Eligibility Marks & Fees (`multilingual_hinglish`, Hinglish)
- **Question:** `DU B.Tech admission ke liye kaunsa exam, eligibility marks aur fees lagti hai?`
- **Expected answer:** JEE (Main)-2026 CRL rank, 60% PCM for UR/EWS (55% OBC-NCL), fee Rs. 1500 (UR/OBC-NCL/EWS) and Rs. 1200 (SC/ST/PwBD) (`du_btech_boi_2026.pdf`, pp. 7, 8, 10).
- **Actual behavior:** Status `answered` (`confidence=0.657`). Retrieved `du_btech_boi_2026.pdf` pages `32, 16, 22, 8, 10`. Answered the **JEE (Main)-2026 CRL rank** requirement (p. 8) and fee waiver percentages (`90%` / `50%`, p. 16), but missed the 60% / 55% PCM eligibility marks (p. 7) and the Rs. 1500 / Rs. 1200 registration-cum-allocation fee (p. 10) (`keywords=0/2`, `recall=0.26`).
- **Failure or partial-success classification:** **Genuine Partial-Success Failure (3-Part Composite Query Across Multiple Pages).** Three distinct facts live on three separate pages (`p. 7`, `p. 8`, `p. 10`), while `p. 16` (fee waiver) and `p. 32` (general allocation) absorbed high lexical overlap for `"admission"` and `"fees"`.
- **Lesson learned:** Composite Hinglish queries spanning 3 sub-topics across 3+ pages strain single-pass top-k extractive synthesis; decomposing multi-part queries (or balancing selection across retrieved pages + using optional LLM synthesis) is needed to cover all 3 sub-questions cleanly.

#### 9. `Q35` — DU B.A. LL.B. & B.B.A. LL.B. Dates & Fees (`multilingual_hinglish`, Hinglish)
- **Question:** `DU BA LLB aur BBA LLB me registration kab shuru aur khatam hota hai aur fees kitni hai?`
- **Expected answer:** Registration begins April 30, 2026 and closes May 18, 2026; fee is Rs. 1500 (UR/OBC-NCL/EWS) and Rs. 1000 (SC/ST/PwBD) (`du_llb_bba_llb_boi_2026.pdf`, p. 5 & p. 12).
- **Actual behavior:** Status `answered` (`confidence=0.777`). Retrieved `du_llb_bba_llb_boi_2026.pdf` p. `5`, `du_btech_boi_2026.pdf` p. `3`, and `du_llb_bba_llb_boi_2026.pdf` pp. `12, 13, 11`. Correctly returned the exact law registration dates (`April 30, 2026` to `May 18, 2026, 11:59 pm`, p. 5), **but** also pulled DU B.Tech. registration dates (`30 May 2026` to `15 June 2026`, `du_btech_boi_2026.pdf` p. 3) and missed the Rs. 1500 / Rs. 1000 fee table on p. 12 (`keywords=0/2`, `recall=0.44`).
- **Failure or partial-success classification:** **Genuine Partial-Success Failure (Cross-Document Bleed + Fee Table Omission).** Because `_intent_evidence_bonus` gave a `+1.6` date bonus to `"Registration Begins 30 May 2026 Registration Closes 15 June 2026"` from `du_btech_boi_2026.pdf` p. 3, a conflicting B.Tech. date appeared in a B.A. LL.B. answer, while the p. 12 fee table was again skipped.
- **Lesson learned:** Programme-specific intent should constrain or strongly boost units from the matching programme document (`du_llb_bba_llb_boi_2026.pdf`) so date/fee bonuses do not elevate schedules from an unrelated programme (`du_btech_boi_2026.pdf`).

---

### Part 3: 1 Separate Live Refusal Failure (Observed in `data/feedback.db`)

#### 10. Live Log `#21` — Hostel Wi-Fi Password (`en`, User Thumbs-Down)
- **Question:** `What is the hostel Wi-Fi password?`
- **Expected answer:** Polite refusal (`insufficient_evidence`) explaining that the indexed prospectus documents do not contain hostel Wi-Fi passwords.
- **Actual behavior:** **False Positive Answer (`status='answered'`, `confidence=0.538`, `feedback='down'`).** Retrieved `du_ug_csas_2026.pdf` p. `11`, `du_llb_bba_llb_boi_2026.pdf` p. `17`, and `du_one_year_pg_boi_2026.pdf` pp. `54–55`, and returned unrelated excerpts mentioning `"hostel facilities"`, `"login ID and password"`, and `"Hostel Fee - ₹ 10.00"`.
- **Failure or partial-success classification:** **Genuine Refusal Failure (Bag-of-Words Co-Occurrence False Positive).**
  - `analyze_query("What is the hostel Wi-Fi password?")` tokenized the query into `content_tokens = ['hostel', 'wi', 'fi', 'password']`.
  - None of the prospectuses mention Wi-Fi (`wi`, `fi`, `wifi`), **but** `"hostel"` matched hostel fee clauses (`du_one_year_pg_boi_2026.pdf` p. 55) and `"password"` matched an unrelated admission-portal security warning (*"keep the login credentials, i.e., login ID and password, strictly confidential"*, `du_ug_csas_2026.pdf` p. 11).
  - That gave `union_overlap = 0.50` (`2/4` tokens), `max_tfidf >= 0.085`, and `confidence = 0.538`, passing `assess_evidence` because `ANCHOR_ENTITIES` only checks external university/degree names (`aiims`, `iit`, `mbbs`, etc.), not absent campus/technical terms like `wi-fi`.
- **Lesson learned:** A bag-of-words overlap threshold of `50%` across separate pages lets two unrelated common words (`"hostel"` + `"password"`) mask the absence of the core distinguishing subject (`"wi-fi"`). Evidence verification needs stricter **missing-topic / proximity checks** (e.g., requiring all rare/non-generic nouns or verifying that the paired subject words co-occur in the same passage rather than across unrelated pages).

---

## Summary of Systemic Takeaways (Prioritized for Next Iteration)

1. **Extractive Table Pairing (`Q29`, `Q32`, `Q34`, `Q35`):** Attach `[Extracted Table]` blocks to their preceding lead-in sentences (`:` / fee headers) so numeric fee and seat tables are never dropped in favor of surrounding prose.
2. **Multi-Part & Redundancy-Aware Synthesis (`Q07`, `Q08`, `Q32`, `Q34`):** Deduplicate near-identical policy bullets and ensure multi-part questions allocate bullet slots across each sub-intent (e.g., both eligibility AND fee, or both date AND fee).
3. **Institution/Programme Scoping (`Q28`, `Q35`):** Prevent cross-document bleed when the user explicitly names a university or programme (e.g., DU B.Tech vs. CUAP, or DU LL.B. vs. DU B.Tech).
4. **Stricter Out-of-Corpus Topic Gate (Live `#21`):** Check proximity co-occurrence and missing distinguishing nouns (like `wi-fi`) in `assess_evidence` so separate matches on generic terms (`hostel` + `password`) trigger honest refusal.
5. **Evaluator Normalization (`Q27`, `Q07`):** Normalize spacing around `%` and symbols (`50 %` -> `50%`) so valid answers are not penalized, and require at least one key fact hit before granting `Partly Right` on exact-fact lookups.
