# Discussion file: necessary parts and rules

This note is distilled from the three supervisor discussion files in `report/reference/`:

- `CollegeClosure.pdf` — empirical results deck (LaTeX), 11 pages
- `report.pdf` — Nov27 research report (Typora), 8 pages
- `december_followup_share.pdf` — December follow-up brief (HTML), 8 pages

These files are working discussion reports. They present the sample, the measures, the numbers, and the checks. They are not literature reviews and not finished journal papers.

The three files use different layouts, but they share the same job: a reader who was not in the analysis should be able to see **who is in the sample, what each number measures, what the comparison is, and how fragile the result is**.

---

## 1. What a discussion file is for

A discussion file answers four questions, in this order:

1. What is the sample, and how was it built?
2. What do the key variables mean, and what do they not capture?
3. What do the descriptives and the main estimates show?
4. Does the pattern survive a change of sample, controls, timing, or data source?

The labor-dispute reports do this in prose plus tables. `CollegeClosure.pdf` does it mainly with figures and tables, plus short section labels. Both styles are acceptable. The required content is the same.

---

## 2. Three formats used in the examples

| File | Role | Opening | Body | Ending |
| --- | --- | --- | --- | --- |
| `report.pdf` | First full report on a topic | Title, then a findings paragraph with headline numbers | Sample → profile → measures → wave descriptives → associations | Regression table and notes |
| `december_followup_share.pdf` | Follow-up after a previous report | Series label (`DECEMBER FOLLOW-UP / 2020–2025`), title, restated sample | New questions that the previous report left open | Last table, sample counts, links to source files |
| `CollegeClosure.pdf` | Results packet for a causal design | Title page with authors, affiliations, date | Descriptives → main event study and DiD → identification check → alternative data | Last DiD table and notes |

Use the first-report format when the sample and measures have not yet been shown. Use the follow-up format when the sample is already known and the meeting is about new checks. Use the results-deck format when the design is event study / DiD and the figures carry the argument.

---

## 3. Necessary parts

Every discussion file should contain the parts below. A follow-up may shorten Parts 3.2 and 3.3 if the previous report already documented them, but it must still restate the sample size, the unit, and any rule that changed.

### 3.1 Title and scope line

Required:

- A title that names the topic, not a method slogan.
- A date, wave label, or meeting label when the file is a follow-up.
- Authors and affiliations only if the file is a paper-style packet (`CollegeClosure.pdf`).

Examples from the files:

- `Nov27 research report: Labor disputes, voice safety, and employee voice`
- `DECEMBER FOLLOW-UP / 2020–2025` then `Labor dispute reports, speaking-up safety and employee voice`
- `Higher Education and Local Economic Resilience: Evidence from the Great Recession`, December 2026

### 3.2 Opening findings paragraph

`report.pdf` opens with the result, before any table:

- the latest headline share (`28.3%` of 714 firms in 2025, up from `19.0%` in 2024);
- the direction of the related scores;
- the two association patterns;
- the fact that both patterns were weaker inside the same firm over time.

Rules:

- Put the main numbers in the first paragraph.
- Name the sample (`714 firms in the Nov27 panel`).
- State the weaker within-unit result in the same opening, if that is part of the finding.
- Do not open with background literature.

`december_followup_share.pdf` skips a long findings paragraph and instead restates the panel and the measurement limit. That is acceptable for a follow-up, because the previous report already stated the headline.

### 3.3 Sample construction

This is the first analytical section in `report.pdf` (`1. Firm sample and profile`).

Required content:

- Source files or survey waves.
- The matching or merge rule.
- A sequential attrition table: firms or units before, removed, remaining.
- The final analysis `N`.
- The unit of observation (firm, firm-wave, employee response, county, county pair).
- Whether later waves are treated as a balanced panel or as repeated cross-sections.

`report.pdf` shows this in two tables:

1. **Merging waves.** For each added wave: usable names, firms lost from the previous match, firms retained across all waves so far. After the table: `Of 3,775 distinct names across the six waves, 736 appeared in every wave after the corrections, before any exclusions.`
2. **Sample restrictions.** Each exclusion is its own row (preschools, other schools, research institute, nursing facility, other listed organization, labor-dispatch list, off-site construction). A zero-removal row is kept (`Labor-dispatch list`, 0 removed).

Rules:

- Show the path from the raw file to the analysis sample. Do not report only the final `N`.
- Keep each restriction separate. Do not collapse several exclusions into one unexplained drop.
- After the last restriction, state the linking rule in one sentence: `We link employee responses to employers within each wave and treat the employee surveys as repeated cross-sections.`
- If a later file reuses the sample, restate the final `N` and the linking rule (`december_followup_share.pdf`, first paragraph).

### 3.4 Sample profile

After the sample is fixed, describe who remains.

`report.pdf` profiles the 714 firms with:

- industry counts and shares;
- registration type, with the year rule (`2024 registration type (2023 for missing values)`);
- investment country or region, with the missing-value rule;
- a pooled `Other` category, plus a note on the pooling rule (`each account for less than 1%`);
- a time-varying attribute shown both as a cumulative count on the retained panel and as coverage in the full survey sample.

Rules:

- Put the year and the missing-value rule in the column header or the sentence above the table.
- Report counts and shares together.
- If a classification can change over time, say how many units changed (`7 firms changed register types between 2020 and 2021`).
- If a profile variable is used later as a control, use the same categories in the regressions.

### 3.5 Measurement

Define every key variable before using it in a result.

Required content:

- Questionnaire item code or source field.
- Original wording when the item is survey-based.
- Coding: binary, ordered category, or score.
- Scale and direction (`1 to 5, higher values indicating stronger agreement`).
- Who answered, and the rule for a valid score (`only for respondents who answered all its items`).
- What the measure does **not** capture.

Examples:

- Dispute item `C068`: five ordered categories; all 714 firms answered in every wave.
- Follow-up recode: `1 = none; 2–5 = some`.
- Limit: `We know when a firm first reported a dispute in the survey, but not when the dispute began.`
- Score construction: voice safety averages three items; employee voice averages four.
- Cross-wave item map: current code, original question numbers by year, and what the item measures.
- Wording change: `In 2020, C047 used “员工” instead of “职工”.`

Rules:

- Give the original wording, not only an English label.
- If item numbers change across waves, show the crosswalk.
- If two items look related, say they are measured separately (dispute involvement vs fear of retaliation).
- If a later analysis dichotomizes an ordered item, state the cut.

### 3.6 Descriptive results

Show the distribution and the time path before any association.

`report.pdf` does this with:

- a wave table of dispute categories, with percentage and firm count in each cell;
- a stacked bar chart of the same distribution;
- score trends: mean, within-firm SD, first quartile, median;
- CDFs of firm scores by wave;
- a sentence that locates the change (`58 of the 66 additional nonzero reports` came from the lowest nonzero category).

`december_followup_share.pdf` adds flow counts: stayed at zero, zero to dispute, dispute to zero, stayed nonzero.

`CollegeClosure.pdf` starts with a map of the treatment quartiles and a time-series of the outcome by quartile, before any regression.

Rules:

- Every table cell that is a percentage should also give the count, or the count should be recoverable from a nearby column.
- State the denominator in the sentence above the table (`Each cell gives the percentage of firms...`).
- After the table or figure, write one or two sentences that name the comparison and the size of the change.
- For a flow or transition, define the starting status and the denominator.
- For a figure, put the sample, the unit, and the weighting in the title or the note under the figure (`Restricted panel of 714 firms · each contributing firm has equal weight`).

### 3.7 Main associations or estimates

After descriptives, show the relationship the discussion is about.

`report.pdf` uses two steps:

1. Within-wave Spearman correlations, with the firm count in each wave.
2. Lagged regressions: dispute report in `t` and employee scores in `t+1`, with three control sets.

`december_followup_share.pdf` then adds the reverse direction: scores in `t` and dispute reports in `t+1`.

`CollegeClosure.pdf` uses event-study figures and DiD tables. The main outcome, the reference group, the pre window, and the post windows are all named in the table title or notes.

Rules:

- State the specification before or immediately under the numbers: outcome, predictor, lag, controls, fixed effects.
- Report the estimate, the uncertainty, and the sample size together.
- Name the units of the estimate (`points on the 1 to 5 scale`; `percentage points per 10-percentage-point increase`; `log employment`).
- If several control sets are shown, order them from fewer controls to more controls, and include the within-unit specification.
- Report the result that becomes weaker after firm fixed effects. Do not show only the stronger cross-sectional association.
- Use associational language when the design is associational (`tended to`, `were also more likely`, `Associations between...`).

### 3.8 Identification, robustness, and alternative samples

A discussion file is expected to show whether the pattern depends on one sample or one specification.

Checks used in the three files:

| Check | Where it appears | What it asks |
| --- | --- | --- |
| Pairwise group contrasts | `CollegeClosure.pdf` Tables 1 and 3 | Is the gap concentrated in the highest exposure group? |
| Event study / pre-trends | `CollegeClosure.pdf` Figures 3, 5, 6–8 | Do groups move together before the shock? |
| Neighboring units | `CollegeClosure.pdf` Section 3 | Does the gap remain among adjacent counties? |
| Alternative outcome source | `CollegeClosure.pdf` Section 4, ACS | Does the result survive a second data source? |
| Sample exclusions | ACS columns excluding government, higher education, agriculture, mining | Is the result driven by the treated sector itself? |
| Dropping the latest wave | Follow-up Section 2, 2021–2025 vs 2021–2024 | Does one year drive the estimate? |
| Adding firm means | Follow-up Section 2 | Does the association survive conditioning on the firm’s own score level? |
| Firm fixed effects | Both labor reports | Is the pattern between firms, or also within firms? |
| Current or previous status | Follow-up Section 5 | Does the predictor still matter after conditioning on current dispute status? |
| Subgroup flows | Follow-up Section 4 | Is the 2025 increase concentrated in SMEs? |

Rules:

- Change one design feature at a time, and label the change in the column or row header.
- Keep the same outcome definition across the robustness columns, or state the new definition in the header.
- If a check drops observations, report the new `N` and say which earlier comparisons are no longer available.
- If a causal design is used, show the identifying comparison (maps, pre-trends, border pairs) before or next to the DiD table.

### 3.9 Data-quality notes and limitations

Record problems in the same file as the results.

Examples from the files:

- Inconsistent answers retained as recorded: firms with no mediation body still reported a qualified mediator or an 80% success rate; `The questionnaire crosswalk lists no skip rule. We retained the responses as recorded.`
- Timing limit: first survey report is not the start date of the dispute.
- End of panel: `The survey ended in 2025, so the 2025 cohort has no follow-up wave.`
- Coverage: some firms lack enough scored employees; the figure note states the valid-score rule.
- Missing baseline: 2020 first reports are excluded because there is no 2019 wave.

Rules:

- If a record is internally inconsistent, say whether it was dropped or kept.
- If a cohort cannot be followed, say so next to that cohort’s table.
- Do not silently repair questionnaire answers.

### 3.10 Table notes, figure notes, and source links

Every regression table in these files has a note. Every constructed figure has a note.

A complete note states:

- the outcome and its units;
- the sample and any restriction;
- the reference group or comparison group;
- fixed effects and controls;
- the weighting rule;
- how uncertainty is computed (cluster level, CI type, one-sided or two-sided);
- the meaning of stars or brackets.

`december_followup_share.pdf` also puts short links under each exhibit, pointing to the CSV or diagnostic file behind that exhibit (`Full-panel dispute flow counts`, `tables/dispute_status_flow.csv`). That is part of the follow-up format: the discussion page shows the reading, and the linked file holds the full counts.

---

## 4. Writing rules

These rules are visible in the sentences of the three files.

### 4.1 Sentences

- Use short declarative sentences.
- Put the number next to the group it belongs to: `136 in 2024 to 202 in 2025, a net increase of 66`.
- Split a change into its parts: of 116 firms that newly reported a dispute, 59 did so for the first time and 57 had reported one before; another 50 moved the other way.
- After a table, interpret the table. Do not leave a table without a reading sentence, except in the sparse results-deck style of `CollegeClosure.pdf`, where the figure title and axis labels carry the reading.

### 4.2 Numbers

- Give counts with percentages.
- Give the denominator.
- Use the same sample number throughout once the sample is fixed (`714 firms`).
- If the firm count changes by wave because of missing scores, show the wave-specific count (`714`, `712`, `710`, ...).
- For shares, say whether the average is across employees or across firms with equal weight.

### 4.3 Comparisons

- Name both sides of every comparison: first-report firms vs firms that never reported; Q4 vs Q1; 2021–2025 vs 2021–2024.
- Use the same years for both groups in a cohort comparison.
- State the reference period (`2007 reference`; `compared with 2002–2007`).
- State the omitted category (`Q1 is the reference`).

### 4.4 Timing

- Say whether the predictor is current, lagged, or leading.
- Say which wave is the baseline and which wave is the outcome.
- If a lag is impossible for the first or last wave, drop that wave and say why.

### 4.5 Uncertainty

- Put standard errors in parentheses and contrast `p`-values in brackets, or put 95% confidence intervals in brackets. Stay consistent inside one file.
- Name the cluster level: county, state, or firm.
- Name the interval type when it is not the default (`95% Welch confidence intervals based on one change per firm`).

### 4.6 Tone

- Report the pattern. Do not add policy advice or a literature paragraph.
- Use causal language only when the design is a causal design and the identifying comparison is shown.
- Keep limitations next to the result they affect.

---

## 5. Table and figure rules

### 5.1 Tables

- One table, one job: attrition, profile, distribution, correlation, or regression.
- Column headers must be readable without the code: `Firms before / Firms removed / Firms remaining`; `Share below 4 / Mean voice / Mean safety`.
- For attrition, the remaining count on one row is the starting count on the next row.
- For regressions, list controls in the row label (`Firm characteristics + year fixed effects + worker controls`).
- Put sample counts, `R²`, and design details (pre-period, age range, residence coverage) in the bottom rows when specifications differ.
- Footnotes use `Notes:` and stay specific.

### 5.2 Figures

- Title: what is plotted, for which sample.
- Subtitle or note: years, unit, weighting, confidence-interval level, reference year.
- Axis: name the outcome and the transformation (`Mean log employment change relative to 2007`; `Relative log employment`).
- Legend: define every group and every color.
- Multi-panel figures: label panels `(a)`, `(b)`, ... and keep the same axis scale when panels are meant to be compared.
- Flow figures: define bar colors and ribbon colors in a caption under the figure.
- If a jump at the top of a CDF is meaningful, say so in the note (`A jump at 5 shows the share of firms scoring at the ceiling`).

### 5.3 Order of exhibits

The usual order is:

1. Sample flow or map of the treatment
2. Outcome trend or raw distribution
3. Main event study or main association
4. Main regression table
5. Identification or robustness exhibits
6. Alternative data or reverse-direction check

---

## 6. Section skeleton

### 6.1 First report

```text
Title
Opening findings paragraph

1. Sample and profile
   1.1 Merging / source construction
   1.2 Sequential restrictions
   1.3 Linking rule and unit of observation
   1.4 Profile of the retained sample

2. Measures and descriptives by wave
   2.1 Definition, wording, coding, limits
   2.2 Distribution tables and figures
   2.3 Time path of the related outcomes

3. Associations
   3.1 Simple within-wave association
   3.2 Lagged estimates with nested controls
   3.3 Notes on units, clustering, and sample size
```

### 6.2 Follow-up

```text
Series label and title
Restated sample, linking rule, and measurement limit

1. New descriptive fact (flows, first reports, subgroup counts)
2. Main estimate, repeated on the new cut (with/without latest wave; extra controls)
3. Mechanism or measurement check (new items, wording, data-quality flags)
4. Heterogeneity
5. Reverse direction or next-wave prediction
```

### 6.3 Causal results packet

```text
Title page

1. Descriptive statistics
   treatment map or distribution
   outcome trends by group

2. Main results
   2.1 Event study
   2.2 DiD table with notes

3. Identification check
   3.1 Maps of the comparison units
   3.2 Event study on that comparison
   3.3 DiD on that comparison

4. Alternative data or sample
   event studies under each sample rule
   DiD table with notes
```

---

## 7. Checklist before circulating a discussion file

- [ ] Title names the topic; a follow-up also carries a date or series label.
- [ ] The first page states the sample `N` and the main pattern, or restates them if this is a follow-up.
- [ ] Sample construction shows each merge and each restriction, with before / removed / remaining.
- [ ] The unit of observation and the linking rule are written in a sentence.
- [ ] Every key variable has a definition, coding, scale, and missing-data rule.
- [ ] Survey items include original wording and a cross-wave item map when codes change.
- [ ] The file states what the measure does not capture.
- [ ] Descriptives come before associations.
- [ ] Tables give counts with percentages, and the denominator is stated.
- [ ] Each estimate reports units, uncertainty, cluster level, controls, and sample size.
- [ ] Nested specifications include a within-unit check when the data are a panel.
- [ ] At least one robustness cut is shown: another year window, another control set, another sample, or another data source.
- [ ] Data inconsistencies and cohort limits are written next to the relevant table.
- [ ] Every regression table has notes; every constructed figure has a sample note.
- [ ] Language matches the design: association wording for associational models; identifying comparisons shown for causal models.
- [ ] No leftover draft sentence, email line, or unfinished note remains in the file.

---

## 8. What these examples do not require

The three files do **not** contain:

- a literature review;
- a theory section;
- policy recommendations;
- an appendix of code;
- a claim that a lagged association is causal, unless the design is a causal design.

`report.pdf` ends with an unfinished line (`Would this Friday, Dec. 11, at 9:00 p.m. Beijing time work for you to`). That line is a drafting leftover. It is not part of the discussion-file format.

---

## 9. Short mapping for this project

If a discussion file is written for *Diffusion of Environmental Disclosure*, the same parts apply:

| Discussion-file part | What it would contain here |
| --- | --- |
| Sample construction | Firm-years, auditor-ID cleaning, industry-year pairing, final pair count |
| Profile | Pairs by year, industry, and audit firm; `SameAF` share |
| Measurement | `SameAF`, auditor-overlap variables, disclosure outcomes, and what each distance does not capture |
| Descriptives | Distributions of the Y variables and of the pair-level X variables |
| Associations | `SameAF` regressions, with and without controls and diffusion channels |
| Robustness | Alternative Y definitions, clustering, industry cuts, and the large-firm concentration of same-auditor pairs |
| Notes | Pair definition, industry code rule, fixed effects, two-way cluster, units of the coefficient |

The discussion file should still follow the order above: sample, measures, descriptives, estimates, then checks.
