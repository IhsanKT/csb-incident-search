# Ask Questions About Chemical Accident Reports

When a serious chemical accident happens in the United States, the Chemical
Safety Board (CSB) investigates it and publishes a report explaining what went
wrong. These reports are excellent — and long. A single one can run to 150 pages,
and the answer you need is usually one paragraph buried in the middle.

This tool lets you ask a question in ordinary English and get an answer back
**with the exact report and page number it came from**, so you can go and check
it yourself.

It ships with 12 reports (803 pages) about runaway reactions and explosions.
**You can add your own** — see below.

> ### Please read this first
> This is a search tool for public documents. It is **not** a safety authority.
> Do not use it to make a decision about a real process. It does not replace
> engineering judgement, a proper hazard study, or reading the original report.
> Always open the cited page and confirm what it says.

---

## What it looks like in use

**You ask:** *"What role did cooling system failure play across these incidents?"*

**It answers:**

> The CSB determined that "insufficient cooling" was the "only credible cause
> for this incident" **[1]**. The cooling water system lacked design redundancy,
> making it susceptible to single-point failures **[1]**…

And underneath, it shows you source **[1]** — the actual paragraph, from
*T2 Laboratories Runaway Reaction (2007), page 32* — so you can judge for
yourself whether the answer is fair.

If the reports genuinely do not contain the answer, it says so instead of making
something up:

> *"Based on the provided sources, there is no mention of the stock price of
> Synthron in 1994."*

---

## Adding your own reports

This is the part most people will want. You are not limited to the 12 reports
included — you can add any PDF and ask questions about it.

**Step 1 — Put your PDF in the `reports` folder.**

Drop it in. Any PDF works, as long as it contains real text rather than being a
scan of a paper document (see [What it can't do](#what-it-cant-do)).

**Step 2 — Register it.**

```bash
python ingest/add_report.py
```

This looks for PDFs it hasn't seen before, reads the first few pages, and works
out the title, company, location, date, and report number by itself. It prints
what it found so you can check it. Nothing is changed yet.

Happy with it? Run it again to save:

```bash
python ingest/add_report.py --write
```

It writes to `reports/manifest.csv`, a plain spreadsheet file listing every
report. Open it and correct anything the script got wrong — it is guessing, and
it will sometimes cut a title short or miss a date. Anything it could not work
out is left blank and flagged.

**Step 3 — Rebuild.**

```bash
python ingest/parse.py     # read the PDFs and cut them into passages
python ingest/index.py     # make those passages searchable
```

This takes a few minutes and happens entirely on your own computer. It costs
nothing.

**Step 4 — Ask away.**

```bash
python -m streamlit run app.py
```

Your new report is now searchable alongside the others, with the same page-level
citations.

### A note on what makes a good addition

The tool works best on documents that explain *why* something happened —
investigation reports, incident write-ups, root cause analyses. It works badly
on documents that are mostly tables, drawings, or numbers, because it reads text
and ignores pictures.

---

## Setting it up

You need Python and a free Google Gemini key. No credit card, no paid services,
nothing to install beyond the packages below.

```bash
python -m pip install -r requirements.txt
```

Then get a free key at **https://aistudio.google.com/apikey** and save it:

```bash
copy .env.example .env      # Windows
cp .env.example .env        # Mac or Linux
```

Open `.env` and paste your key after `GEMINI_API=`. That file is ignored by git,
so your key stays on your machine and never reaches GitHub.

Now run it:

```bash
python -m streamlit run app.py
```

> **If you see `ImportError: cannot import name 'genai'`** — you have more than
> one Python installed, and the packages went to a different one than the app is
> running under. Using `python -m streamlit` instead of just `streamlit` fixes
> it, because it forces the same Python that `pip` installed into.

The searchable index is included in this repository, so it starts straight away.
You only need the rebuild steps if you add your own reports.

---

## Does it actually work?

Anyone can build something that produces confident-sounding answers. The harder
question is whether those answers are right, and that is what most of the effort
here went into.

### Test 1 — Does it find the correct report?

20 questions, each about an incident whose report is known in advance, so there
is a clear right answer to check against.

| setup                       | first result correct | ranking score | wasted results |
|-----------------------------|---------------------:|--------------:|---------------:|
| starting point              |                 90 % |         0.950 |           10 % |
| skip cover & contents pages |                 90 % |         0.950 |        **0 %** |
| add keyword search          |             **95 %** |     **0.963** |            8 % |
| **both**                    |             **95 %** |     **0.963** |        **0 %** |

Reproduce with `python evals/eval_retrieval.py --ablate`.

The correct report appeared somewhere in the top 5 results **100 % of the time in
every setup**, including the starting point. That sounds like good news, but it
actually means that measurement was useless — it could not tell any version apart.
So the table above measures two harder things instead:

- **First result correct** — not just somewhere in the list, but at the top.
- **Wasted results** — how often it returned a cover page, contents page, or
  bibliography. These pages repeat the report's title, so the computer scores
  them as a great match for any question about that accident, while containing
  no actual information. One in ten results was one of these.

The two fixes turned out to solve different problems. Skipping the filler pages
removed the wasted results but did not improve the ordering. Adding keyword
search improved the ordering but left the filler in. Together, both.

Why keyword search helped: the main search method compares *meaning*, which is
excellent for a question like "what went wrong" but weak on exact terms like a
chemical name or an equipment tag. Old-fashioned keyword matching catches those
precisely. Using both covers each other's blind spots.

### Test 2 — Are the answers actually based on the sources?

Finding the right page is not the same as using it honestly. The system could
retrieve a perfect passage and still write something that passage never said.

Run with `python evals/eval_faithfulness.py`. Across 20 answers containing 96
individual claims:

| check                                              | result |
|----------------------------------------------------|-------:|
| claims with a source citation attached             | **96 of 96** |
| citations pointing at a source that doesn't exist  | **0** |
| typical word overlap between a claim and its source| 92 % |
| lowest overlap found anywhere                      | 60 % |

Sentences that only introduce a list ("*…was caused by the following:*") and
sentences that decline to answer ("*the sources do not state this*") are counted
separately — 13 and 2 of them. They have nothing to cite, and treating them as
unsupported claims would exaggerate the problem and hide any real one.

Then a **second, different AI model** was asked to read each answer alongside its
sources and judge every claim as supported or not. It rated **100 % supported**
across 98 claims from 16 of the 20 answers. (Four answers went unchecked because
the free service limit was reached. The script now waits and retries, and says
out loud when it skips something, rather than quietly shrinking the sample.)

### Test 3 — Is that judge worth believing?

A judge that agrees with everything is worthless, and "100 % supported" is
exactly what a broken judge would say. So it gets tested too.

```bash
python evals/eval_faithfulness.py --validate-judge
```

This slips a made-up sentence into a real answer — *"The reactor was operating at
450 psig at the time of the incident [1]"* — plausible, specific, and appearing
in no report. The judge caught **4 out of 4**, marking each unsupported.

So the judge can fail things, which is what makes the clean result above worth
something. The judge also runs on a *different* AI model from the one writing the
answers, because a model grading its own work tends to like it.

---

## How it works

```
Your PDFs  →  cut into passages  →  made searchable  →  your question finds
                                                        the best passages
                                                              ↓
                                                   an AI writes an answer
                                                   using only those passages
```

**Reading the PDFs.** Each page is read separately and cut into passages of about
1,000 characters. A passage never spans two pages. That loses a little context at
page boundaries, and in exchange every page number is exactly right — which
matters more, because a citation pointing at the wrong page is worse than none.

Repeated headers and footers are detected and removed. One report stamps its full
title across all 50 of its pages; left in, every passage from it looks identical
to the search.

**Making it searchable.** Each passage is converted into a list of numbers
representing its meaning, and stored so that similar meanings can be found
quickly. This runs on your own computer and costs nothing.

**Searching.** Two searches run at once — one for meaning, one for exact keywords
— and their results are merged. See Test 1 for why both are needed.

**Writing the answer.** The best passages are handed to Google's Gemini with
strict instructions: use nothing but these passages, put a citation on every
statement, and if the answer isn't here, say so.

### About the AI model

The model was picked by testing, not by reading a description. Each was given one
trivial request:

| model                   | how long it took |
|-------------------------|-----------------:|
| `gemini-3.5-flash`      | 0.9 seconds ✅ |
| `gemini-3.1-flash-lite` | 1.5 seconds |
| `gemini-3.6-flash`      | 2.5 seconds |
| `gemini-3.5-flash-lite` | **142 seconds** |

That last one would have made the app look frozen, and nothing in its name or
description warns you. If the first model is busy or its daily limit is reached,
the app automatically tries the next one down.

Full answers take 6–18 seconds, almost all of it the AI writing. The search
itself takes about a tenth of a second.

---

## What it can't do

Being straight about the limits, because a tool whose author knows where it
breaks is more useful than one that claims to work everywhere.

- **It cannot read tables, diagrams, or drawings.** It reads their captions and
  loses their contents. If your answer lives inside a table, it will not find it.
- **It cannot read scanned documents.** If a PDF is a photograph of paper, it
  contains no text to read and will silently contribute nothing. All 12 included
  reports are fine; check yours before wondering why it isn't working.
- **The tests check retrieval and honesty, not expertise.** They confirm the
  right report is found and the answer sticks to it. They do not confirm the
  answer is a good engineering answer.
- **The samples are small.** 20 questions. A change of one question moves the
  score by 5 %. Treat small differences as noise.
- **Page numbers are the PDF's page count**, which can differ from the number
  printed on the page — one report's PDF page 113 is printed "103". Consistent,
  but not what you see in the footer.
- **12 reports is not a representative picture** of process safety. They were
  chosen because they involve reactive chemistry.

---

## Contributing

Contributions welcome, especially:

- **More reports.** Follow the steps above and open a pull request. Please
  include reports that are freely redistributable — CSB reports are US
  government works and in the public domain.
- **Harder questions.** Add entries to `evals/questions.json`. Questions the tool
  gets *wrong* are the most valuable thing you can contribute, because they show
  where the work is needed.
- **Better PDF reading.** Handling tables would be the single biggest
  improvement available.

If you add a feature that is supposed to improve results, please run
`python evals/eval_retrieval.py --ablate` before and after, and put both numbers
in the pull request. Improvements here are measured, not asserted.

### Project layout

```
reports/          the PDFs, plus manifest.csv listing them
ingest/
  add_report.py   register new PDFs you have added
  parse.py        read PDFs into passages
  index.py        make passages searchable
rag/
  retrieve.py     the search
  generate.py     asking the AI for an answer
  pagefilter.py   spotting covers, contents pages, bibliographies
evals/            the tests described above
app.py            the web page
```

---

## Licence and credits

Code is MIT licensed. The CSB reports are works of the United States government
and are in the public domain. This project is not affiliated with or endorsed by
the U.S. Chemical Safety Board.
