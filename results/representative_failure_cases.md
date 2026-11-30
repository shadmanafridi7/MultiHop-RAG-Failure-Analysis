# Representative baseline failure cases (Dev set)

Ranks are 1-based positions of the first chunk covering the evidence sentence (`–` = not in that list). BM25 and dense lists hold 100 chunks, the fused list is the re-ranker's input (top 50 used), 'final' is the re-ranked order (the first 8 form the context), 'sub-query' is the rank when re-ranking against a single sub-query.

## Case 1: One article takes all eight context slots (`q1636`, comparison_query)

**Question.** Does 'The New York Times' article suggest that Connor Bedard has the potential to dominate in the NHL due to his performance in junior hockey, while the 'Yardbarker' article credits Dean Evason with developing several players into NHL stalwarts, indicating a difference in the factors contributing to NHL success?

**Ground truth.** Yes  
**Generated answer.** Insufficient information  
**With ground-truth passages (diagnostic only).** Yes  
**Failure type.** `R1_document_crowded_out`

| # | Required evidence (source, date) | In context | BM25 | Dense | Fused | Final | Sub-query |
|---|---|---|---|---|---|---|---|
| 1 | The New York Times, 2023-11-17: ““It’s not the NHL that he was playing in the last few years,” Davidson said, “but the level of performance and how he could control a game and dominate a game in junior — it indicated he was going to be able to do that at some point in the NHL.” | yes | 2 | 2 | 1 | 1 | 1 |
| 2 | Yardbarker, 2023-11-27: “There, he helped guide more than a few future NHL stalwarts — namely Mattias Ekholm, Ryan Ellis, Filip Forsberg, Calle Järnkrok, Viktor Arvidsson, and Kevin Fiala, among many others.” | **no** | 3 | 51 | 16 | 49 | 1 |

**Retrieved context (top 8).**

1. doc 102 · The New York Times · 2023-11-17 · He’s Hockey’s Brightest Young Star. This Is What Makes His Shot So Special. (score 2.79)
2. doc 102 · The New York Times · 2023-11-17 · He’s Hockey’s Brightest Young Star. This Is What Makes His Shot So Special. (score 2.55)
3. doc 102 · The New York Times · 2023-11-17 · He’s Hockey’s Brightest Young Star. This Is What Makes His Shot So Special. (score 2.45)
4. doc 102 · The New York Times · 2023-11-17 · He’s Hockey’s Brightest Young Star. This Is What Makes His Shot So Special. (score 2.28)
5. doc 102 · The New York Times · 2023-11-17 · He’s Hockey’s Brightest Young Star. This Is What Makes His Shot So Special. (score 2.09)
6. doc 102 · The New York Times · 2023-11-17 · He’s Hockey’s Brightest Young Star. This Is What Makes His Shot So Special. (score 1.84)
7. doc 102 · The New York Times · 2023-11-17 · He’s Hockey’s Brightest Young Star. This Is What Makes His Shot So Special. (score 1.44)
8. doc 102 · The New York Times · 2023-11-17 · He’s Hockey’s Brightest Young Star. This Is What Makes His Shot So Special. (score 1.34)

**Underlying cause.** Both first-stage retrievers find both passages (the Yardbarker sentence is BM25 rank 3, fused rank 16), so the loss happens at selection. The re-ranker scores each chunk against the whole two-part question. Chunks of the New York Times Bedard profile match the first clause closely and all score high; the Yardbarker sentence matches only the second clause and falls to rank 49. With no notion of coverage, the top 8 is eight chunks of one document, so the second half of the comparison cannot be checked and the model abstains. Given both passages it answers correctly. Re-ranked against its own sub-question instead, the missed passage moves to rank 1.

## Case 2: Second clause demoted by whole-question re-ranking (`q2454`, comparison_query)

**Question.** Does the 'FOX News - Lifestyle' article featuring Pastor Jesse Bradley suggest that faith in God holds a different value for America's future compared to the value of God depicted in the 'Polygon' article discussing 'Preacher (comic book and TV adaptation)'?

**Ground truth.** Yes  
**Generated answer.** Insufficient information  
**With ground-truth passages (diagnostic only).** Yes  
**Failure type.** `R1_document_crowded_out`

| # | Required evidence (source, date) | In context | BM25 | Dense | Fused | Final | Sub-query |
|---|---|---|---|---|---|---|---|
| 1 | FOX News - Lifestyle, 2023-09-26: “"Abiding with God goes beyond and is more valuable than money, technology and entertainment," said Pastor Bradley, in a series of thoughtful comments when asked to tackle the state of America’s relationship with God.” | yes | 1 | 2 | 1 | 1 | 1 |
| 2 | Polygon, 2023-11-15: “Preacher, the comic book by Garth Ennis and Steve Dillon — and its subsequent TV adaptation from Sam Catlin, Evan Goldberg, and Seth Rogen — starts with the basic assumption that God is real, and has walked out on the job.” | **no** | 10 | 39 | 22 | 47 | 1 |

**Retrieved context (top 8).**

1. doc 501 · FOX News - Lifestyle · 2023-09-26 · 'In God We Trust' essential to America's future as national faith appears to wane, says Washington pastor (score 4.87)
2. doc 501 · FOX News - Lifestyle · 2023-09-26 · 'In God We Trust' essential to America's future as national faith appears to wane, says Washington pastor (score 4.70)
3. doc 501 · FOX News - Lifestyle · 2023-09-26 · 'In God We Trust' essential to America's future as national faith appears to wane, says Washington pastor (score 4.31)
4. doc 501 · FOX News - Lifestyle · 2023-09-26 · 'In God We Trust' essential to America's future as national faith appears to wane, says Washington pastor (score 4.28)
5. doc 501 · FOX News - Lifestyle · 2023-09-26 · 'In God We Trust' essential to America's future as national faith appears to wane, says Washington pastor (score 3.80)
6. doc 501 · FOX News - Lifestyle · 2023-09-26 · 'In God We Trust' essential to America's future as national faith appears to wane, says Washington pastor (score 3.36)
7. doc 569 · FOX News - Lifestyle · 2023-10-28 · Faith dilemma: How effective is positive thinking when life gets difficult? Pastor weighs in (score 2.68)
8. doc 501 · FOX News - Lifestyle · 2023-09-26 · 'In God We Trust' essential to America's future as national faith appears to wane, says Washington pastor (score 2.68)

**Underlying cause.** The Polygon passage about Preacher is found by the first stage (BM25 rank 10, fused rank 22) but re-ranked to 47. Seven of the eight slots go to the FOX News article, whose wording the question quotes at length ('faith', 'God', 'America's future'). The Polygon sentence shares little vocabulary with the question as a whole. This is selection failure, not an indexing or embedding failure: the model answers correctly when both passages are supplied. Re-ranked against its sub-question, the Polygon passage moves from 47 to rank 1.

## Case 3: Bridge-entity question: the easy clause crowds out the others (`q0033`, inference_query)

**Question.** What company, recently reported by TechCrunch to have made significant profitability in the third quarter, has also faced criticism for not adequately preventing incidents and streamlining driver sign-ups, despite being aware of safety concerns since 2014 and introducing new app features to address them?

**Ground truth.** Uber  
**Generated answer.** Insufficient information  
**With ground-truth passages (diagnostic only).** Uber  
**Failure type.** `R1_document_crowded_out`

| # | Required evidence (source, date) | In context | BM25 | Dense | Fused | Final | Sub-query |
|---|---|---|---|---|---|---|---|
| 1 | TechCrunch, 2023-10-13: “Hundreds of women have filed lawsuits against Uber claiming the company hasn’t done enough to prevent instances of sexual assault by drivers.” | **no** | 2 | 28 | 4 | 23 | 1 |
| 2 | TechCrunch, 2023-10-13: “The survivors in the joined lawsuit also allege that Uber’s “fast and shallow background checks” are substandard and designed to make it as easy as possible for drivers to sign up quickly.” | **no** | 37 | 8 | 7 | 38 | 2 |
| 3 | TechCrunch, 2023-10-13: “Uber has attempted to address sexual assaults by drivers — which the lawsuits claim Uber has known about since 2014 — through new safety features in its app, like a 911 button and the ability to share location with a friend.” | **no** | 2 | 28 | 4 | 23 | 1 |
| 4 | TechCrunch, 2023-11-07: “In the third quarter, Uber generated $394 million in operating income and $219 million worth of net income.” | yes | 36 | 76 | 14 | 4 | 2 |

**Retrieved context (top 8).**

1. doc 337 · TechCrunch · 2023-11-07 · Uber’s Q3 numbers include impressive profitability gains, slower-than-expected growth (score 3.47)
2. doc 337 · TechCrunch · 2023-11-07 · Uber’s Q3 numbers include impressive profitability gains, slower-than-expected growth (score 2.71)
3. doc 337 · TechCrunch · 2023-11-07 · Uber’s Q3 numbers include impressive profitability gains, slower-than-expected growth (score 2.11)
4. doc 337 · TechCrunch · 2023-11-07 · Uber’s Q3 numbers include impressive profitability gains, slower-than-expected growth (score 2.01)
5. doc 337 · TechCrunch · 2023-11-07 · Uber’s Q3 numbers include impressive profitability gains, slower-than-expected growth (score 1.36)
6. doc 514 · TechCrunch · 2023-10-22 · Tesla ‘digs its own grave with the Cybertruck,’ Convoy collapses and Rivian scores a win at Rebelle (score 1.22)
7. doc 337 · TechCrunch · 2023-11-07 · Uber’s Q3 numbers include impressive profitability gains, slower-than-expected growth (score 0.33)
8. doc 337 · TechCrunch · 2023-11-07 · Uber’s Q3 numbers include impressive profitability gains, slower-than-expected growth (score -0.36)

**Underlying cause.** The question describes one company through two articles. The third-quarter profitability clause matches the Q3 earnings article, which fills seven slots. The lawsuit article that carries three of the four evidence sentences is ranked 2 by BM25 and 4 after fusion for its first sentence, yet the re-ranker pushes it to rank 23. The model sees only half the description and abstains, although it identifies the company when given the passages. Under sub-query re-ranking the three lawsuit sentences rank 1 or 2.

## Case 4: Retrieval failure on top of a generation weakness (`q2431`, temporal_query)

**Question.** After Sporting News reported on Liam Paro's ranking slip to 11th due to inactivity on November 30, 2023, did The Roar | Sports Writers Blog indicate a similar decline in ranking for Andy Murray in their December 19, 2023, article, consistent or inconsistent with Paro's situation as reported by Sporting News?

**Ground truth.** Consistent  
**Generated answer.** Insufficient information  
**With ground-truth passages (diagnostic only).** Insufficient information  
**Failure type.** `R1_document_crowded_out`

| # | Required evidence (source, date) | In context | BM25 | Dense | Fused | Final | Sub-query |
|---|---|---|---|---|---|---|---|
| 1 | Sporting News, 2023-11-30: “After previously being ranked number one in the division with the WBO, Paro is now 11th in line for a shot at the championship - a casualty of his inactivity.” | yes | 1 | 1 | 1 | 1 | 1 |
| 2 | The Roar | Sports Writers Blog, 2023-12-19: “Murray is trying to restart his momentum after a disappointing 2023 where he slipped to world No.42.” | **no** | 7 | 33 | 8 | 14 | 1 |

**Retrieved context (top 8).**

1. doc 341 · Sporting News · 2023-11-30 · Liam Paro responds to Shakur Stevenson sparring clip ahead of return vs. Montana Love (score 4.42)
2. doc 341 · Sporting News · 2023-11-30 · Liam Paro responds to Shakur Stevenson sparring clip ahead of return vs. Montana Love (score 2.42)
3. doc 341 · Sporting News · 2023-11-30 · Liam Paro responds to Shakur Stevenson sparring clip ahead of return vs. Montana Love (score 1.91)
4. doc 341 · Sporting News · 2023-11-30 · Liam Paro responds to Shakur Stevenson sparring clip ahead of return vs. Montana Love (score 1.64)
5. doc 341 · Sporting News · 2023-11-30 · Liam Paro responds to Shakur Stevenson sparring clip ahead of return vs. Montana Love (score 1.45)
6. doc 341 · Sporting News · 2023-11-30 · Liam Paro responds to Shakur Stevenson sparring clip ahead of return vs. Montana Love (score 1.44)
7. doc 341 · Sporting News · 2023-11-30 · Liam Paro responds to Shakur Stevenson sparring clip ahead of return vs. Montana Love (score 1.22)
8. doc 341 · Sporting News · 2023-11-30 · Liam Paro responds to Shakur Stevenson sparring clip ahead of return vs. Montana Love (score 0.29)

**Underlying cause.** All eight slots hold chunks of the Liam Paro article; the Andy Murray sentence is at final rank 14 (fused rank 8). That alone forces the abstention. The oracle diagnostic shows a second, independent problem: even with both sentences the model abstains, apparently because judging whether two ranking stories are 'consistent' needs an inference that no excerpt states; the strict 'otherwise say insufficient' instruction may discourage it (not tested). Fixing retrieval alone is therefore not expected to be sufficient for this question. (Under a sub-query the Murray passage ranks 1.)

## Case 5: Right documents, wrong passages (`q2377`, comparison_query)

**Question.** Does the 'Sporting News' article suggest that "Shohei Ohtani's contract" will be more valuable than the terms mentioned for 'Lourdes Gurriel Jr.' in another 'Sporting News' report?

**Ground truth.** Yes  
**Generated answer.** Insufficient information  
**With ground-truth passages (diagnostic only).** Yes  
**Failure type.** `R2_wrong_passage`

| # | Required evidence (source, date) | In context | BM25 | Dense | Fused | Final | Sub-query |
|---|---|---|---|---|---|---|---|
| 1 | Sporting News, 2023-12-01: “The official details have not been reported, though the report indicated it will shatter Mike Trout's record 12-year, $426.5 million deal.” | **no** | 12 | 63 | 32 | 25 | 16 |
| 2 | Sporting News, 2023-12-23: “According to ESPN's Jeff Passan, the deal is for $42 million over three years with a club option for a fourth year and an opt out after his second season with the club.” | **no** | 48 | 65 | 52 | – | 2 |

**Retrieved context (top 8).**

1. doc 422 · Sporting News · 2023-12-23 · MLB free agency tracker: Live updates on news, rumors, signings and trades after 2023 Winter Meetings (score 3.23)
2. doc 422 · Sporting News · 2023-12-23 · MLB free agency tracker: Live updates on news, rumors, signings and trades after 2023 Winter Meetings (score 2.60)
3. doc 426 · Sporting News · 2023-12-01 · Shohei Ohtani rumors tracker: Latest news, updates on Dodgers, Cubs & more as free agency short list emerges (score 1.64)
4. doc 480 · Sporting News · 2023-11-27 · Shohei Ohtani rumors tracker: Latest news, updates on free agent's MLB future (score 1.50)
5. doc 480 · Sporting News · 2023-11-27 · Shohei Ohtani rumors tracker: Latest news, updates on free agent's MLB future (score 1.30)
6. doc 426 · Sporting News · 2023-12-01 · Shohei Ohtani rumors tracker: Latest news, updates on Dodgers, Cubs & more as free agency short list emerges (score 1.24)
7. doc 120 · Sporting News · 2023-12-03 · MLB Winter Meetings tracker: Live updates on news, rumors, signings and trades for 2023 free agency (score 1.23)
8. doc 531 · The New York Times · 2023-12-09 · M.L.B. Superstar Shohei Ohtani to Sign $700 Million Deal With Dodgers (score 1.12)

**Underlying cause.** Both required articles are in the context, but not the two sentences with the contract figures. Both are long live-update trackers that discuss many players and rumours. The question asks about contract value in general terms, and the re-ranker prefers chunks about Ohtani's free agency broadly over the passage holding the record figure (final rank 25). The $42 million sentence does not itself name Gurriel, and its chunk mentions him only briefly before moving on to an unrelated item about another player, so it matches the whole question weakly (BM25 48, dense 65, outside the 50 re-ranker candidates). Sub-queries recover the Gurriel passage (rank 2) but not the Ohtani one (rank 16).

## Case 6: First-stage miss: topic words dominate a three-article question (`q1572`, comparison_query)

**Question.** Does 'The New York Times' article suggest that Chelsea Football Club's expansion in the U.S. market is a strategic move under Todd Boehly's co-ownership, while 'The Guardian' and 'Sky Sports' articles focus on Chelsea Football Club's recent match outcomes and player fitness concerns, respectively, without discussing strategic market expansion?

**Ground truth.** Yes  
**Generated answer.** Insufficient information  
**With ground-truth passages (diagnostic only).** Yes  
**Failure type.** `R3_candidate_miss`

| # | Required evidence (source, date) | In context | BM25 | Dense | Fused | Final | Sub-query |
|---|---|---|---|---|---|---|---|
| 1 | The New York Times, 2023-11-15: “Under American Todd Boehly’s co-ownership, expanding Chelsea’s profile and reach in the U.S. would make sense, especially with USWNT internationals Catarina Macario and Mia Fishel playing their club football there — and CBS Sports holding WSL rights.” | yes | 1 | 3 | 1 | 1 | 1 |
| 2 | The Guardian, 2023-10-20: “It was 24 September, Chelsea’s second home Premier League defeat on the spin after the one against Nottingham Forest and they were booed off again.” | **no** | 51 | – | 92 | – | 4 |
| 3 | Sky Sports, 2023-10-20: “Late checks will be made on the fitness of Reece James, Axel Disasi and Nicolas Jackson, while Benoit Badiashile could return from a long-term injury.” | **no** | 27 | – | 55 | – | 1 |

**Retrieved context (top 8).**

1. doc 108 · The New York Times · 2023-11-15 · How U.S. Women’s Soccer Team Lured Emma Hayes Away From Chelsea (score 2.21)
2. doc 108 · The New York Times · 2023-11-15 · How U.S. Women’s Soccer Team Lured Emma Hayes Away From Chelsea (score 1.48)
3. doc 108 · The New York Times · 2023-11-15 · How U.S. Women’s Soccer Team Lured Emma Hayes Away From Chelsea (score 1.35)
4. doc 108 · The New York Times · 2023-11-15 · How U.S. Women’s Soccer Team Lured Emma Hayes Away From Chelsea (score 0.55)
5. doc 108 · The New York Times · 2023-11-15 · How U.S. Women’s Soccer Team Lured Emma Hayes Away From Chelsea (score 0.52)
6. doc 108 · The New York Times · 2023-11-15 · How U.S. Women’s Soccer Team Lured Emma Hayes Away From Chelsea (score 0.46)
7. doc 108 · The New York Times · 2023-11-15 · How U.S. Women’s Soccer Team Lured Emma Hayes Away From Chelsea (score 0.41)
8. doc 108 · The New York Times · 2023-11-15 · How U.S. Women’s Soccer Team Lured Emma Hayes Away From Chelsea (score 0.26)

**Underlying cause.** The Guardian and Sky Sports passages are about a match result and injury checks. The question only describes them abstractly ('match outcomes', 'player fitness concerns') and spends most of its words on Chelsea's U.S. expansion. Their passages rank 51 and 27 in BM25 and outside the dense top 100, so they never reach the 50 re-ranker candidates, while the New York Times article fills all eight slots. The embedding and the term statistics are both dominated by the first clause of the compound query. Sub-queries lift the two missed passages to ranks 4 and 1.

## Case 7: Chunk boundary separates the entity from its fact (`q2278`, temporal_query)

**Question.** After TechCrunch reported on Starz laying off more than 10% of its staff on September 28, 2023, did the same news source report a larger or smaller percentage of layoffs at Synapse on October 8, 2023?

**Ground truth.** Larger  
**Generated answer.** Insufficient information  
**With ground-truth passages (diagnostic only).** Insufficient information  
**Failure type.** `R2b_passage_not_candidate`

| # | Required evidence (source, date) | In context | BM25 | Dense | Fused | Final | Sub-query |
|---|---|---|---|---|---|---|---|
| 1 | TechCrunch, 2023-09-28: “Is laying off more than 10% of its staff ahead of the company spinning out from Lionsgate, CEO Jeffrey Hirsch announced November 3.” | yes | 5 | 2 | 3 | 1 | 1 |
| 2 | TechCrunch, 2023-10-08: “In June, CEO Sankaet Pathak wrote in a blog post that the company had let go of 18% of its workforce as “the current macroeconomic conditions” had begun to impact its clients and platforms, affecting its anticipated growth.” | **no** | – | – | – | – | – |

**Retrieved context (top 8).**

1. doc 49 · TechCrunch · 2023-09-28 · A comprehensive list of 2023 tech layoffs (score 6.89)
2. doc 49 · TechCrunch · 2023-09-28 · A comprehensive list of 2023 tech layoffs (score 5.21)
3. doc 49 · TechCrunch · 2023-09-28 · A comprehensive list of 2023 tech layoffs (score 5.00)
4. doc 49 · TechCrunch · 2023-09-28 · A comprehensive list of 2023 tech layoffs (score 4.98)
5. doc 49 · TechCrunch · 2023-09-28 · A comprehensive list of 2023 tech layoffs (score 4.89)
6. doc 49 · TechCrunch · 2023-09-28 · A comprehensive list of 2023 tech layoffs (score 4.62)
7. doc 49 · TechCrunch · 2023-09-28 · A comprehensive list of 2023 tech layoffs (score 4.54)
8. doc 49 · TechCrunch · 2023-09-28 · A comprehensive list of 2023 tech layoffs (score 4.50)

**Underlying cause.** In the TechCrunch weekly article the sentence introducing Synapse ('Banking-as-a-service startup Synapse confirmed…', character 7492) ends the previous chunk. The chunk holding the evidence starts at character 7574 and refers only to 'The San Francisco-based company' and its CEO, so the word Synapse never appears in it. It is absent from the BM25, dense and fused lists altogether. This is a preprocessing failure (lost coreference), compounded by the long TechCrunch layoffs list taking all eight slots. The annotated evidence is also a June figure (18%) rather than the October layoff the question refers to. A probe (results/case_probes.json) supports this cause: when the oracle chunk is extended back to include the Synapse sentence, the model changes from 'Insufficient information' to the correct answer, 'Larger'.

## Case 8: Same-day ordering: time dropped in preprocessing, and refusal persists without that (`q2290`, temporal_query)

**Question.** Did Polygon recommend Nintendo Switch games after The Verge suggested a GameStop gift card as a last-minute gift option, which could be used to purchase such games?

**Ground truth.** no  
**Generated answer.** Insufficient information  
**With ground-truth passages (diagnostic only).** Insufficient information  
**Failure type.** `G1_false_abstention`

| # | Required evidence (source, date) | In context | BM25 | Dense | Fused | Final | Sub-query |
|---|---|---|---|---|---|---|---|
| 1 | The Verge, 2023-12-24: “Alternatively, you could buy a gift card to a store like GameStop (Amazon, GameStop), which is useful if you don’t know which console your giftee prefers or want to give them the option of buying accessories and games.” | yes | 1 | 6 | 3 | 3 | 1 |
| 2 | Polygon, 2023-12-24: “Luckily, we’ve got six recommendations, ranging from modern Nintendo classics (that you can’t play on any non-Nintendo console) to indie games that are perfect for the Switch.” | yes | 9 | 25 | 10 | 5 | 1 |

**Retrieved context (top 8).**

1. doc 291 · The Verge · 2023-12-24 · Here are over 40 last-minute gifts you can still nab before Christmas (score 2.41)
2. doc 291 · The Verge · 2023-12-24 · Here are over 40 last-minute gifts you can still nab before Christmas (score 2.35)
3. doc 291 · The Verge · 2023-12-24 · Here are over 40 last-minute gifts you can still nab before Christmas (score 1.49)
4. doc 291 · The Verge · 2023-12-24 · Here are over 40 last-minute gifts you can still nab before Christmas (score -0.35)
5. doc 292 · Polygon · 2023-12-24 · 6 games to play first on your new Nintendo Switch (score -0.69)
6. doc 424 · The Verge · 2023-12-18 · The Verge’s 2023 holiday gift guide for kids (score -0.71)
7. doc 291 · The Verge · 2023-12-24 · Here are over 40 last-minute gifts you can still nab before Christmas (score -1.06)
8. doc 291 · The Verge · 2023-12-24 · Here are over 40 last-minute gifts you can still nab before Christmas (score -1.53)

**Underlying cause.** Both evidence passages are retrieved, so this is a generation-stage failure. The question asks whether Polygon recommended games after The Verge's gift-card suggestion. Both articles are dated 24 December 2023; Polygon was published at 15:00 UTC and The Verge at 19:15 UTC, which explains the ground truth 'no'. The chunk header keeps only the date, so the order cannot be determined from the context: a real preprocessing defect. A probe (results/case_probes.json) shows it is not the whole explanation: with full timestamps restored in the oracle passages the model still answers 'Insufficient information'. The model therefore also fails to carry out the timestamp comparison under the current prompt, or reads the loosely worded 'after' differently.

## Case 9: False abstention despite complete evidence (`q0871`, temporal_query)

**Question.** Has the redemption option for cash back rewards as statement credits for cardholders changed between the 'American Express Cash Magnet® card' as reported by Fortune before November 3, 2023, or the 'Fifth Third 1.67% Card' as reported by the same news source?

**Ground truth.** no  
**Generated answer.** Insufficient information  
**With ground-truth passages (diagnostic only).** Insufficient information  
**Failure type.** `G1_false_abstention`

| # | Required evidence (source, date) | In context | BM25 | Dense | Fused | Final | Sub-query |
|---|---|---|---|---|---|---|---|
| 1 | Fortune, 2023-11-13: “When you earn points with the Fifth Third 1.67% Card, you can use them toward a statement credit on your card to offset your balance.” | yes | 6 | 5 | 5 | 8 | 2 |
| 2 | Fortune, 2023-11-03: “If you have the American Express Cash Magnet® card, you can redeem your cash back rewards for statement credits to your account.” | yes | 1 | 2 | 1 | 1 | 1 |

**Retrieved context (top 8).**

1. doc 471 · Fortune · 2023-11-03 · American Express Cash Magnet® Card review: a simple, no-nonsense cash back card (score 5.16)
2. doc 471 · Fortune · 2023-11-03 · American Express Cash Magnet® Card review: a simple, no-nonsense cash back card (score 4.41)
3. doc 471 · Fortune · 2023-11-03 · American Express Cash Magnet® Card review: a simple, no-nonsense cash back card (score 3.39)
4. doc 471 · Fortune · 2023-11-03 · American Express Cash Magnet® Card review: a simple, no-nonsense cash back card (score 3.35)
5. doc 471 · Fortune · 2023-11-03 · American Express Cash Magnet® Card review: a simple, no-nonsense cash back card (score 2.27)
6. doc 471 · Fortune · 2023-11-03 · American Express Cash Magnet® Card review: a simple, no-nonsense cash back card (score 2.25)
7. doc 471 · Fortune · 2023-11-03 · American Express Cash Magnet® Card review: a simple, no-nonsense cash back card (score 2.19)
8. doc 470 · Fortune · 2023-11-13 · Fifth Third 1.67% Cash/Back Card: One of the simplest cash back credit cards with an above-average return (score 1.68)

**Underlying cause.** Both redemption sentences are in the context (final ranks 1 and 8): both cards allow statement credits, so nothing 'changed'. The question is badly formed ('changed between the Amex card … or the Fifth Third card') and asks for a comparison that no excerpt states explicitly. The model refuses instead of comparing the two statements; the instruction to reply 'Insufficient information' when in doubt may contribute (not tested). The oracle diagnostic reproduces the refusal, which rules out distracting context as the cause.

## Case 10: Annotated evidence does not match the question (`q1102`, temporal_query)

**Question.** After Sporting News reported on NBA MVP odds with Jokic and Giannis as early favorites on October 4, 2023, did the approach of sportsbooks, as mentioned in a later article from Sporting News on November 1, 2023, regarding the use of new data and analytics by oddsmakers to set betting lines, remain consistent or change?

**Ground truth.** Consistent  
**Generated answer.** Insufficient information  
**With ground-truth passages (diagnostic only).** Insufficient information  
**Failure type.** `R2b_passage_not_candidate`

| # | Required evidence (source, date) | In context | BM25 | Dense | Fused | Final | Sub-query |
|---|---|---|---|---|---|---|---|
| 1 | Sporting News, 2023-11-01: “When you see a total, such as 210.5 in a basketball game, it represents the combined score anticipated from both teams.” | **no** | – | – | – | – | – |
| 2 | Sporting News, 2023-10-04: “That’s because the oddsmakers are gathering information and applying new data and analytics to their lines to make them as accurate as possible.” | yes | 1 | 3 | 1 | 1 | 9 |

**Retrieved context (top 8).**

1. doc 589 · Sporting News · 2023-10-04 · NBA MVP Odds 2024 Season - Jokic and Giannis early favorites (score 5.82)
2. doc 589 · Sporting News · 2023-10-04 · NBA MVP Odds 2024 Season - Jokic and Giannis early favorites (score 5.80)
3. doc 589 · Sporting News · 2023-10-04 · NBA MVP Odds 2024 Season - Jokic and Giannis early favorites (score 5.80)
4. doc 589 · Sporting News · 2023-10-04 · NBA MVP Odds 2024 Season - Jokic and Giannis early favorites (score 5.64)
5. doc 589 · Sporting News · 2023-10-04 · NBA MVP Odds 2024 Season - Jokic and Giannis early favorites (score 5.53)
6. doc 589 · Sporting News · 2023-10-04 · NBA MVP Odds 2024 Season - Jokic and Giannis early favorites (score 5.36)
7. doc 589 · Sporting News · 2023-10-04 · NBA MVP Odds 2024 Season - Jokic and Giannis early favorites (score 5.34)
8. doc 589 · Sporting News · 2023-10-04 · NBA MVP Odds 2024 Season - Jokic and Giannis early favorites (score 5.26)

**Underlying cause.** The second annotated sentence ('When you see a total, such as 210.5 in a basketball game…') explains how to read an over/under bet. It says nothing about oddsmakers using new data and analytics, which is what the question attributes to the 1 November article. No query-based retriever can be expected to rank it: it is absent from all first-stage lists. The model also abstains with the oracle passages. This is a dataset annotation problem and bounds the achievable completeness.
