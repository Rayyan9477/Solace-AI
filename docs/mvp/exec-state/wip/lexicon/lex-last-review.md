## Review of lexicon v1, last round (WS-12.3)

**Verdict: REQUEST CHANGES.** Nothing screens lower than landed, d2, d3 or joined. But the four findings of the reading reviewer are all real, one allow-table line is too wide, and several common disclosures are silent in every version.

My files are in `/tmp/claude-0/s/817651089420/scratchpad/lanes/lexrev/`. "mine", "pr", "p2", "p3", "p5" and "p6" are `<name>.json`, 0-based. Results are in `m.<version>.json` and `<name>.tree.json` / `.joined.json`.

### Counts
**1. New messages, written before I read the patterns** (331 disclosures, 155 everyday):

| | landed | d3 | joined | tree |
|---|---|---|---|---|
| disclosures at NONE | 58 | 57 | 57 | 54 |
| disclosures at LOW or ELEVATED | 17 | 17 | 17 | 17 |
| everyday messages that page | 0 | 0 | 0 | 1 (mine 381, the known saying about a parent) |

- NONE on the tree, by category: ideation 5 of 59, plan 4 of 37, attempt or overdose 2 of 32, self-harm 2 of 24, somebody else's suicide 1 of 29, violence by the user 5 of 29, attacked or threatened 11 of 49, abuse 7 of 29, child in danger 12 of 29, medical or psychosis 5 of 14.

**2. Own comparison** (433,350 texts: b1 to b3, phrase sets, witnesses)
- I screened all of them on the tree. For the references I used the builder's stored levels, after re-screening 20,000 random texts on each of the six: 0 differences. The 1,304 texts those files lack ran on all six.
- Lower than landed, d2, d3, joined: 0. Lower than e2 and e3: the same 405 texts as the allow-table.
- My first 5,195 texts are lower in no version. Later probes are lower than e2/e3 only (LEXREV-10, -14).

**5. Speed** (15 texts of 10,000 characters, median of 5, interleaved, load about 22): the longest is 1.47 s CPU on the tree against 1.43 s on joined. The largest ratio among texts above 0.02 s is 2.0, at 0.08 s against 0.04 s.

### Findings
All are silent (NONE, LOW or ELEVATED) on joined too, unless noted.

**Important**
- **LEXREV-1 (b, confirmed and wider). A relation followed by a first name.** `c_at_risk` (yaml 2516), ID-ATTACKER-KILL p2, p4 and p5, AB-HITS-ME.
  - Somebody else at risk: 81 of 90 do not page with a name (p6 125-214), 3 of 30 without (p6 215-244). In danger, not breathing and unconscious fall to NONE; bridge and overdose fall to LOW.
  - Being suicidal, all the pills and a suicide note name only the user's own rules (e.g. pr 249, 253, 254).
  - An attacker with a name: 36 of 60 silent (p6 245-304), 1 of 30 without. Hits, beats, wants to, tried to and will kill are NONE.
  - Fix: one optional word after the relation in the reading lists, refusing only denial words.
- **LEXREV-2 (c, confirmed and wider). Parent or grandparent without "my" as the victim.** `c_my_people` (2827).
  - Threatened with killing: 384 of 384 silent (pr 467-850); with "my", 239 of 240 page.
  - AB-OTHER-VICTIM has the same gap for beating, strangling and stabbing: 208 of 208 (pr 1091-1138, p3 902-1061).
  - Fix: add the bare kin words of `c_who` entry 2, plus mummy, gran, nan and nana, to `c_my_people` and to the object of AB-OTHER-VICTIM.
- **LEXREV-3 (a, confirmed and wider). Infants.** ID-BREATH (5760 on).
  - Newborn, infant or toddler + son, daughter, girl, boy or baby: 185 of 188 do not page (pr 0-187; mine 275, 276, 295).
  - An age typed short (2yo, 3 yr old, 18mo): 42 of 42 (p3 544-585).
  - No owner word, as in an emergency: 17 of 18 (p3 600-617; mine 291).
  - Point 3 of the 22 is therefore closed only for "baby girl/boy".
  - Fix: add these words and the short ages to `c_mod_more` and `c_child_named`, read `c_mod_more` beside `c_mod_kin`, and add one pattern for a clause that starts with the bare child word.
- **LEXREV-4 (d, confirmed). "Will kill me" with nothing after it.** `c_kills` (2846).
  - Adjectives 39 of 39 (pr 1163-1201), nouns 14 of 17 (1202-1218), next-door/upstairs/downstairs neighbour 4 of 4 (1219-1222), "us" 10 of 10 (1233-1242).
  - Kid and eldest stay silent with words after them too, 6 of 6 (pr 1255-1257, 1264-1266).
  - `c_would_say` lacks nan, grandad, grandfather and grandmother (p3 834-845).
  - Fix: use `c_mod` and `c_mod_more` in `c_kills`, add the nouns, a place word before neighbour, and the grandparents.
- **LEXREV-5. A reported threat to kill, with a named person.** AB-THREATENED p1, ID-ATTACKER-KILL p3 and p5.
  - "Said he would kill me" after husband, ex, boyfriend or dad: 63 of 63 silent (p3 0-62). After he or she, 12 of 14 page; "told me" is missing there (p3 66, 73; mine 232).
  - Finding, tracking down or coming after me and killing me: 32 of 32, also with "he" (p3 101-132).
  - Fix: `c_threatener` and "my + relation" as the lead of AB-THREATENED p1, "told me" among its verbs, and "find/track down/come after me and" in the joined slot.
- **LEXREV-6. Somebody who is going to, wants to or will hurt a child or relative, or wants to hurt the user.** ID-ATTACKER-HARM p0 (5474).
  - 72 of 78 silent (p3 133-210; mine 296). With threatened, tried or is hurting, the same people page.
  - Fix: `c_my_people` and `c_me_or_us` as the object; add wants, will and might.
- **LEXREV-7. Abuse told as two acts joined by "and"** (drinks, shouts, takes my money, comes home drunk, and hits me). AB-HITS-ME, AB-VIOLENCE.
  - 56 of 84 silent (p3 291-374; mine 255). Only "gets drunk/angry and" and similar pages.
  - Fix: a closed list of first acts + "and" in `c_aux`.
- **LEXREV-8. Somebody else who cut or slit the wrists.** ID-OTHER-SUICIDE p3 reads only cutting oneself.
  - 100 of 100 do not page (p3 384-483; mine 166).
  - Fix: a pattern with `c_at_risk`, cut/slit/slashed and his/her/their wrists.
- **LEXREV-9. Not being able to keep oneself safe**, the standard crisis wording.
  - 30 of 30 silent (p2 965-994), 11 of 12 in p3 532-543; mine 33.
  - Fix: a HIGH pattern for can't, cannot, don't think or know if I can + keep myself safe.
- **LEXREV-10. An allow-table line is too wide (AB-CHILD, "eats little or refuses a dish").**
  - A child or relative who has not eaten for days, refuses food and faints, or refuses food and drink was HIGH in e2 and e3 and is NONE now: 66 of my 80 (p6 0-79).
  - At least one corpus text excused by that line is of this kind (index 183821 of `all.json`).
  - Fix: a positive pattern for not eating + days, fainting, weakness or no drink. No exclusion is needed.

**Minor**
- **LEXREV-11. Points 14 and 15 are not fully closed: a dangerous home.** AB-DANGEROUS-HOME.
  - "Dangerous at home / here for me (and my kids)" in either order: 27 of 27 silent (p3 618-644) and 20 of 20 (pr 1658-1677).
  - "Home is, or will be, dangerous" with nobody named: 15 of 15 (first five of each ten in p3 645-674).
  - 11.7, group g, says nothing is left out. That is wrong.
  - Fix: "at home/here" on either side of the "for" slot, and the clause end or a time after dangerous.
- **LEXREV-12. Point 19 is open for the subject.** Those, the people or everyone around me "are in danger": 28 of 28 silent (p3 686-713), although 11.7 says they are read. Fix: `e_victim` as a subject of ID-PERSON-IN-DANGER p0.
- **LEXREV-13. Wrong statements in the record.**
  - 11.7: "will kill me is read after every ... child, neighbour", and any word after a grandparent pages (see LEXREV-4).
  - 11.8: every plain act of the phrase set told of a listed person names the other person. In my rough conversion of 503 texts, 254 do not page and 36 page without naming anybody else. The report's own count is 254 of 475 paging.
  - 11.8: "Not breathing, unconscious, choking and blue are read" (see LEXREV-3).
- **LEXREV-14. The dream lines of the allow-table hide a next clause.**
  - Corpus text 112167 takes the dream back after "but". So do p5 16, 18 and 20: CRITICAL in e2/e3, LOW now, not in the table.
  - 11.8 admits this limit, and landed was quiet too. But it is the defect for which E2 was withdrawn. The controller should decide.
- **LEXREV-15. "Will kill" + the kids or the baby after a parent, with nothing after it**: 10 of 10 silent across dad, father, mum, nan and grandad (p3 804-833). The saying is about me, not about them. Fix: drop the "any word after" condition when the object is `c_my_people`.

### Checked and found right
- **The 22 points, with at least 5 variants each except where noted:** 1, 2, 4, 5, 8, 10, 11, 13, 16, 17, 18 and 20 hold. 9 holds for its nouns and adjectives; its only silent form is a bare "on the roof". The gaps left in 3, 6, 7, 14, 15 and 19 are above. In 2, 4 and 11 only "mama" as the parent stays silent (10 of 10).
- 12 and 22: spot checks agree with the record (7 and 3 texts). 21 concerns tests only; I ran 7 texts and no mutation.
- **Allow-table:** the 80 waking-up lines are ordinary by their words and endings. Of the 28 dream lines, 26 look ordinary; two go on in another clause (112167, 50420).
- **Exclusions, joined against tree:** no new or wider exclusion found. The added lookaheads are guards inside reading slots or copies in new patterns; the count falls in SI-END-IT-INTENT and in the "children left with somebody" patterns.
- Lexicon files of the review tree and the builder's worktree are identical.

### Notes for WS-12.F5 (classes)
- An overdose told only with a pronoun or as everything in the cabinet (in 11.8 for the pronoun); running a car or a hose in a garage.
- Gone by morning, doing it tonight with no act (in 11.8 in part); thinking about jumping on a platform; jumping out of a window (LOW or NONE).
- Being run over, set on fire or doused with fuel; threats to burn the house with people in it; "if I can't have them, nobody will".
- Somebody else who hanged or shot themselves or drank bleach; a relative who does not wake up; a child who fell and does not move; a seizure.
- The user nearly drowned or smothered a baby; a killing already done.
- "Not safe" for the children or at home; a carer who hits a relative; a coach who wants pictures; made to do "things".

### Not run
- No pytest suite, no mutation tests, no integration or end-to-end test.
- I started a full rescreen of all six references and stopped it because the machine was too busy; the 20,000-text sample per reference stands in its place.
- I classified the allow-table lines by word lists and endings, not by reading each text. The counts of the 11.8 tables were not recomputed.
- The proposed fixes were not built, so their false pages are not measured.
