# First two Science chapters: offline preparation

11 distinct staged-able coefficient-matching rows after comparing against the canonical 40-question private review pack. This is not an exhaustive bank dedup and not complete chapter coverage. Zero rows approved or released.

Source candidate tasks are licensed CC BY 4.0 from Siyavula Education, Everything Maths and Sciences. Their source URLs, exact EPUB locators, attribution and change limits are carried per candidate. The eight balancing keys were independently checked, not publisher-key matched (the exact source edition has empty solutions). Five acid keys were independently checked and publisher-solution image matched. Products are supplied in the matching adaptation, so the acid runtime tasks check balancing only.

Generate review rows from the repo root:

```sh
PYTHONPATH=backend python -m etl.balancing_to_bank --out /tmp/class10-science-review \
  --batch "review-data/class10-science-first-two/balancing-eight-candidates.json|1|Chemical Reactions and Equations|balancing-equations|0" \
  --batch "review-data/class10-science-first-two/acids-five-candidates.json|2|Acids, Bases and Salts|acid-reactions|1" \
  --exclude siyavula-g10-physical-science-14.2-06,siyavula-g10-physical-science-14.2-10
```

Do not run generated staging SQL on production. The builder defaults to ROLLBACK; real database rehearsal and existing owner approval gates still apply. This PR changes runtime support but does not import, publish, merge or deploy content.

QA fixture: from frontend, `node qa-class10-matching.mjs /tmp/class10-matching-qa`. The checked-in fixture contains outputs of the real deterministic Python grader for full/partial/no-answer cases. All requests are intercepted locally. No live account or production API is called. Native mobile pickers and a real screen reader remain unverified.
