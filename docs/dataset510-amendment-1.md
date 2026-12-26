# Amendment 1: stopping point of the plate runs, 5 % -> 10 % refused plates

Decided by the user on 2026-12-25, **AFTER seeing results** (15 of 259 plates of the 510 run were refused at that time, 5.8 %).

- Changed: only the share of refused plates at which a run stops, from 5 % to 10 % (51 of 510; also 10 % of each group of the extra plates).
- Not changed: the limit per plate (0.5 % of a signal before the first possible arrival), the calculation, the plan. Refused plates are logged, never used and never replaced.
- Reason: refused plates are excluded anyway. Earlier plates refused for the same reason (S1 and S1+S3, 0.53-0.82 % early signal) were within the 5 % training limit against direct simulations (docs/dsm-stage6-ray-walls-protocol.md, H1a and H results).
- **The cause of the early signal is still unknown.**

Use: the 510 run ended on 2026-12-25 at 19:37 under the ORIGINAL limit: 483 accepted, 25 refused (the 26th would have stopped it), 2 not possible with this method (F395, F396). The change therefore takes effect for the extra plates only and is made only in their copy of the repository; ~/TRAXIS keeps 5 %.

Known then: 25 of 25 refusals are for early signal, worst signal at 100 kHz in 20 and at 300 kHz in 5. They lie mostly near the corner sensors: of the 41 one-recess plates in the 50 mm square x 100-150, y 50-100 of the eighth, 11 (27 %) were refused; of all 93 plates with a recess there, 15 (16 %).

## Addition: the area rule (2026-12-25, also AFTER seeing results)

- The user had set: tell first, before the 1,700 plates, if one size or an area with at least 20 plates lost more than 25 %. Sizes: at most 9 % lost (30 x 2.0 one-recess plates 21 %). Area: the square x 90-115, y 55-80 mm of the eighth (and its mirrored and rotated copies), near the corner sensors, lost 6 of 20 plates (30 %).
- Decision of the user after seeing this: the 1,700 extra plates are made all the same, corner areas included as planned. The area rule no longer stops the work; the area is only reported.
- Unchanged: 0.5 % early-signal limit per plate, 10 % stopping point per group, all other stop rules. Refused plates are not used, replaced or made again.
- Consequence to be stated with every result: fewer training examples with a recess in this area; it is named in the README of the dataset as a known weak spot.
