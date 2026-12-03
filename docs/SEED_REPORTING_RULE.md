# Seed reporting rule (written 2026-12-04, before any result of seeds 20261123-25 exists)
Seeds 20261123/24/25 may run both on Kaggle (2xT4, same environment as seeds 20261121-23) and on a single-GPU server.
- Primary mean ± sd: the Kaggle run of each seed.
- A server run enters the table only if the Kaggle run of that seed never reaches step 75,750; it is then labelled with J-DEV-01..05.
- Every completed run is listed, whatever its result. No choosing between duplicates by score.
- The paper endpoint is FINAL at step 75,750 on the official NYU test (654), locked evaluator; the in-run dev eval is not that number.

Amendment 2026-12-04, still before any result of these seeds: the duplicate rule covers seed 20261123 as well.

Amendment 2026-12-04 01:20 ICT, still before any result of seeds 20261123/24/25:
- Seed 20261124 may also run on Colab (1 GPU).
- "Never reaches step 75,750" is judged when the revised paper is submitted: if the Kaggle run of a seed has not finished by then, the completed single-GPU run of that seed is reported, labelled with its deviations. If both finished, Kaggle is reported.
