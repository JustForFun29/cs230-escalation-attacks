# Notes behind the final report

Measured facts (safe to cite) and open questions (NOT verified: hypotheses, not
conclusions) behind `final/report/main.tex`. The only open item in the report is the
GitHub link in Section 6. After any edit rebuild with `tectonic main.tex` (or
`latexmk -pdf main.tex`) and check that Section 6 still ends on page 5.

## Measured facts (10 capture-level splits, seeds 0-9; full dump in report/results/summary.txt)

Clean system
- Light: acc 0.87 +- 0.16, macro-F1 0.61. Heavy: 0.90 / 0.70. Cascade: 0.88 / 0.68.
- Cascade clean ER 0.12 (median 0.086), cost 0.51 MFLOPs vs 2.68 for heavy-only.
- Split variance is large: accuracy 0.50-0.99; clean ER 0.005-0.50 although tau is
  always calibrated to 10% on validation (seed 0: val has 178 flows; seed 9: tau = 0.991).
- Seed 0: test is 84% file transfer and 932 of those flows are confidently labelled C2
  by BOTH models (scp vs ssh look the same in the first packets).

Attack at eps_s = 0.1, eps_t = 50 ms
- ER: clean 0.12 -> random(all) 0.26 -> random(first N) 0.30 -> constrained PGD 0.48.
- PGD > random(first N) on 10/10 splits. Cost ratio PGD/clean: median 3.5x (1.6x-4.5x);
  PGD/random(first N): median 1.45x (1.08x-2.58x).
- Cascade accuracy 0.875 clean -> 0.895 under PGD. Final label changes on 3.7% of flows
  on average, median 0.5% (one split: 31%). Light model's own argmax flips on 9%.
- Delay only: 0.45. Padding only: 0.19 (random padding only: 0.11 = clean level).
- Sweep eps_s 0 -> 0.5 (eps_t = 50): ER 0.45 -> 0.53. Sweep eps_t 0 -> 200 ms
  (eps_s = 0.1): 0.19, 0.30 (5 ms), 0.35 (10), 0.42 (25), 0.48 (50), 0.56 (100), 0.62 (200).
- The attack uses 41 of 50 ms on average and 6.4% of the 10% padding budget.
  Mean added delay per packet position 1..8: 13.3, 11.3, 5.8, 2.3, 0.8, 1.4, 4.3, 2.0 ms.
- Unconstrained references: sizes only (L-inf 0.1) 0.33; sizes+timing 0.1 -> 0.37;
  sizes+timing 0.3 -> 0.63. They use a different kind of budget, so they are not
  comparable one-to-one and are not an upper bound.

Per class (pooled): streaming 0.17 -> 0.81, chat 0.08 -> 0.79, C2 0.29 -> 0.83,
VoIP 0.16 -> 0.16, file transfer 0.04 -> 0.14. File transfer is 62% of the attacked flows.

Black-box transfer: ER 0.29 (random first-N: 0.30). Surrogate test accuracy 0.65 on
average (0.18-0.97), i.e. the surrogate itself is often a poor model.

Hyperparameters
- N=4: light acc 0.73, clean ER 0.28. N=16: acc 0.86, no gain over N=8 at 2x cost.
- 32 channels: acc 0.86 at 0.05 MFLOPs; PGD ER 0.35 (vs 0.48 for 64 channels).
- tau target 0.05 / 0.10 / 0.20 -> PGD ER 0.41 / 0.48 / 0.69.
- PGD 30 steps, alpha_t = 10 ms: 0.43 (median 0.27); 100 steps, 1 ms: 0.48; 300 steps: 0.49.

Defense (adversarial fine-tuning, 8 epochs)
- White-box PGD ER 0.48 -> 0.22 (median 0.46 -> 0.14). Clean ER 0.11, light acc 0.87,
  cascade acc 0.88: unchanged. With 2x delay budget: 0.25. Random on defended: 0.20.
- Seed 9 stays bad (clean ER 0.51, attacked 0.86).

## Open questions to think about (hypotheses, not verified)

- Why does delay dominate? Is it the log(1 + dt) feature (small base inter-arrival
  times mean a few ms change the feature a lot), or the size of the budget itself
  (50 ms vs 10% of bytes are not comparable units)? What would test this?
- Why do VoIP and file transfer resist? VoIP flows are 96% VPN and there are few of
  them; file-transfer flows are often 3-4 packets long. Does the attacker simply have
  too few own packets in the first 8? (The per-position "share of initiator packets"
  in Figure 2 is relevant.)
- Is the weak transfer result about transferability, or about the surrogate being a
  bad classifier (acc 0.65)? A surrogate trained on all training captures would separate
  the two.
- The defense is evaluated only against the same PGD it was trained on. An adaptive
  attacker (different loss, more steps, larger budget) is not tested.
- Cost is FLOPs, not measured latency or throughput; no real pipeline was loaded.
- One dataset; UTMobileNet2021 transfer from the proposal was not done.
- The padding budget is relative to the initiator bytes in the first 32 packets, while
  the light model reads 8.
- With std this large, which claims hold per split (paired) and which only on average?

## Things to check before submitting

- VNAT license: checked 2026-12-03. Neither the dataset page
  (https://www.ll.mit.edu/r-d/datasets/vpnnonvpn-network-application-traffic-dataset-vnat)
  nor the download directory states a license or terms of use. The report says so.
  Do not commit VNAT_Dataframe_release_1.h5 to the GitHub repo.
- Related work, checked against abstracts / publisher pages: FastFlow, CATO, VNAT paper,
  Nasr et al., DeepSloth, SoK, Deep Packet (models and venue), ILFO (via its project page
  and a survey). The text was corrected where it was wrong.
- Still NOT verified against the original paper (publisher pages blocked): Wang et al. 2017
  ("1D-CNN over the first bytes of a flow" and pages 43-48 come from secondary sources);
  the author order of the Deep Packet journal version; the padding/dummy-packet details of
  Nasr et al. come from a search summary of the USENIX abstract.
- Add the GitHub link and, if the repo is private, add your CA.
- Author e-mail and the Contributions section.
