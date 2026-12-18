# Predicting Reverse-Sweep Contrast in Conductive AFM with Shared Neural Classifiers

Guangyao Chen and Wenhao Yuan · ML for Microscopy Hackathon 3 · Challenge 1.24

[Paper](https://gary23ai.github.io/mh3-124-mos2-defects/Paper.pdf) · [Video with English captions](https://gary23ai.github.io/mh3-124-mos2-defects/) · [Sources and data](SOURCES.md)

Bidirectional current measurements at individual sites in MoS₂

We aligned opposing voltage sweeps and paired each defect current with a local background. Two sites retained trackable, same-sign contrast at 19 and 15 of 41 biases. A third strong candidate had no retrace match and failed the paired test at every bias.

## Check the reported results

Run "python check.py" in this directory with Python 3.12. This quick check uses only the standard library and the included measurement summaries in reference/. It recomputes endpoints without the original image files. The raw scans are distributed by the challenge providers.

## Run the analysis from data

[Challenge brief](https://github.com/KalininGroup/2026_ML_for_Microscopy/blob/1f534a229ef7a149782220b2094428c85e434ff6/1.%20Data%20Analysis%20%26%20Reconstruction/1.24_Defect-Induced%20Electronic%20States%20in%20MoS%E2%82%82%20Using%20Conductive%20Atomic%20Force%20Microscopy/1.24_README.md) · [Data source](https://ucmerced.box.com/s/spb7ag52o64ahdscqbahuyvs6evp7nsm)  
UC Merced · Kevin Sutherland

Use a directory containing Dataset 1 and Dataset 2, with the original 85 nm Asylum .ibw files under each folder. The descending and ascending sweeps cover 41 biases. Results include per-site and local background currents in A in iv_12_D0.csv through iv_12_D5.csv, tracking flags, and bias_flags.csv. In that last table pass3 requires trackable same-sign contrasts in both directions at three standard errors. pass6 doubles the error assumption. The two control subfolders separate retrace alignment and the restricted detection scale.

Use a fresh extraction on Linux with Bash, Python 3.12 and a CPU. The full workflow writes to results/ and leaves the compact reference untouched. From the directory containing this README, run

~~~bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
bash run.sh "/absolute/path/to/extracted/data"
~~~

The last step runs the analysis and checks the regenerated measurements. Use "python check.py results" to repeat the numeric checks. The full analysis uses local files only. No cloud account, instrument, access token or scoring service is needed to run the scripts. Tests on the same data do not measure generalization to new acquisitions.

## Provenance

We developed this project during the hackathon, 15–17 December 2026. The supplied measurements and the published methods cited here predate this analysis. We used no external pretrained model for inference.

Wenhao Yuan developed the main implementation. Guangyao Chen coordinated the independent replay and additional checks.

The analysis can be checked offline using the bundled results. Python dependencies appear in requirements.txt. Code and data credits are in SOURCES.md.

## Learning experiment

In a separate sensitivity analysis, five sites matched after registering the first sweep alone. On 205 site-bias pairs, the shared network predicted a trackable same-sign reverse contrast with a Brier score of 0.0832. Logistic regression scored 0.0888. Their paired site-bootstrap interval for the difference includes zero. We retain direct bidirectional flags for reporting.

Run python check_learning.py for a quick check of the archived learning results, using only the standard library. See [the implementation, controls and limitations](extension/README.md). Run bash learn.sh with the same data path after the main analysis.

## Two additional reverse-sweep measurements

Run `python sprint/check.py` with NumPy. This offline sensitivity study uses the [released whole-site out-of-fold predictions](extension/evidence/sensitivity/oof.csv) from the single-head network. For each of 128 random 21/20 partitions, the script acquires the two eligible return labels with probabilities nearest 0.5, fits one regularized shift in log odds, and scores the other 20 disjoint test biases. The same partition applies to every site. The implementation independently solves the convex objective by bisection and compares each site with [the archived scores](sprint/site_scores.csv).

The first set of partitions gave mean Brier scores of 0.08045 before and 0.07526 after the update. The mean improved in 115 of 128 partitions, but only two of five sites improved on average. A second seed gave 0.08058 and 0.07365. Both comparisons are conditional on matched sites within one field. These simulated measurements cost two extra return labels per site. The original zero-feedback comparison remains in Table 1.
