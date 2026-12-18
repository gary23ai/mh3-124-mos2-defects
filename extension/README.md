# Learning experiment for problem 1.24

In a separate sensitivity analysis, five sites matched after registering the first sweep alone. On 205 site-bias pairs, the shared network predicted a trackable same-sign reverse contrast with a Brier score of 0.0832. Logistic regression scored 0.0888. Their paired site-bootstrap interval for the difference includes zero. We retain direct bidirectional flags for reporting.

## Evaluation design

The target is a trackable response on the other sweep at least three standard errors from zero and of the same sign as the first sweep. The primary analysis separately requires both measurements above threshold. Features include discovery contrast magnitude and sign, tracking, drift, number of tracks, local background, uncertainty and bias. The direct rule uses a trackable discovery signal of at least three standard errors. Its calibrated version predicts training event frequencies conditional on the binary rule. Brier score is mean squared probability error. Each fold leaves out an entire site.

The primary fit uses positions derived jointly from both sweeps. Never identify a site by its list index across registrations. Run python extension/sites.py to verify the archived correspondence. The translation maximizing three-pixel matches links primary sites D0, D1, D4 and D5 to retrace entries 0, 1, 2 and 3, respectively. Primary D2 and D3 have no match. This is distinct from the following first-sweep-only analysis. We also repeat detection, registration and extraction on the descending images alone. We match sites to the original detections by the translation that maximizes the number within three pixels, refined by median displacement. Only locations enter matching. The paired reconstruction supplies evaluation labels. This procedure conditions on successful matching, with possible residual dependence on the common geometry. A site bootstrap with fixed predictions is descriptive with so few sites.

The small neural comparison is inspired by [Gorishniy, Kotelnikov and Babenko, TabM, ICLR 2025](https://openreview.net/pdf/bebc365e6ad7a313ae48f559c61d88dcf595c492.pdf). Our NumPy implementation uses eight members with a shared 16-unit projection, trainable input and hidden gains, tanh nonlinearities and separate readouts. A one-member version and logistic regression serve as controls. Network probabilities are averaged across three random initializations. A finite-difference check exercises every type of trainable parameter. We trained from scratch without a published checkpoint.

## Reproduction

Use the CPU environment in the main README. Run the main analysis first. Then, in the same directory, run

~~~bash
bash learn.sh "/absolute/path/to/extracted/data"
~~~

Results go to results/extension/. The files under extension/evidence/ are the archived data products. Run python check_learning.py results/extension to repeat the numeric summary on the new results. These are comparisons on the same acquisitions, with repeated attempts. No external test score is available.
