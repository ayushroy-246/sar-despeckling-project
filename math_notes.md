# Math notes

## Model
I = R * S, S ~ Gamma(shape=L, scale=1/L), E[S] = 1, Var[S] = 1/L.
Two looks I1 = R*S1, I2 = R*S2 with S1, S2 independent.

## 1. Log-domain bias
y = log I = log R + log S.  For S ~ Gamma(L, 1/L):
E[log S] = digamma(L) + log(1/L) = digamma(L) - log(L) =: c   (c != 0).
Examples: L=1 -> c = -0.5772 (exp(c) = 0.56);  L=4 -> c = -0.1302 (exp(c) = 0.88).
Var[log S] = trigamma(L).

## 2. Naive loss
Minimising E||g - y2||^2 over g(y1) gives g* = E[y2 | y1] = E[log R | y1] + c
(because S2 is independent of y1). So exp(g*) is too dark by about exp(c).

## 3. Corrected loss
Target y2 - c has conditional mean E[log R | y1], so the bias constant is removed.
Caveat: by Jensen, exp(E[log R|y1]) <= E[R|y1], so a small residual darkening can remain
(it is a geometric-mean-type estimate, unbiased in log domain, not in intensity domain).

## 4. Gamma NLL loss
With r = exp(g), the Gamma likelihood of I2 given reflectivity r is
p(I2|r) ∝ I2^(L-1) * (L/r)^L * exp(-L*I2/r).
Negative log-likelihood (drop constants): ell(r; I2) = L*(log r + I2/r) = L*(g + I2*exp(-g)).
Expected over S2: E[ell] = L*(g + R_c*exp(-g)) where R_c = E[I2|I1] = E[R|I1] (since E[S]=1).
d/dg: L*(1 - R_c*exp(-g)) = 0  ->  exp(g*) = E[R|I1].
So the Gamma loss is unbiased in the INTENSITY domain: E[Rhat] = E[R] (radiometric bias = 1).

## 5. Why two copies work (Noise2Noise)
Noise of I2 is independent of I1 and has the right mean, so the best predictor of I2 from I1
is the conditional mean of R given I1; the network cannot learn the unpredictable noise.

## 6. Correlation (stretch A)
Real speckle is correlated across neighbouring pixels (system point-spread function, SLC
oversampling). Blind-spot methods (Noise2Void, Speckle2Void) assume the noise at a pixel is
independent of its neighbours; with correlated noise the neighbours leak part of the noise
into the prediction, so denoising is incomplete. Two-copy training is unaffected: the noise
of I2 is independent of I1 even if it is correlated inside each image.
Spectral whitening of SLC data removes most of the correlation.
In our code: Gaussian-smoothed speckle (corr_sigma). Note that smoothing also lowers the
noise variance (effective looks > L), so mention this in the report.

## 7. Plain-English explanation (about 150 words)
Radar speckle multiplies the true image. After taking the log it becomes additive, but its
average is not zero: it equals digamma(L) - log(L). A network trained with ordinary squared
error against a noisy log image learns the true log image PLUS this constant. When we undo the
log with exp(), the picture comes out darker by exp(c): about 0.56 for L=1 and 0.88 for L=4.
The corrected loss subtracts the constant from the target, so the network learns the true log
reflectivity. The Gamma loss does not use the log of the noisy image at all. It is the exact
negative log-likelihood of the Gamma noise, and its expected value is lowest exactly when the
network output equals the true reflectivity, so the output has the correct brightness without
any manual correction.