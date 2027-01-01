"""Spot variance of rough Bergomi at one horizon: lower-tail ES and VaR with error bounds."""

from chaoscert import WickTilted, certify

spot_variance = WickTilted(A=0.235**2, sigma=1.9)  # xi0, eta
with_sensitivity = WickTilted(A=0.235**2, sigma=1.9, q=0.25)  # plus 0.25 times its sensitivity to eta

for name, x in [("v_t", spot_variance), ("v_t + 0.25 dv_t/deta", with_sensitivity)]:
    c = certify(x, H=0.10, t=0.5, alpha=0.975, eps=1e-6)
    print(name, c, sep="\n", end="\n\n")

print(certify(spot_variance, H=0.10, t=0.5, alpha=0.975, eps=1e-6, side="upper"))
