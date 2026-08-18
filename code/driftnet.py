"""driftnet.py -- two-head CNN for PS2 Drift-Sense.

    HEAD A  geometry   : (theta_deg, log_scale)   -- regression
    HEAD B  ambiguity  : P(classical localizer fails)  -- single logit

One shared backbone, one training run. The two jobs are chosen from Session-5
measurement, not from the original plan:

  * The classical Stage-1 scale sweep costs ~2.0 s/pair (41 correlations) and is
    ~97% of pipeline runtime. If the net predicts (theta, scale) well enough,
    the sweep shrinks to a narrow VERIFIER window around the prediction. It is a
    verifier, not a replacement: if no good correlation peak is found in the
    window we fall back to the full sweep, so accuracy cannot regress -- only
    runtime changes. See `verifier_window()`.
  * theta is the estimate that noise actually breaks: classical |dtheta| goes
    0.037 deg at noise 1.0x -> 0.165 deg at 3.5x (n=133). `manhattan_angle` runs
    Sobel gradients on raw pixels, so shot noise and speckle attack it directly.
    A net trained across the whole ladder has a real target to beat.
  * The ambiguity head exists because the official test set contains a
    deliberately ambiguous periodic region "specifically designed to test
    failure mode awareness". On pure-periodic pairs recall@20 is 6-29%, i.e. the
    truth is usually not even among the candidates -- so the correct output
    there is an explicit AMBIGUOUS verdict, not a forced guess.

Deliberately small (~1.1 M params). A big net memorises our generator, and the
real test data is Applied Materials', not ours.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# Label normalisation. theta ~ U(-5, 5) deg and log_scale ~ log U(0.883, 1.133),
# i.e. roughly +-0.12. Left unnormalised, the theta term would dominate the loss
# by ~40x and the scale head would never train.
THETA_SD = 2.9
LOGS_SD = 0.07


def _blk(cin, cout, stride=1):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, stride, 1, bias=False),
        nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        nn.Conv2d(cout, cout, 3, 1, 1, bias=False),
        nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class DriftNet(nn.Module):
    def __init__(self, width=24, in_ch=3):
        super().__init__()
        w = width
        self.stem = nn.Sequential(
            nn.Conv2d(in_ch, w, 5, 2, 2, bias=False),
            nn.BatchNorm2d(w), nn.ReLU(inplace=True))          # 256 -> 128
        self.b1 = _blk(w, w * 2, 2)                             # 64
        self.b2 = _blk(w * 2, w * 4, 2)                         # 32
        self.b3 = _blk(w * 4, w * 6, 2)                         # 16
        self.b4 = _blk(w * 6, w * 8, 2)                         # 8
        c = w * 8
        # Both pooled statistics are kept: the mean is the right summary for a
        # global property (lattice orientation/pitch), while the max responds to
        # localized one-off content -- scribe corners, dummy blocks -- which is
        # precisely the cue the ambiguity head needs.
        self.head_geom = nn.Sequential(nn.Linear(c * 2, 128), nn.ReLU(inplace=True),
                                       nn.Linear(128, 2))
        self.head_amb = nn.Sequential(nn.Linear(c * 2, 128), nn.ReLU(inplace=True),
                                      nn.Dropout(0.2), nn.Linear(128, 1))

    def forward(self, x):
        h = self.b4(self.b3(self.b2(self.b1(self.stem(x)))))
        f = torch.cat([h.mean((2, 3)), h.amax((2, 3))], 1)
        g = self.head_geom(f)
        return g[:, 0] * THETA_SD, g[:, 1] * LOGS_SD, self.head_amb(f)[:, 0]


def loss_fn(pred, y, w_amb=0.5, huber_beta=1.0):
    th, ls, amb = pred
    # Huber on the NORMALISED residual: a few pairs will always be badly
    # estimated (pure-periodic ones carry no usable lattice signal at all), and
    # plain MSE would let those dominate the gradient.
    lt = F.smooth_l1_loss(th / THETA_SD, y[:, 0] / THETA_SD, beta=huber_beta)
    lsc = F.smooth_l1_loss(ls / LOGS_SD, y[:, 1] / LOGS_SD, beta=huber_beta)
    la = F.binary_cross_entropy_with_logits(amb, y[:, 2])
    return lt + lsc + w_amb * la, dict(theta=lt.item(), scale=lsc.item(), amb=la.item())


class Pairs(torch.utils.data.Dataset):
    """Augmentation is limited to 90-degree rotations and flips.

    A free rotation would change the theta label and require re-deriving it,
    and a scale jitter would change log_scale -- both are the regression
    targets, so naive geometric augmentation corrupts the supervision. The
    dihedral group is safe because its effect on the labels is exact and known:
    a k*90 turn maps theta -> theta (the label is taken mod 90 by the Manhattan
    convention) and leaves scale untouched. Intensity jitter is safe for both
    heads and is the augmentation that matters here anyway, since noise is the
    axis the test set stresses.
    """

    def __init__(self, X, Y, train=True):
        self.X, self.Y, self.train = X, Y, train

    def __len__(self):
        return len(self.X)

    def __getitem__(self, i):
        x = self.X[i].astype(np.float32) / 255.0
        y = self.Y[i].copy()
        if self.train:
            k = np.random.randint(4)
            if k:
                x = np.rot90(x, k, (1, 2)).copy()
            if np.random.rand() < 0.5:
                x = x[:, :, ::-1].copy()
                y[0] = -y[0]          # a horizontal flip negates the rotation
            x = np.clip(x * np.float32(np.random.uniform(0.85, 1.15))
                        + np.float32(np.random.uniform(-0.08, 0.08)), 0, 1)
        return torch.from_numpy(x), torch.from_numpy(y)


@torch.no_grad()
def evaluate(model, loader, dev="cpu"):
    model.eval()
    T, S, A, Yt = [], [], [], []
    for x, y in loader:
        th, ls, amb = model(x.to(dev))
        T.append(th.cpu()); S.append(ls.cpu()); A.append(torch.sigmoid(amb).cpu()); Yt.append(y)
    T, S, A, Y = (torch.cat(v).numpy() for v in (T, S, A, Yt))
    dth = np.abs(T - Y[:, 0])
    dsc = np.abs(np.exp(S) - np.exp(Y[:, 1]))
    lab = Y[:, 2].astype(int)
    if lab.min() != lab.max():
        o = np.argsort(-A)
        r = np.empty_like(o); r[o] = np.arange(len(o))
        npos, nneg = lab.sum(), (1 - lab).sum()
        auc = float((r[lab == 0].sum() - nneg * (nneg - 1) / 2) / (npos * nneg))
    else:
        auc = float("nan")
    return dict(theta_mae=float(dth.mean()), theta_p90=float(np.percentile(dth, 90)),
                scale_mae=float(dsc.mean()), scale_p90=float(np.percentile(dsc, 90)),
                amb_auc=auc)


def verifier_window(scale_hat, mae, k=3.0, step=0.002):
    """Sweep grid for localizer.sweep_scale, centred on the net's prediction.

    Width is k * (measured MAE), so it is derived from the net's actual
    validation error rather than guessed. The full classical sweep is 41
    correlations over [0.87, 1.145]; this returns far fewer. If the best peak in
    the window is poor, the CALLER must fall back to the full sweep -- that
    fallback is what makes the speedup free of accuracy risk.
    """
    half = max(step, k * mae)
    return np.arange(scale_hat - half, scale_hat + half + 1e-9, step)
