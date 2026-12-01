"""Virtual C-beta construction from backbone N, CA, C (coordinates in Angstrom).

Two modes, chosen by CFG.cb_mode (or the ``mode`` argument):

* ``"legacy"``: bug-compatible with the original repo code. The fitted constants
  (0.5507, 0.5354, -0.5691) are divided by 100, which puts "CB" about 0.015 A from CA,
  so the CB distance channels nearly duplicate the CA channels. Every checkpoint trained
  with this pipeline (Training/train.py / model/data_loader.py) saw this input, so keep this
  mode when evaluating or fine-tuning those checkpoints.
* ``"ideal"``: the correct ideal C-beta (trRosetta / AlphaFold2 formula, 1.53 A from CA).
  Use it for new training runs.

The /100 is not a unit conversion: the cross-product term scales with length squared,
so no single factor converts the constants between nm and Angstrom.
"""
import torch

CB_MODES = ("legacy", "ideal")

_LEGACY_COEF = (0.5507, 0.5354, -0.5691)
_LEGACY_SCALE = 100.0


def c_beta(N, CA, C, mode=None):
    """Virtual C-beta for each residue.

    Args:
        N, CA, C (tensor): backbone atoms, shape [..., 3], in Angstrom.
        mode (str, optional): "legacy" or "ideal". Defaults to CFG.cb_mode.

    Returns:
        tensor [..., 3]: C-beta coordinates, same dtype and device as CA.
    """
    if mode is None:
        from model.model_cfg import CFG
        mode = CFG.cb_mode
    if mode == "legacy":
        CAmN = N - CA
        CAmC = C - CA
        ANxAC = torch.cross(CAmN, CAmC, dim=-1)
        c1, c2, c3 = (v / _LEGACY_SCALE for v in _LEGACY_COEF)
        return CA - (c1 * CAmN + c2 * CAmC + c3 * ANxAC)
    if mode == "ideal":
        b = CA - N
        c = C - CA
        a = torch.cross(b, c, dim=-1)
        return -0.58273431 * a + 0.56802827 * b - 0.54067466 * c + CA
    raise ValueError(f"cb_mode must be one of {CB_MODES}, got {mode!r}")


def add_cb(crd_coords, mode=None):
    """Append the virtual C-beta as a 4th atom.

    Args:
        crd_coords (tensor): [n_residues, 3, 3] backbone N, CA, C, in Angstrom.
        mode (str, optional): "legacy" or "ideal". Defaults to CFG.cb_mode.

    Returns:
        tensor [n_residues, 4, 3]: N, CA, C, CB.
    """
    N, CA, C = crd_coords[:, 0], crd_coords[:, 1], crd_coords[:, 2]
    CB = c_beta(N, CA, C, mode)
    return torch.cat((crd_coords, CB.unsqueeze(1)), dim=1)
