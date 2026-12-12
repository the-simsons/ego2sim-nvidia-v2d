import numpy as np
from scipy.spatial.transform import Rotation as Rot

from e2s.geometry import resting, runs, turning_still


def poses(angles_deg, jitter_m=0.0, seed=0):
    rng = np.random.default_rng(seed)
    W = np.tile(np.eye(4), (len(angles_deg), 1, 1))
    W[:, :3, :3] = Rot.from_euler("z", angles_deg, degrees=True).as_matrix()
    W[:, :3, 3] = rng.normal(0, jitter_m, (len(angles_deg), 3))
    return W


def test_leaning_hand_keeps_rest_and_handling_ends_it():
    ang = np.r_[np.zeros(40), np.linspace(0, 90, 20), np.full(40, 90.0)]   # rests, is turned, rests again
    W = poses(ang, jitter_m=0.02)                                           # centimetre camera jitter
    contact = np.ones(len(ang), bool)                                       # a hand touches it all the time
    st = runs(resting(contact, W), 8)
    assert len(st) == 2 and st[0][1] <= 42 and st[1][0] >= 57


def test_untracked_frames_are_not_still():
    W = poses(np.zeros(30))
    W[10:15] = np.nan
    assert not turning_still(W)[10:20].any() and turning_still(W)[25 - 5]


def test_low_poly_lid_supports_a_small_object():
    import importlib.util, pathlib
    spec = importlib.util.spec_from_file_location("settle_resting", pathlib.Path(__file__).parents[1] / "tools" / "settle_resting.py")
    sr = importlib.util.module_from_spec(spec); spec.loader.exec_module(sr)
    n, c0, e1, e2 = np.array([0.0, 0, 1]), np.zeros(3), np.array([1.0, 0, 0]), np.array([0.0, 1, 0])
    # a 22 cm box lid at 13.6 cm made of two triangles: no face centre lies under a 5 cm block near the lid's middle
    Vs = np.array([[-0.11, -0.11, 0.136], [0.11, -0.11, 0.136], [0.11, 0.11, 0.136], [-0.11, 0.11, 0.136]])
    Fs = np.array([[0, 1, 2], [0, 2, 3]])
    cube = np.array([[x, y, z] for x in (-0.025, 0.025) for y in (-0.025, 0.025) for z in (0.0, 0.05)])
    hs = sr.support_heights(np.eye(4), cube, [(np.eye(4), Vs, Fs)], n, c0, e1, e2)
    assert np.isclose(hs.max(), 0.136)
    # off the lid: only the table
    M = np.eye(4); M[:3, 3] = [0.3, 0.0, 0.0]
    assert sr.support_heights(M, cube, [(np.eye(4), Vs, Fs)], n, c0, e1, e2).max() == 0.0
