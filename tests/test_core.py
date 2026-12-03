import struct
import zlib

import numpy as np
import pytest

from pico2.architectures.numpy_policy import NumpyGRUPolicy
from pico2.environments.corruption import MECHANISMS, Corruptor
from pico2.environments.expert import AUX_K, MapperExpert
from pico2.environments.gridworld import OBS_DIM, TEST0, TRAIN0, VAL0, GridWorld, make_env, split_seed
from pico2.formats import pico2fmt
from pico2.memory.belief_filter import VoteMap
from pico2.quantisation.quant import dequantise, pack_int4, quantise, unpack_int4


def rand_params(H=8, D=55, A=4, E=0, seed=0, aux=False):
    r = np.random.default_rng(seed)
    In = E or D
    p = {"w_ih": r.normal(0, .3, (3 * H, In)), "w_hh": r.normal(0, .3, (3 * H, H)), "b_ih": r.normal(0, .1, 3 * H),
         "b_hh": r.normal(0, .1, 3 * H), "head_w": r.normal(0, .3, (A, H)), "head_b": r.normal(0, .1, A)}
    if E:
        p["enc_w"], p["enc_b"] = r.normal(0, .3, (E, D)), r.normal(0, .1, E)
    if aux:
        for k, n in (("occ", 243), ("res", 81), ("vis", 81), ("fr", 5)):
            p[f"{k}_w"], p[f"{k}_b"] = r.normal(0, .3, (n, H)), r.normal(0, .1, n)
    return {k: v.astype(np.float32) for k, v in p.items()}


# ---------------- environment ----------------
def test_env_determinism_and_obs_shape():
    a, b = GridWorld(123, noise=0.05), GridWorld(123, noise=0.05)
    for t in range(20):
        oa, ob = a.obs(), b.obs()
        assert oa.shape == (OBS_DIM,) and np.array_equal(oa, ob)
        a.step(t % 4), b.step(t % 4)


def test_split_isolation():
    assert split_seed("train", 999_999) < VAL0 <= split_seed("val", 0) < split_seed("val", 999_999) < TEST0
    with pytest.raises(ValueError):
        split_seed("train", 1_000_000)
    assert TRAIN0 == 0


def test_tail_never_corrupted():
    env = GridWorld(5, noise=0.5)
    env.step(1)
    o, c = env.obs_pair()
    assert np.array_equal(o[50:], c[50:])
    for m in MECHANISMS:
        x = Corruptor(m, 0.3, 1)(c)
        assert np.array_equal(x[50:], c[50:])


def test_corruption_level_zero_is_identity():
    c = GridWorld(7).obs()
    for m in MECHANISMS:
        assert np.array_equal(Corruptor(m, 0.0, 3)(c), c)


def test_expert_solves_and_aux_shapes():
    env = make_env(TEST0 + 1)
    e = MapperExpert(span=47)
    while not env.done:
        e.observe(env.obs())
        occ, res, vis, fr = e.aux_targets()
        assert occ.shape == (AUX_K * AUX_K,) and set(np.unique(occ)) <= {0, 1, 2} and 0 <= fr <= 4
        a = e.act()
        e.commit(a)
        env.step(a)
    assert env.collected > 0


# ---------------- quantisation ----------------
def test_int4_pack_roundtrip():
    q = np.random.default_rng(0).integers(-8, 8, 101).astype(np.int8)
    assert np.array_equal(unpack_int4(pack_int4(q), 101), q)
    with pytest.raises(ValueError):
        pack_int4(np.array([8], np.int8))


def test_quantise_convention():
    w = np.random.default_rng(1).normal(0, 1, (6, 9)).astype(np.float32)
    w[2] = 0
    q, s = quantise(w, 4)
    assert q.min() >= -8 and q.max() <= 7 and s[2] == 1.0
    assert np.array_equal(s, s.astype(np.float16).astype(np.float32))
    err = np.abs(dequantise(q, s) - w).max(axis=1)
    assert np.all(err <= s / 2 + 1e-6)


def test_fake_quant_matches_export():
    torch = pytest.importorskip("torch")
    from pico2.architectures.torch_model import fake_quant
    w = np.random.default_rng(2).normal(0, 1, (12, 7)).astype(np.float32)
    for bits in (4, 8):
        q, s = quantise(w, bits)
        assert np.allclose(fake_quant(torch.from_numpy(w), bits).numpy(), dequantise(q, s), atol=0)


# ---------------- format ----------------
@pytest.mark.parametrize("bits,E,aux", [(4, 0, False), (8, 0, False), (None, 0, False), (4, 16, True)])
def test_format_roundtrip(bits, E, aux):
    p = rand_params(H=9, E=E, aux=aux)
    data = pico2fmt.write(p, bits, meta={"x": 1})
    hdr, meta, t = pico2fmt.read(data)
    assert hdr["hidden"] == 9 and meta == {"x": 1} and hdr["enc_dim"] == E
    back = pico2fmt.to_params(t)
    for k, v in p.items():
        if bits and k in pico2fmt.WEIGHTS:
            q, s = quantise(v, bits)
            assert np.array_equal(back[k], dequantise(q, s))
        else:
            assert np.array_equal(back[k], v)


def _recrc(b: bytearray) -> bytes:
    b[-4:] = struct.pack("<I", zlib.crc32(bytes(b[:-4])) & 0xFFFFFFFF)
    return bytes(b)


def malformed_variants():
    good = bytearray(pico2fmt.write(rand_params(), 4))
    v = {}
    v["truncated"] = bytes(good[:-10])
    b = bytearray(good); b[0] = ord("X"); v["magic"] = _recrc(b)
    b = bytearray(good); b[4] = 2; v["version"] = _recrc(b)
    b = bytearray(good); b[100] ^= 0xFF; v["crc"] = bytes(b)
    b = bytearray(good); b[16] = 9; v["arch"] = _recrc(b)
    b = bytearray(good); struct.pack_into("<H", b, 28, 40); v["n_tensors"] = _recrc(b)
    b = bytearray(good); struct.pack_into("<I", b, HEAD_ROWS := 64 + 4, 0xFFFFFFFF); v["rows_overflow"] = _recrc(b)
    b = bytearray(good); struct.pack_into("<I", b, 64 + 12, 0x7FFFFFF0); v["data_offset"] = _recrc(b)
    b = bytearray(good); struct.pack_into("<I", b, 64 + 16, 3); v["data_len"] = _recrc(b)
    b = bytearray(good); struct.pack_into("<H", b, 64, 99); v["tensor_id"] = _recrc(b)
    b = bytearray(good); struct.pack_into("<H", b, 64 + 32, 3); v["duplicate"] = _recrc(b)
    b = bytearray(good); struct.pack_into("<H", b, 24, 0); v["hidden_zero"] = _recrc(b)
    return v


@pytest.mark.parametrize("name", list(malformed_variants()))
def test_malformed_rejected_python(name):
    with pytest.raises(pico2fmt.Pico2FormatError):
        pico2fmt.read(malformed_variants()[name])


# ---------------- reference policy & filter ----------------
def test_votemap_clean_identity():
    """In a static clean world the gate never opens: filtered == raw for every step."""
    vm = VoteMap(16)
    for seed in range(VAL0, VAL0 + 15):
        env, e = make_env(seed), MapperExpert(span=47)
        vm.reset(1)
        while not env.done:
            o = env.obs()
            assert np.array_equal(vm.step(o[None])[0], o)
            e.observe(o); a = e.act(); e.commit(a); env.step(a)
        assert not vm.gate[0]


def test_votemap_state_bytes():
    assert VoteMap(16).state_bytes == 292


def test_policy_reset_and_state():
    pol = NumpyGRUPolicy(rand_params(H=6))
    pol.reset(2)
    x = np.zeros((2, 55), np.float32)
    a = pol.step(x)
    pol.reset(2)
    assert np.allclose(pol.step(x), a)
