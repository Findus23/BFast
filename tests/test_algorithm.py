import os
import pytest
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import BFast
from BFast.core.utils import shard_3D_array
from shared_test_setup import shared_test_setup

use_gpu=os.environ.get('USE_GPU',"false")=="true"
if not use_gpu:
    shared_test_setup()
    
dim = 3
res = 64
boxsize = 1000.
mas_order = 2
multipole_axis = 0
field = jax.random.normal(jax.random.PRNGKey(2),(res,)*dim, dtype=jnp.float32).astype(jnp.float64 if jax.config.jax_enable_x64 else jnp.float32) # jnp.float32 to make sure that the random field is the same in single and double precision modes
field_b = jax.random.normal(jax.random.PRNGKey(3),(res,)*dim, dtype=jnp.float32).astype(jnp.float64 if jax.config.jax_enable_x64 else jnp.float32)
bin_edges = jnp.arange(1,res//3+1)
B_info = BFast.get_triangles(bin_edges, open_triangles=True)

ref_triangles_onlyclosed = jnp.load(f"tests/reference_data/triangles_res{res}_onlyclosed.npz")
ref_triangles_openclosed = jnp.load(f"tests/reference_data/triangles_res{res}_openclosed.npz")
ref_Pk = jnp.load(f"tests/reference_data/Pk_dim{dim}_res{res}_mas{mas_order}_multipole{multipole_axis}.npz")
ref_Pk_cross = jnp.load(f"tests/reference_data/Pk_cross_dim{dim}_res{res}_mas{mas_order}_multipole{multipole_axis}.npz")
ref_Bk_norm = jnp.load(f"tests/reference_data/Bk_norm_PB_dim{dim}_res{res}_openclosed.npz")
ref_Bk_meas = jnp.load(f"tests/reference_data/Bk_measured_PB_dim{dim}_res{res}_mas{mas_order}_openclosed.npz")

@pytest.mark.parametrize("jit", [True, False])
@pytest.mark.parametrize("sharded", [True, False])
def test_Pk(jit, sharded):
    bin_edges = jnp.arange(1,res//2+1)
    result = BFast.Pk(field, boxsize, bin_edges, mas_order=mas_order, multipole_axis=multipole_axis, jit=jit, sharded=sharded)
    assert jnp.allclose(result['k'], ref_Pk['k'])
    assert jnp.allclose(result['norm'], ref_Pk['norm'])
    assert jnp.allclose(result['Pk0'], ref_Pk['Pk0'])
    assert jnp.allclose(result['Pk2'], ref_Pk['Pk2'])
    assert jnp.allclose(result['Pk4'], ref_Pk['Pk4'])

@pytest.mark.parametrize("jit", [True, False])
@pytest.mark.parametrize("sharded", [True, False])
def test_Pk_cross(jit, sharded):
    bin_edges = jnp.arange(1,res//2+1)
    result = BFast.Pk_cross(field, field_b, boxsize, bin_edges, mas_order=mas_order, multipole_axis=multipole_axis, jit=jit, sharded=sharded)
    assert jnp.allclose(result['Pxy0'], ref_Pk_cross['Pxy0'])
    assert jnp.allclose(result['r'], ref_Pk_cross['r'])

def _bruteforce_multipoles(a, b, r, L, axis, poles):
    '''Plane-parallel multipoles by direct summation over the FULL k grid, with no rfft
    and no half-grid doubling, so it shares no assumption with the implementation.'''
    import numpy as np
    from numpy.polynomial.legendre import Legendre
    kf = np.fft.fftfreq(r, 1/r)
    K = np.stack(np.meshgrid(kf, kf, kf, indexing='ij'), 0)
    kmag = np.sqrt((K**2).sum(0))
    mu = np.where(kmag > 0, K[axis]/np.where(kmag > 0, kmag, 1), 0.)
    A, B = np.fft.fftn(a)/r**1.5, np.fft.fftn(b)/r**1.5
    edges = np.arange(1, r//2 + 1, dtype=float); edges[-1] -= 1e-5
    counts, _ = np.histogram(kmag, edges)
    out = {}
    for l in poles:
        Z = A*np.conj(B)*Legendre.basis(l)(mu)
        # even multipoles live in the real part, odd ones in the imaginary part
        part = Z.real if l % 2 == 0 else Z.imag
        h, _ = np.histogram(kmag, edges, weights=(2*l+1)*part)
        out[l] = h/counts*(L/r)**3
    return out


ARBITRARY_POLES = (0, 1, 2, 3, 4, 5, 6)

def test_Pk_arbitrary_poles_matches_bruteforce():
    import numpy as np
    r, L, axis = 24, 1000., 2
    a = np.asarray(jax.random.normal(jax.random.PRNGKey(1), (r,)*3, dtype=jnp.float32), np.float64)
    ref = _bruteforce_multipoles(a, a, r, L, axis, ARBITRARY_POLES)
    got = BFast.Pk(jnp.asarray(a), L, jnp.arange(1, r//2+1), multipole_axis=axis, poles=ARBITRARY_POLES, jit=False)
    scale = max(np.abs(ref[l]).max() for l in ARBITRARY_POLES)
    for l in ARBITRARY_POLES:
        assert np.abs(np.asarray(got[f'Pk{l}']) - ref[l]).max()/scale < 1e-12


def test_Pk_cross_arbitrary_poles_matches_bruteforce():
    '''For two distinct tracers the odd multipoles are genuinely non-zero, so this exercises
    the imaginary-part branch that the auto spectrum cannot reach.'''
    import numpy as np
    r, L, axis = 24, 1000., 2
    a = np.asarray(jax.random.normal(jax.random.PRNGKey(1), (r,)*3, dtype=jnp.float32), np.float64)
    b = np.asarray(jax.random.normal(jax.random.PRNGKey(2), (r,)*3, dtype=jnp.float32), np.float64)
    ref = _bruteforce_multipoles(a, b, r, L, axis, ARBITRARY_POLES)
    got = BFast.Pk_cross(jnp.asarray(a), jnp.asarray(b), L, jnp.arange(1, r//2+1),
                         multipole_axis=axis, poles=ARBITRARY_POLES, jit=False)
    scale = max(np.abs(ref[l]).max() for l in ARBITRARY_POLES)
    for l in ARBITRARY_POLES:
        assert np.abs(np.asarray(got[f'Pxy{l}']) - ref[l]).max()/scale < 1e-12
    # the odd poles must actually carry signal, or the test above proves nothing
    assert max(np.abs(ref[l]).max() for l in (1, 3, 5))/scale > 0.01


@pytest.mark.parametrize("l", [1, 3, 5])
def test_Pk_odd_poles_vanish_for_auto_spectrum(l):
    '''|field_k|^2 is even under k -> -k and L_l is odd, so odd multipoles of a
    plane-parallel auto spectrum cancel exactly over the sphere.'''
    result = BFast.Pk(field, boxsize, jnp.arange(1, res//2+1), multipole_axis=0, poles=(0, l), jit=False)
    assert jnp.all(result[f'Pk{l}'] == 0.)


def test_Pk_default_poles_are_backwards_compatible():
    r = jnp.arange(1, res//2+1)
    default = BFast.Pk(field, boxsize, r, mas_order=mas_order, multipole_axis=multipole_axis, jit=False)
    assert sorted(k for k in default if k.startswith('Pk')) == ['Pk0', 'Pk2', 'Pk4']
    # and a monopole-only request must not emit the higher poles
    mono = BFast.Pk(field, boxsize, r, mas_order=mas_order, multipole_axis=multipole_axis, poles=(0,), jit=False)
    assert sorted(k for k in mono if k.startswith('Pk')) == ['Pk0']
    assert jnp.allclose(mono['Pk0'], default['Pk0'])


@pytest.mark.parametrize("kwargs", [{}, {"open_triangles": False}, {"equilateral": True}])
def test_Bk_honours_triangle_selection(kwargs):
    '''The high-level Bk must forward open_triangles and equilateral to get_triangles
    rather than hardcoding a selection.'''
    result = BFast.Bk(field, boxsize, bin_edges, mas_order=mas_order, **kwargs)
    expected = BFast.get_triangles(bin_edges, **kwargs)['triangle_centers'].shape[0]
    assert result['Bk'].shape[0] == expected
    assert result['triangle_centers'].shape[0] == expected


def test_Bk_matches_manual_normalization():
    '''Bk is documented as equivalent to calling bispectrum twice and dividing, so it
    should agree exactly with that recipe.'''
    info = BFast.get_triangles(bin_edges, open_triangles=True)
    norm = BFast.bispectrum.jit(field, boxsize, **info, mas_order=mas_order, fast=True,
                                only_B=False, compute_norm=True, sharding=None)
    meas = BFast.bispectrum.jit(field, boxsize, **info, mas_order=mas_order, fast=True,
                                only_B=False, compute_norm=False, sharding=None)
    result = BFast.Bk(field, boxsize, bin_edges, mas_order=mas_order)
    assert jnp.array_equal(result['Bk'], meas['Bk']/norm['Bk'])
    assert jnp.array_equal(result['Pk'], meas['Pk']/norm['Pk'])
    assert jnp.all(jnp.isfinite(result['Bk']))


@pytest.mark.parametrize("jit,sharded", [(False, False), (True, True)])
def test_Bk_jit_and_sharding_agree(jit, sharded):
    ref = BFast.Bk(field, boxsize, bin_edges, mas_order=mas_order, jit=True, sharded=False)
    got = BFast.Bk(field, boxsize, bin_edges, mas_order=mas_order, jit=jit, sharded=sharded)
    assert jnp.abs(got['Bk'] - ref['Bk']).max()/jnp.abs(ref['Bk']).max() < 1e-12


def test_Bk_triangles_onlyclosed():
    B_info = BFast.get_triangles(bin_edges, open_triangles=False)
    assert jnp.allclose(B_info['triangle_centers'], ref_triangles_onlyclosed['triangle_centers'])
    assert jnp.allclose(B_info['triangle_indices'], ref_triangles_onlyclosed['triangle_indices'])

def test_Bk_triangles_openclosed():
    B_info = BFast.get_triangles(bin_edges, open_triangles=True)
    assert jnp.allclose(B_info['triangle_centers'], ref_triangles_openclosed['triangle_centers'])
    assert jnp.allclose(B_info['triangle_indices'], ref_triangles_openclosed['triangle_indices'])

@pytest.mark.parametrize("jit", [True, False])
@pytest.mark.parametrize("sharded", [True, False])
@pytest.mark.parametrize("fast", [True, False])
def test_Bk_norm(jit, fast, sharded):
    if sharded:
        field2 = shard_3D_array(field)
        sharding = field2.sharding
    else:
        field2 = field
        sharding = None

    if jit:
        result_norm = BFast.bispectrum.jit(field2, boxsize, **B_info, mas_order=mas_order, fast=fast, only_B=False, compute_norm=True, sharding=sharding)
    else:
        result_norm = BFast.bispectrum(field2, boxsize, **B_info, mas_order=mas_order, fast=fast, only_B=False, compute_norm=True, sharding=sharding)
    assert jnp.allclose(result_norm['Pk'], ref_Bk_norm['Pk'])
    assert jnp.allclose(result_norm['Bk'], ref_Bk_norm['Bk'],rtol=2e-4)

@pytest.mark.parametrize("jit", [True, False])
@pytest.mark.parametrize("sharded", [True, False])
@pytest.mark.parametrize("fast", [True, False])
def test_Bk_meas(jit, fast, sharded):
    if sharded:
        field2 = shard_3D_array(field)
        sharding = field2.sharding
    else:
        field2 = field
        sharding = None

    if jit:
        result_meas = BFast.bispectrum.jit(field2, boxsize, **B_info, mas_order=mas_order, fast=fast, only_B=False, compute_norm=False, sharding=sharding)
    else:
        result_meas = BFast.bispectrum(field2, boxsize, **B_info, mas_order=mas_order, fast=fast, only_B=False, compute_norm=False, sharding=sharding)
    assert jnp.allclose(result_meas['Pk'], ref_Bk_meas['Pk'])
    assert jnp.allclose(result_meas['Bk'], ref_Bk_meas['Bk'],rtol=2e-4)
