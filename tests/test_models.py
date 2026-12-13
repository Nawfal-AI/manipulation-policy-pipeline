import torch

from models import ACTION_DIM, OBS_DIM, BCPolicy, DiffusionPolicy


def test_bc_shapes_and_act():
    m = BCPolicy()
    x = torch.randn(5, OBS_DIM)
    assert m(x).shape == (5, ACTION_DIM)
    assert m.act(x).shape == (5, ACTION_DIM)


def test_diffusion_loss_is_finite_scalar_and_trains():
    torch.manual_seed(0)
    m = DiffusionPolicy(num_timesteps=10)
    obs, act = torch.randn(64, OBS_DIM), torch.randn(64, ACTION_DIM) * 0.05
    opt = torch.optim.Adam(m.parameters(), 1e-2)
    first = m.training_loss(obs, act)
    assert first.ndim == 0 and torch.isfinite(first)
    for _ in range(30):
        opt.zero_grad()
        m.training_loss(obs, act).backward()
        opt.step()
    assert m.training_loss(obs, act) < first


def test_diffusion_sampling_shape():
    m = DiffusionPolicy(num_timesteps=5)
    assert m.act(torch.randn(3, OBS_DIM)).shape == (3, ACTION_DIM)
