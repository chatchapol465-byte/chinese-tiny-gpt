import numpy as np
import pytest
import torch

from tinygpt.model import GPT, GPTConfig
from tinygpt.train import get_batch, lr_at

CFG = GPTConfig(vocab_size=50, block_size=16, n_layer=2, n_head=2, n_embd=32, dropout=0.0)


def test_forward_shapes_and_initial_loss():
    torch.manual_seed(0)
    model = GPT(CFG)
    x = torch.randint(0, CFG.vocab_size, (3, CFG.block_size))
    logits, loss = model(x, x)
    assert logits.shape == (3, CFG.block_size, CFG.vocab_size)
    # An untrained model should be about as unsure as a uniform guess: ln(50) ~ 3.9.
    assert abs(loss.item() - np.log(CFG.vocab_size)) < 0.5


def test_causal_future_tokens_do_not_change_the_past():
    torch.manual_seed(0)
    model = GPT(CFG).eval()
    x = torch.randint(0, CFG.vocab_size, (1, 10))
    y = x.clone()
    y[0, 7:] = (y[0, 7:] + 1) % CFG.vocab_size  # change only the last 3 tokens
    a, _ = model(x)
    b, _ = model(y)
    assert torch.allclose(a[0, :7], b[0, :7], atol=1e-5)


def test_rejects_too_long_input():
    with pytest.raises(ValueError):
        GPT(CFG)(torch.zeros(1, CFG.block_size + 1, dtype=torch.long))


def test_weight_tying():
    model = GPT(CFG)
    assert model.head.weight.data_ptr() == model.tok_emb.weight.data_ptr()


def test_can_overfit_one_batch():
    torch.manual_seed(0)
    model = GPT(CFG)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    x = torch.randint(0, CFG.vocab_size, (4, CFG.block_size))
    y = torch.roll(x, -1, dims=1)
    for _ in range(150):
        _, loss = model(x, y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert loss.item() < 0.5


def test_generate_length_and_eos_stop():
    torch.manual_seed(0)
    model = GPT(CFG).eval()
    start = torch.zeros(1, 1, dtype=torch.long)
    out = model.generate(start, 20, top_k=5)
    assert out.shape == (1, 21)
    # Longer than block_size still works: it crops the context.
    assert model.generate(start, CFG.block_size + 5).shape[1] == CFG.block_size + 6
    # If the only possible token is EOS, it stops after one step.
    out = model.generate(start, 20, top_k=1, eos_id=int(model(start)[0][0, -1].argmax()))
    assert out.shape[1] == 2


def test_get_batch_targets_are_shifted_inputs():
    data = np.arange(1000, dtype=np.uint16)
    x, y = get_batch(data, 4, 8, "cpu")
    assert x.shape == y.shape == (4, 8)
    assert torch.equal(x[:, 1:], y[:, :-1])


def test_lr_schedule():
    assert lr_at(0, 1.0, 0.1, 10, 100) == pytest.approx(0.1)
    assert lr_at(9, 1.0, 0.1, 10, 100) == pytest.approx(1.0)
    assert lr_at(100, 1.0, 0.1, 10, 100) == pytest.approx(0.1)
    assert lr_at(55, 1.0, 0.1, 10, 100) == pytest.approx(0.55)
