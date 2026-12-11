"""transformers 5.x pins of the standalone rice runtime (tools/rice_capstone.py): what 4.57.6 ran is kept.

CPU only, no weights: the DETR is built from the repository's committed config.json, and ``.cuda()`` is a
no-op. tests/test_transformers5_parity_pins.py covers the package's own copy of the same pins.
"""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import rice_capstone as run  # noqa: E402

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

SNAPSHOT = ROOT / "weights" / "detr-resnet-50"
LOAD_ONLY = ("ignore_mismatched_sizes", "local_files_only", "trust_remote_code", "use_safetensors")


@pytest.fixture
def rice_detr(monkeypatch):
    """detr_model() on the committed config: the same load keywords, no model.safetensors, no GPU."""
    seen = []

    def from_pretrained(cls, location, **kwargs):
        seen.append(dict(kwargs))
        for key in LOAD_ONLY:
            kwargs.pop(key, None)
        return cls(transformers.DetrConfig.from_pretrained(location, **kwargs))

    monkeypatch.setattr(transformers.DetrForObjectDetection, "from_pretrained", classmethod(from_pretrained))
    monkeypatch.setattr(run, "torch_runtime", lambda: torch)
    monkeypatch.setattr(run, "stage_model", lambda root, key: SNAPSHOT)
    monkeypatch.setattr(torch.nn.Module, "cuda", lambda self: self)
    torch.manual_seed(0)
    model, processor = run.detr_model(None)
    return model, processor, seen


def test_detr_loads_the_pil_processor_and_the_457_attention(rice_detr):
    model, processor, (kwargs,) = rice_detr
    if run.transformers_5():
        assert type(processor).__name__ == "DetrImageProcessorPil"
        assert model.config._attn_implementation == run.DETR_ATTENTION
        assert "use_pretrained_backbone" not in kwargs
    else:
        assert type(processor).__name__ == "DetrImageProcessor"
        assert model.config._attn_implementation == "eager"
        assert kwargs["use_pretrained_backbone"] is False


def test_training_draws_one_number_per_encoder_and_decoder_layer(rice_detr):
    model, _, _ = rice_detr
    for module in model.modules():
        for attr in ("dropout", "activation_dropout", "attention_dropout"):
            if isinstance(getattr(module, attr, None), float):
                setattr(module, attr, 0.0)
    model.train()
    torch.manual_seed(0)
    with torch.no_grad():
        model(pixel_values=torch.zeros(1, 3, 64, 64), pixel_mask=torch.ones(1, 64, 64, dtype=torch.long))
    after = torch.get_rng_state()
    torch.manual_seed(0)
    for _ in range(model.config.encoder_layers + model.config.decoder_layers):
        torch.rand([])
    assert torch.equal(after, torch.get_rng_state())


@pytest.mark.skipif(not run.transformers_5(), reason="4.x runs its own eager attention")
def test_a_mixed_size_batch_keeps_its_padding_mask(rice_detr):
    # The T4 recipe trains with batches of two photographs, usually of different sizes. 5.x drops the padding
    # mask of an attention name that AttentionMaskInterface does not know.
    model, _, _ = rice_detr
    gen = torch.Generator().manual_seed(0)
    pixel_values = torch.randn(2, 3, 96, 128, generator=gen)
    pixel_mask = torch.ones(2, 96, 128, dtype=torch.long)
    pixel_mask[1, :, 64:] = 0
    pixel_values[1, :, :, 64:] = 0
    with torch.no_grad():
        registered = model(pixel_values=pixel_values, pixel_mask=pixel_mask).logits
        model.set_attn_implementation("eager")
        eager = model(pixel_values=pixel_values, pixel_mask=pixel_mask).logits
    assert torch.allclose(registered, eager, atol=1e-4, rtol=0)


def test_the_457_attention_scales_the_query_before_the_score_product():
    # 4.57.6: bmm(q * scaling, k^T); 5.x's own eager attention: matmul(q, k^T) * scaling, which rounds differently.
    gen = torch.Generator().manual_seed(0)
    q, k, v = (torch.randn(2, 8, 30, 32, generator=gen) for _ in range(3))
    scaling = 32**-0.5
    out, weights = run._eager_457_attention(torch.nn.Module().eval(), q, k, v, None, scaling=scaling)
    ref = torch.bmm((q * scaling).reshape(16, 30, 32), k.reshape(16, 30, 32).transpose(1, 2)).softmax(dim=-1)
    ref_out = torch.bmm(ref, v.reshape(16, 30, 32)).view(2, 8, 30, 32).transpose(1, 2)
    assert torch.equal(weights, ref.view(2, 8, 30, 30))
    assert torch.equal(out, ref_out)


def test_pil_processor_asks_for_and_checks_the_pil_backend():
    """SigLIP 2 loads through AutoProcessor, so its image processor sits one level down."""

    class SiglipImageProcessorPil:
        pass

    class SiglipImageProcessor:
        pass

    class Auto:
        served = SiglipImageProcessorPil
        calls: list[dict] = []

        @classmethod
        def from_pretrained(cls, folder, **kwargs):
            cls.calls.append(kwargs)
            loaded = cls()
            loaded.image_processor = cls.served()
            return loaded

    run.pil_processor(Auto, "folder")
    assert Auto.calls[-1].get("backend") == ("pil" if run.transformers_5() else None)
    assert Auto.calls[-1]["trust_remote_code"] is False and Auto.calls[-1]["local_files_only"] is True
    if run.transformers_5():
        Auto.served = SiglipImageProcessor
        with pytest.raises(RuntimeError, match="PIL image processor"):
            run.pil_processor(Auto, "folder")
