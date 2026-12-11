"""transformers 5.x parity pins: every load runs eager attention and the PIL image processor, as 4.57.6 did.

No network and no weights: the snapshot is the repository's committed config.json and
preprocessor_config.json, and the model load builds the architecture from that config instead of
reading model.safetensors.
"""

import hashlib
import json
import shutil

import pytest

from detr_detection_pipeline import pipeline as pipeline_module
from detr_detection_pipeline.pipeline import (
    DEFAULT_WEIGHTS_DIR,
    MANIFEST_NAME,
    MODEL_ID,
    DetrDetectionPipeline,
    load_image_processor,
)

pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

CONFIG_FILES = ("config.json", "preprocessor_config.json")
TRANSFORMERS_5 = int(transformers.__version__.split(".", 1)[0]) >= 5
LOAD_ONLY_KWARGS = ("ignore_mismatched_sizes", "trust_remote_code", "local_files_only")


@pytest.fixture
def config_snapshot(tmp_path, pinned):
    """A pinned, digest-verified snapshot of the committed config files only."""
    files = []
    for name in CONFIG_FILES:
        shutil.copyfile(DEFAULT_WEIGHTS_DIR / name, tmp_path / name)
        data = (tmp_path / name).read_bytes()
        files.append({"path": name, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()})
    manifest = {"modelId": MODEL_ID, "revision": pinned, "files": files}
    (tmp_path / MANIFEST_NAME).write_text(json.dumps(manifest), encoding="utf-8")
    return tmp_path


@pytest.fixture
def model_from_config(monkeypatch):
    """Replace the checkpoint read with a build from config: the same kwargs, no model.safetensors."""
    from transformers import DetrConfig, DetrForObjectDetection

    seen = []

    def from_pretrained(cls, location, **kwargs):
        seen.append(dict(kwargs))
        for key in LOAD_ONLY_KWARGS:
            kwargs.pop(key, None)
        return cls(DetrConfig.from_pretrained(location, **kwargs))

    monkeypatch.setattr(DetrForObjectDetection, "from_pretrained", classmethod(from_pretrained))
    return seen


@pytest.mark.parametrize("class_names", [None, ["sign", "light"]], ids=["coco-head", "re-headed"])
def test_every_model_load_runs_eager_attention(config_snapshot, model_from_config, class_names):
    pipe = DetrDetectionPipeline.from_pretrained(
        device="cpu", weights_dir=config_snapshot, class_names=class_names
    )
    # 5.x: the registered eager attention in 4.57.6's arithmetic order (scale the query, then bmm).
    expected = pipeline_module.EAGER_457_ATTENTION if TRANSFORMERS_5 else "eager"
    assert pipe.model.config._attn_implementation == expected
    assert [kw.get("attn_implementation") for kw in model_from_config] == [expected]


def test_the_loaded_image_processor_is_the_pil_backend(config_snapshot, model_from_config):
    pipe = DetrDetectionPipeline.from_pretrained(device="cpu", weights_dir=config_snapshot)
    expected = "DetrImageProcessorPil" if TRANSFORMERS_5 else "DetrImageProcessor"
    assert type(pipe.processor).__name__ == expected


@pytest.mark.skipif(not TRANSFORMERS_5, reason="transformers 4.x has only the PIL image processor")
def test_load_image_processor_refuses_a_non_pil_backend(monkeypatch):
    from transformers import AutoImageProcessor, DetrImageProcessor

    monkeypatch.setattr(
        AutoImageProcessor,
        "from_pretrained",
        classmethod(lambda cls, location, **kwargs: DetrImageProcessor()),
    )
    with pytest.raises(RuntimeError, match="DetrImageProcessorPil"):
        load_image_processor(DEFAULT_WEIGHTS_DIR, local_files_only=True)


def test_pins_are_module_constants():
    assert pipeline_module.MODEL_ATTN_IMPLEMENTATION == "eager"


@pytest.mark.parametrize("class_names", [None, ["sign", "light"]], ids=["coco-head", "re-headed"])
def test_use_pretrained_backbone_is_passed_only_on_transformers_4(
    config_snapshot, model_from_config, class_names
):
    # transformers 5.x raises TypeError on this keyword at the real checkpoint load (the config-only build
    # used here accepts any keyword, so the check is on the kwargs the pipeline passes).
    DetrDetectionPipeline.from_pretrained(
        device="cpu", weights_dir=config_snapshot, class_names=class_names
    )
    (kwargs,) = model_from_config
    if TRANSFORMERS_5:
        assert "use_pretrained_backbone" not in kwargs
    else:
        assert kwargs["use_pretrained_backbone"] is False



def _zero_dropout(model):
    for module in model.modules():
        for attr in ("dropout", "activation_dropout", "attention_dropout"):
            if isinstance(getattr(module, attr, None), float):
                setattr(module, attr, 0.0)


@pytest.mark.parametrize("training", [True, False], ids=["train", "eval"])
def test_a_forward_draws_from_the_default_generator_as_4_57_6_did(
    config_snapshot, model_from_config, training
):
    # 4.57.6 drew one torch.rand([]) per encoder layer and per decoder layer in train mode (LayerDrop, rate
    # 0.0) and none in eval mode; 5.x dropped both. With dropout at 0 nothing else draws, so the
    # generator state after one forward must equal the state after exactly those draws.
    import torch

    pipe = DetrDetectionPipeline.from_pretrained(
        device="cpu", weights_dir=config_snapshot, class_names=["sign", "light"]
    )
    model = pipe.model
    _zero_dropout(model)
    model.train(training)
    pixel_values = torch.zeros(1, 3, 64, 64)
    torch.manual_seed(0)
    with torch.no_grad():
        model(pixel_values=pixel_values, pixel_mask=torch.ones(1, 64, 64, dtype=torch.long))
    after_forward = torch.get_rng_state()
    torch.manual_seed(0)
    if training:
        for _ in range(model.config.encoder_layers + model.config.decoder_layers):
            torch.rand([])
    assert torch.equal(after_forward, torch.get_rng_state())


@pytest.mark.skipif(not TRANSFORMERS_5, reason="4.x runs its own eager attention")
@pytest.mark.parametrize("training", [False, True], ids=["eval", "train"])
def test_the_registered_attention_is_4_57_6_order_eager(training):
    # 4.57.6: bmm(q * scaling, k^T), mask, softmax, dropout, bmm(probs, v).
    # 5.x eager: matmul(q, k^T) * scaling.
    import torch
    from transformers import AttentionInterface

    name = pipeline_module.model_attn_implementation()
    attention = AttentionInterface()[name]
    module = torch.nn.Module().train(training)
    gen = torch.Generator().manual_seed(0)
    q, k, v = (torch.randn(2, 8, 30, 32, generator=gen) for _ in range(3))
    mask = torch.zeros(2, 1, 30, 30)
    mask[..., -3:] = torch.finfo(torch.float32).min
    scaling = 32**-0.5
    torch.manual_seed(1)
    out, weights = attention(module, q, k, v, mask, scaling=scaling, dropout=0.1)
    torch.manual_seed(1)
    ref = torch.bmm((q * scaling).reshape(16, 30, 32), k.reshape(16, 30, 32).transpose(1, 2))
    ref = torch.nn.functional.softmax(ref.view(2, 8, 30, 30) + mask, dim=-1)
    ref = torch.nn.functional.dropout(ref, p=0.1, training=training)
    ref_out = torch.bmm(ref.reshape(16, 30, 30), v.reshape(16, 30, 32)).view(2, 8, 30, 32).transpose(1, 2)
    assert torch.equal(weights, ref)
    assert torch.equal(out, ref_out)
    assert out.shape == (2, 30, 8, 32)


@pytest.mark.skipif(not TRANSFORMERS_5, reason="4.x applies the padding mask in its own eager attention")
def test_the_registered_attention_builds_the_padding_mask_eager_builds():
    # 5.x builds the attention mask only for names registered in AttentionMaskInterface; for any other name
    # create_bidirectional_mask returns None and padded keys get attention.
    import torch
    from transformers import DetrConfig
    from transformers.masking_utils import create_bidirectional_mask

    name = pipeline_module.model_attn_implementation()
    embeds = torch.zeros(2, 6, 4)
    padding = torch.tensor([[1, 1, 1, 1, 1, 1], [1, 1, 1, 1, 0, 0]])
    masks = {}
    for implementation in ("eager", name):
        config = DetrConfig()
        config._attn_implementation = implementation
        masks[implementation] = create_bidirectional_mask(
            config=config, inputs_embeds=embeds, attention_mask=padding
        )
    assert masks[name] is not None
    assert torch.equal(masks[name], masks["eager"])
    assert bool((masks[name][1, 0, :, 4:] < -1e30).all())
    assert bool((masks[name][0] == 0).all())


@pytest.mark.skipif(not TRANSFORMERS_5, reason="4.x runs its own eager attention")
def test_a_padded_batch_matches_stock_eager(config_snapshot, model_from_config):
    # Two images of different aspect ratios share one padded batch; the registered attention must mask the
    # padding as 5.x "eager" does (the two differ only in rounding, 4.57.6 order vs 5.x order).
    import torch

    pipe = DetrDetectionPipeline.from_pretrained(
        device="cpu", weights_dir=config_snapshot, class_names=["sign", "light"]
    )
    model = pipe.model.eval()
    assert model.config._attn_implementation == pipeline_module.EAGER_457_ATTENTION
    gen = torch.Generator().manual_seed(0)
    pixel_values = torch.randn(2, 3, 96, 128, generator=gen)
    pixel_mask = torch.ones(2, 96, 128, dtype=torch.long)
    pixel_mask[1, :, 64:] = 0
    pixel_values[1, :, :, 64:] = 0
    with torch.no_grad():
        registered = model(pixel_values=pixel_values, pixel_mask=pixel_mask).logits
        model.set_attn_implementation("eager")
        assert model.config._attn_implementation == "eager"
        eager = model(pixel_values=pixel_values, pixel_mask=pixel_mask).logits
    assert torch.allclose(registered, eager, atol=1e-4, rtol=0), (registered - eager).abs().max().item()
