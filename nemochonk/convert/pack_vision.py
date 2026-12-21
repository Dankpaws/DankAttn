#!/usr/bin/env python3
"""Write or replace the standalone Pixtral overlay, optionally in an existing text pack."""
import json

if __package__:
    from . import pack_nemochonk as base
else:
    import pack_nemochonk as base


def vision():
    yield "vit.patch_conv", "vision_encoder.patch_conv.weight", 16
    yield "vit.ln_pre", "vision_encoder.ln_pre.weight", 16
    for i in range(30):
        out, src = f"vit.l{i:02d}.", f"vision_encoder.transformer.layers.{i}."
        for name, key in (("attn_norm", "attention_norm"), ("ffn_norm", "ffn_norm")):
            yield out + name, src + key + ".weight", 16
        for w in ("wq", "wk", "wv", "wo"):
            yield out + w, src + "attention." + w + ".weight", 16
        for w in ("w1", "w3", "w2"):
            yield out + w, src + "feed_forward." + w + ".weight", 16
    yield "vit.pre_proj_norm", "pre_mm_projector_norm.weight", 16
    yield "vit.merging_layer", "patch_merger.merging_layer.weight", 16
    for w in ("w_in", "w_out"):
        yield "vit." + w, "vision_language_adapter." + w + ".weight", 16


def pack_vision(source, out, manifest=None, *, allow_cross_checkpoint_vision=False):
    with base.conversion(out, validate) as stage:
        updated = write_vision(source, out, stage, manifest, allow_cross_checkpoint_vision)
    if manifest is not None:
        manifest.update(updated)


def validate(stage):
    m = json.loads((stage / "manifest.json").read_text())
    if m["n_layers_packed"]:
        base.check_pack(stage)
    base.validate_overlays(stage, m)


def write_vision(source, out, stage, manifest, allow_cross_checkpoint_vision):
    path = out / "manifest.json"
    current = json.loads(path.read_text()) if path.exists() else None
    if manifest is not None and manifest != current:
        raise ValueError("supplied manifest differs from installed pack")
    fresh = base.new_manifest(source, 0)
    manifest = current if current is not None else fresh
    if manifest["engine"] != "nemochonk" or manifest["format_version"] != 1:
        raise ValueError("incompatible manifest")
    origin = fresh["provenance"]["source_sha256"]
    if (manifest["n_layers_packed"] and origin != manifest["provenance"]["source_sha256"]
            and not allow_cross_checkpoint_vision):
        raise ValueError("vision checkpoint differs from trunk, use --allow-cross-checkpoint-vision")
    manifest["provenance"]["vision_source_sha256"] = origin
    base.emit(source, stage, manifest, vision(), "vision")
    base.validate_projector(manifest)
    base.save(stage, manifest)
    return manifest


if __name__ == "__main__":
    args = base.parser().parse_args()
    pack_vision(base.Source(args.src), args.out, allow_cross_checkpoint_vision=args.allow_cross_checkpoint_vision)
