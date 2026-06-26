from prism_checkpoint_utils import remap_legacy_prism_state_dict_keys


def test_remap_legacy_adaptive_fusion_keys():
    state = {
        "cross_modal_extractor.adaptive_fusion.attention.0.weight": 1,
        "cross_modal_extractor.adaptive_fusion.fusion_conv.0.weight": 2,
        "cross_modal_extractor.cross_modal_attn.q_linear.weight": 3,
        "mask_decoder.some_key": 4,
    }

    remapped = remap_legacy_prism_state_dict_keys(state)

    assert (
        "cross_modal_extractor.fusion.attention.0.weight" in remapped
    )
    assert (
        "cross_modal_extractor.fusion.fusion_conv.0.weight" in remapped
    )
    assert (
        "cross_modal_extractor.adaptive_fusion.attention.0.weight"
        not in remapped
    )
    assert remapped["cross_modal_extractor.cross_modal_attn.q_linear.weight"] == 3
    assert remapped["mask_decoder.some_key"] == 4
