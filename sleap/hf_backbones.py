PREFIX = "timm-backbone:"
_INSTALLED = False


def is_timm_id(model_name) -> bool:
    return str(model_name).startswith(PREFIX)


def install() -> None:
    global _INSTALLED
    if _INSTALLED:
        return
    try:
        from transformers import AutoBackbone, AutoConfig, TimmBackbone, TimmBackboneConfig
    except ImportError:
        return

    config_from_pretrained = AutoConfig.from_pretrained
    backbone_from_pretrained = AutoBackbone.from_pretrained

    def timm_config(model_name: str):
        import timm

        timm_name = model_name[len(PREFIX) :]
        n_stages = len(timm.create_model(timm_name, pretrained=False, features_only=True).feature_info)
        config = TimmBackboneConfig(backbone=timm_name, out_indices=tuple(range(n_stages)), use_pretrained_backbone=False)
        config.stage_names = [f"stage{i}" for i in range(n_stages)]
        return config

    def patched_config(model_name, *args, **kwargs):
        if is_timm_id(model_name):
            return timm_config(str(model_name))
        return config_from_pretrained(model_name, *args, **kwargs)

    def patched_backbone(model_name, *args, **kwargs):
        if not is_timm_id(model_name):
            return backbone_from_pretrained(model_name, *args, **kwargs)
        kwargs.pop("revision", None)
        kwargs.pop("dtype", None)
        out_indices = tuple(kwargs.pop("out_indices", timm_config(str(model_name)).out_indices))
        return TimmBackbone.from_pretrained(str(model_name)[len(PREFIX) :], out_indices=out_indices, **kwargs).float()

    AutoConfig.from_pretrained = staticmethod(patched_config)
    AutoBackbone.from_pretrained = staticmethod(patched_backbone)
    _INSTALLED = True
