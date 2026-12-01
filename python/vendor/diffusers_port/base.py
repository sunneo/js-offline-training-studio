# 最小基底（本專案撰寫，不是 diffusers 原檔）。只提供原樣檔案需要的名稱，行為照 diffusers 0.35.2 的對應函式做最小實作。
# 不含 pip 版 diffusers 的 huggingface_hub 依賴（存讀模型用 torch.save 的 state_dict，不走 from_pretrained）。
# 每個名稱與 diffusers 的對應與差異，見 PATCHES.md。
import inspect
import logging as _logging
import warnings
from collections import OrderedDict
from dataclasses import fields
from functools import wraps

import torch
from torch import nn


class _Logging:
    @staticmethod
    def get_logger(name):
        return _logging.getLogger(name)


logging = _Logging()


def deprecate(*args, **kwargs):
    # diffusers 的 deprecate 只發警告；這裡不發，避免干擾訓練輸出
    return None


def is_torch_npu_available():
    return False


def is_torch_xla_available():
    return False


def is_torch_xla_version(op, ver):
    return False


def is_xformers_available():
    return False


def is_spmd():
    return False


def _ver_tuple(v):
    parts = []
    for p in str(v).split("+")[0].split(".")[:3]:
        digits = "".join(ch for ch in p if ch.isdigit())
        parts.append(int(digits) if digits else 0)
    while len(parts) < 3:
        parts.append(0)
    return tuple(parts)


def is_torch_version(op, ver):
    cur, want = _ver_tuple(torch.__version__), _ver_tuple(ver)
    return {">": cur > want, ">=": cur >= want, "<": cur < want, "<=": cur <= want, "==": cur == want}[op]


def maybe_allow_in_graph(cls):
    return cls


def randn_tensor(shape, generator=None, device=None, dtype=None, layout=None):
    rand_device = device if generator is None else generator.device if hasattr(generator, "device") else device
    if generator is not None and isinstance(generator, list):
        shape = (1,) + tuple(shape[1:])
        gens = generator
        tensors = [torch.randn(shape, generator=g, device=rand_device, dtype=dtype, layout=layout) for g in gens]
        return torch.cat(tensors, dim=0).to(device)
    latents = torch.randn(shape, generator=generator, device=rand_device, dtype=dtype, layout=layout)
    return latents.to(device)


class Config(OrderedDict):
    """與 diffusers 的 FrozenDict 類似：可用屬性存取，也可用鍵存取。"""

    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError as e:
            raise AttributeError(name) from e


def register_to_config(init):
    """包住 __init__：把呼叫時的參數（含預設值，去掉 self 與 **kwargs 的展開）存進 self._internal_dict。"""
    sig = inspect.signature(init)

    @wraps(init)
    def inner(self, *args, **kwargs):
        bound = sig.bind(self, *args, **kwargs)
        bound.apply_defaults()
        cfg = OrderedDict()
        for name, val in bound.arguments.items():
            if name == "self":
                continue
            p = sig.parameters[name]
            if p.kind == inspect.Parameter.VAR_KEYWORD:
                for k, v in val.items():
                    cfg[k] = v
            elif p.kind == inspect.Parameter.VAR_POSITIONAL:
                continue
            else:
                cfg[name] = val
        self._internal_dict = Config(cfg)
        return init(self, *args, **kwargs)

    return inner


class ConfigMixin:
    @property
    def config(self):
        return getattr(self, "_internal_dict", Config())

    def register_to_config(self, **kwargs):
        d = OrderedDict(self.config)
        d.update(kwargs)
        self._internal_dict = Config(d)


class PushToHubMixin:
    pass


class ModelMixin(nn.Module):
    """只提供 torch.nn.Module；存讀由 diffusion_port_train.py 用 state_dict 處理。"""
    pass


class BaseOutput(OrderedDict):
    """與 diffusers 的 BaseOutput 相同的用法：dataclass 子類，屬性與鍵都可以取值。"""

    def __post_init__(self):
        for f in fields(self):
            v = getattr(self, f.name)
            if v is not None:
                self[f.name] = v

    def __getitem__(self, k):
        if isinstance(k, str):
            return OrderedDict.__getitem__(self, k)
        return tuple(self.values())[k]

    def to_tuple(self):
        return tuple(self.values())


class SchedulerMixin(PushToHubMixin):
    pass


KarrasDiffusionSchedulers = []


class IPAdapterMaskProcessor:
    """attention_processor.py 只在 IP-Adapter 的分支裡用到；本專案不走那條路，這裡只佔位。"""

    @staticmethod
    def downsample(*args, **kwargs):
        raise NotImplementedError("IP-Adapter 分支不在本移植範圍內")
