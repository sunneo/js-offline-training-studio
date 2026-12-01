"""移植的逐位對拍：python/vendor/diffusers_port（原樣引入）對 pip 安裝的 diffusers（oracle，ai-temp\\diffusers-env）。

同種子、同輸入，逐項比較（torch.equal，逐位相同）：
  1. DiTTransformer2DModel（類別條件）前向、損失、一步梯度
  2. PixArtTransformer2DModel（文字條件，交叉注意力）前向、損失、一步梯度
  3. DDPMScheduler：add_noise、step（ε 與 sample／v 目標）
  4. DDIMScheduler：set_timesteps、step（η＝0）逐步
  5. EMAModel：一步更新（decay 0.999）
權重：把 pip 模型的 state_dict 載入移植模型（鍵名必須完全相同，缺或多都失敗）。
這個檔案只在測試與 oracle 環境跑；產品路徑不 import pip 的 diffusers。

用法：ai-temp\\diffusers-env\\Scripts\\python.exe tests\\python\\diffusers_port_equiv_test.py
結束碼：全部逐位相同為 0，否則 1。
"""
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
JS = os.path.normpath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(JS, "python", "vendor"))

import diffusers as pip_d  # noqa: E402  oracle（測試環境）
from diffusers import DDIMScheduler as PipDDIM, DDPMScheduler as PipDDPM  # noqa: E402
from diffusers import PixArtTransformer2DModel as PipPixArt  # noqa: E402
from diffusers.models.transformers.dit_transformer_2d import DiTTransformer2DModel as PipDiT  # noqa: E402
from diffusers.training_utils import EMAModel as PipEMA  # noqa: E402

from diffusers_port.dit_transformer_2d import DiTTransformer2DModel as VenDiT  # noqa: E402
from diffusers_port.pixart_transformer_2d import PixArtTransformer2DModel as VenPixArt  # noqa: E402
from diffusers_port.scheduling_ddim import DDIMScheduler as VenDDIM  # noqa: E402
from diffusers_port.scheduling_ddpm import DDPMScheduler as VenDDPM  # noqa: E402
from diffusers_port.ema import EMAModel as VenEMA  # noqa: E402

RESULTS = []


def check(name, a, b):
    if isinstance(a, (list, tuple)):
        ok = len(a) == len(b) and all(torch.equal(x, y) for x, y in zip(a, b))
    else:
        ok = torch.equal(a, b)
    RESULTS.append((name, ok))
    print(("PASS " if ok else "FAIL ") + name, flush=True)


DIT_KW = dict(num_attention_heads=4, attention_head_dim=16, in_channels=3, out_channels=3, num_layers=2, dropout=0.0,
              attention_bias=True, sample_size=16, patch_size=2, activation_fn="gelu-approximate",
              num_embeds_ada_norm=43, norm_type="ada_norm_zero", norm_elementwise_affine=False, norm_eps=1e-5)
PIX_KW = dict(num_attention_heads=4, attention_head_dim=16, in_channels=3, out_channels=3, num_layers=2, dropout=0.0,
              cross_attention_dim=64, caption_channels=64, attention_bias=True, sample_size=16, patch_size=2,
              activation_fn="gelu-approximate", norm_type="ada_norm_single", norm_elementwise_affine=False,
              norm_eps=1e-6, use_additional_conditions=False)


def copy_state(pip_m, ven_m):
    sd = pip_m.state_dict()
    ven_m.load_state_dict(sd, strict=True)


def grads_of(m):
    return [p.grad.detach().clone() for p in m.parameters() if p.grad is not None]


def test_dit():
    torch.manual_seed(0)
    pm = PipDiT(**DIT_KW).eval()
    vm = VenDiT(**DIT_KW).eval()
    copy_state(pm, vm)
    g = torch.Generator().manual_seed(1)
    x = torch.randn(4, 3, 16, 16, generator=g)
    t = torch.tensor([3, 250, 600, 999])
    y = torch.tensor([0, 5, 41, 42])
    noise = torch.randn(4, 3, 16, 16, generator=g)
    with torch.no_grad():
        po = pm(hidden_states=x, timestep=t, class_labels=y).sample
        vo = vm(hidden_states=x, timestep=t, class_labels=y).sample
    check("DiT 前向", po, vo)
    pm.train(); vm.train()
    pm.zero_grad(); vm.zero_grad()
    # 訓練模式下 CombinedTimestepLabelEmbeddings 會隨機把類別換成空類別（dropout_prob），兩邊要用同一組亂數
    torch.manual_seed(7)
    pl = torch.nn.functional.mse_loss(pm(hidden_states=x, timestep=t, class_labels=y).sample, noise)
    torch.manual_seed(7)
    vl = torch.nn.functional.mse_loss(vm(hidden_states=x, timestep=t, class_labels=y).sample, noise)
    check("DiT 損失", pl.detach(), vl.detach())
    pl.backward(); vl.backward()
    check("DiT 一步梯度（全部參數）", grads_of(pm), grads_of(vm))


def test_pixart():
    torch.manual_seed(0)
    pm = PipPixArt(**PIX_KW).eval()
    vm = VenPixArt(**PIX_KW).eval()
    copy_state(pm, vm)
    g = torch.Generator().manual_seed(2)
    x = torch.randn(4, 3, 16, 16, generator=g)
    t = torch.tensor([3, 250, 600, 999])
    enc = torch.randn(4, 3, 64, generator=g)
    noise = torch.randn(4, 3, 16, 16, generator=g)
    with torch.no_grad():
        po = pm(hidden_states=x, encoder_hidden_states=enc, timestep=t).sample
        vo = vm(hidden_states=x, encoder_hidden_states=enc, timestep=t).sample
    check("PixArt 前向（交叉注意力）", po, vo)
    pm.train(); vm.train()
    pm.zero_grad(); vm.zero_grad()
    torch.manual_seed(7)
    pl = torch.nn.functional.mse_loss(pm(hidden_states=x, encoder_hidden_states=enc, timestep=t).sample, noise)
    torch.manual_seed(7)
    vl = torch.nn.functional.mse_loss(vm(hidden_states=x, encoder_hidden_states=enc, timestep=t).sample, noise)
    check("PixArt 損失", pl.detach(), vl.detach())
    pl.backward(); vl.backward()
    check("PixArt 一步梯度（全部參數）", grads_of(pm), grads_of(vm))


def test_schedulers():
    for beta in ["linear", "squaredcos_cap_v2"]:
        pd = PipDDPM(num_train_timesteps=1000, beta_schedule=beta, beta_start=1e-4, beta_end=0.02, prediction_type="epsilon")
        vd = VenDDPM(num_train_timesteps=1000, beta_schedule=beta, beta_start=1e-4, beta_end=0.02, prediction_type="epsilon")
        check(f"DDPM alphas_cumprod（{beta}）", pd.alphas_cumprod, vd.alphas_cumprod)
        g = torch.Generator().manual_seed(3)
        x0 = torch.randn(4, 3, 16, 16, generator=g)
        n = torch.randn(4, 3, 16, 16, generator=g)
        t = torch.tensor([1, 100, 500, 999])
        check(f"DDPM add_noise（{beta}）", pd.add_noise(x0, n, t), vd.add_noise(x0, n, t))
    # DDIM 取樣逐步（η＝0），與 DDPM add_noise 後的 x 一起比
    for pred in ["epsilon", "sample", "v_prediction"]:
        pdd = PipDDIM(num_train_timesteps=1000, beta_schedule="linear", beta_start=1e-4, beta_end=0.02,
                      prediction_type=pred, set_alpha_to_one=False)
        vdd = VenDDIM(num_train_timesteps=1000, beta_schedule="linear", beta_start=1e-4, beta_end=0.02,
                      prediction_type=pred, set_alpha_to_one=False)
        pdd.set_timesteps(5); vdd.set_timesteps(5)
        check(f"DDIM 時間表（{pred}）", pdd.timesteps, vdd.timesteps)
        g = torch.Generator().manual_seed(4)
        xp = torch.randn(2, 3, 16, 16, generator=g)
        xv = xp.clone()
        mo = torch.randn(2, 3, 16, 16, generator=g)
        ok = True
        for tt in pdd.timesteps:
            a = pdd.step(mo, tt, xp).prev_sample
            b = vdd.step(mo, tt, xv).prev_sample
            if not torch.equal(a, b):
                ok = False
            xp, xv = a, b
        RESULTS.append((f"DDIM 逐步取樣（{pred}）", ok))
        print(("PASS " if ok else "FAIL ") + f"DDIM 逐步取樣（{pred}）", flush=True)


def test_ema():
    torch.manual_seed(0)
    m = PipDiT(**DIT_KW)
    pe = PipEMA(m.parameters(), decay=0.999)
    vm = VenDiT(**DIT_KW)
    vm.load_state_dict(m.state_dict())
    ve = VenEMA(vm.parameters(), decay=0.999)
    with torch.no_grad():
        for p in m.parameters():
            p.add_(0.01)
        for p in vm.parameters():
            p.add_(0.01)
    pe.step(m.parameters()); ve.step(vm.parameters())
    check("EMA 一步更新", [p.detach() for p in pe.shadow_params], [p.detach() for p in ve.shadow_params])


def main():
    print("oracle：diffusers", pip_d.__version__, "；torch", torch.__version__, flush=True)
    test_dit()
    test_pixart()
    test_schedulers()
    test_ema()
    bad = [n for n, ok in RESULTS if not ok]
    print(f"共 {len(RESULTS)} 項，失敗 {len(bad)} 項", flush=True)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
