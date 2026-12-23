# Ref2VA 加速方案（尚未測試）

`native_h3_ref2va` 目前的速度與不放進隨機池的原因見 [native-h3-mode-stories.md](native-h3-mode-stories.md)。

2026-12-23 查到的加速選項，都還沒下載或測試：

- [FastVideo/FastH3-Omni-Comfy](https://huggingface.co/FastVideo/FastH3-Omni-Comfy) 的 `fasth3_omniref_8step_pruned_int8_convrot.safetensors`（22.2 GB）：FastH3 官方的 Ref2VA 版，8 步、shift 12／3。檔頭與現用 FastH3 同結構，也有稀疏注意力權重。官方訓練用 128-token tile，本機節點是 64，畫質影響未知；沒有 8GB 顯卡的速度數字。
- [lightx2v/Minimax-h3-Turbo](https://huggingface.co/lightx2v/Minimax-h3-Turbo) 的 `minimax_h3_ref2v_turbo_4step_v1.0_768p_comfyui_bf16.safetensors`（1.96 GB）：換掉現用 LoRA，8 步變 4 步，底模不變。
