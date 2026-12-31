# ComfyUI-Show-o

ComfyUI custom nodes for **Show-o (`512×512`)** and **Show-o2 (`1.5B` / `1.5B-HQ`)** — supporting both **BF16/FP32** and single-file **ConvRot (`INT8`, `INT6`, `INT4`)** checkpoints via `comfy-kitchen` and native ComfyUI DynamicVRAM streaming (`CoreModelPatcher` / `ModelPatcherDynamic`).

---

## Supported Hugging Face Models

| Model | Precision | Hugging Face Repo |
| :--- | :--- | :--- |
| **Show-o2 1.5B-HQ ConvRot** | `INT8` (3.50 GB) / `INT6` (3.09 GB) / `INT4` (2.55 GB) | [SUSSYEATING/Show-o2-1.5B-HQ-ConvRot](https://huggingface.co/SUSSYEATING/Show-o2-1.5B-HQ-ConvRot) |
| **Show-o2 1.5B ConvRot** | `INT8` (3.50 GB) / `INT6` (3.09 GB) / `INT4` (2.55 GB) | [SUSSYEATING/Show-o2-1.5B-ConvRot](https://huggingface.co/SUSSYEATING/Show-o2-1.5B-ConvRot) |
| **Show-o 512x512 ConvRot** | `INT8` (1.57 GB) / `INT6` (1.36 GB) / `INT4` (1.08 GB) | [SUSSYEATING/Show-o-512x512-ConvRot](https://huggingface.co/SUSSYEATING/Show-o-512x512-ConvRot) |
| **Upstream Show-o / Show-o2 (Base)** | `BF16` / `FP32` | [showlab/show-o-512x512](https://huggingface.co/showlab/show-o-512x512) · [showlab/show-o2-1.5B](https://huggingface.co/showlab/show-o2-1.5B) · [showlab/show-o2-1.5B-HQ](https://huggingface.co/showlab/show-o2-1.5B-HQ) |

Browse all ConvRot models on [huggingface.co/SUSSYEATING](https://huggingface.co/SUSSYEATING).

---

## Nodes (`Show-o` Category)

| Node | Display Name | Capabilities |
| :--- | :--- | :--- |
| `ShowoT2I` | **Show-o 512x512 T2I** | 512×512 text-to-image discrete diffusion |
| `ShowoInpaint` | **Show-o 512x512 Inpaint** | Masked image inpainting |
| `ShowoExtrapolate` | **Show-o 512x512 Extrapolate** | Seamless left / right / up / down outpainting (`512×768` / `768×512`) |
| `ShowoUnderstanding` | **Show-o 512x512 Understanding** | KV-cached image captioning & VQA |
| `Showo2T2I` | **Show-o2 T2I** | Flow-matching T2I (`432×432` for `1.5B`; `512×512` & `1024×1024` with `do_shift=True` for `1.5B-HQ`) |
| `Showo2Understanding` | **Show-o2 Understanding** | KV-cached bilingual EN/ZH image captioning & VQA |

---

## Installation

### Option 1: ComfyUI Manager / ComfyUI Registry
Search for **ComfyUI Show-o** in ComfyUI Manager, or run:
```bash
comfy node install comfyui-show-o
```

### Option 2: Manual Git Clone
```bash
cd ComfyUI/custom_nodes
git clone https://github.com/SUSSYEATING/ComfyUI-Show-o.git
pip install -r ComfyUI-Show-o/requirements.txt
```

### Model Placement
1. Place any Show-o or Show-o2 `.safetensors` checkpoint into `ComfyUI/models/showo/` (or `ComfyUI/models/diffusion_models/`).
   - **Show-o `512×512`:** `showlab/magvitv2` and `microsoft/phi-1_5` tokenizer files load locally if present or auto-download from Hugging Face Hub on first run.
   - **Show-o2 `1.5B` / `1.5B-HQ`:** `Wan2.1_VAE.pth` (`Wan-AI/Wan2.1-T2V-1.3B`), `Qwen/Qwen2.5-1.5B-Instruct` tokenizer/config, and `google/siglip-so400m-patch14-384` config load locally if present or auto-download on first run.
2. Restart ComfyUI and search for **Show-o** in the node menu.

---

## Example Workflows

Drag any image below into ComfyUI to load the workflow, or download the JSON directly. Also available in ComfyUI's **Templates** browser after installing the node pack.

<table>
<tr>
<td align="center"><img src="example_workflows/show_o2_1_5b_hq_t2i.png" width="160" alt="Show-o2 HQ T2I"><br><b>Show-o2 HQ T2I</b><br><a href="example_workflows/show_o2_1_5b_hq_t2i.json">JSON</a> · <a href="example_workflows/show_o2_1_5b_hq_t2i.png">PNG</a></td>
<td align="center"><img src="example_workflows/show_o2_1_5b_hq_understanding.png" width="160" alt="Show-o2 HQ VQA"><br><b>Show-o2 HQ VQA</b><br><a href="example_workflows/show_o2_1_5b_hq_understanding.json">JSON</a> · <a href="example_workflows/show_o2_1_5b_hq_understanding.png">PNG</a></td>
<td align="center"><img src="example_workflows/show_o2_1_5b_t2i.png" width="160" alt="Show-o2 1.5B T2I"><br><b>Show-o2 1.5B T2I</b><br><a href="example_workflows/show_o2_1_5b_t2i.json">JSON</a> · <a href="example_workflows/show_o2_1_5b_t2i.png">PNG</a></td>
<td align="center"><img src="example_workflows/show_o2_1_5b_understanding.png" width="160" alt="Show-o2 1.5B VQA"><br><b>Show-o2 1.5B VQA</b><br><a href="example_workflows/show_o2_1_5b_understanding.json">JSON</a> · <a href="example_workflows/show_o2_1_5b_understanding.png">PNG</a></td>
</tr>
<tr>
<td align="center"><img src="example_workflows/show_o_512_t2i.png" width="160" alt="Show-o 512 T2I"><br><b>Show-o 512 T2I</b><br><a href="example_workflows/show_o_512_t2i.json">JSON</a> · <a href="example_workflows/show_o_512_t2i.png">PNG</a></td>
<td align="center"><img src="example_workflows/show_o_512_inpaint.png" width="160" alt="Show-o 512 Inpaint"><br><b>Show-o 512 Inpaint</b><br><a href="example_workflows/show_o_512_inpaint.json">JSON</a> · <a href="example_workflows/show_o_512_inpaint.png">PNG</a></td>
<td align="center"><img src="example_workflows/show_o_512_extrapolate.png" width="160" alt="Show-o 512 Extrap"><br><b>Show-o 512 Extrap</b><br><a href="example_workflows/show_o_512_extrapolate.json">JSON</a> · <a href="example_workflows/show_o_512_extrapolate.png">PNG</a></td>
<td align="center"><img src="example_workflows/show_o_512_understanding.png" width="160" alt="Show-o 512 VQA"><br><b>Show-o 512 VQA</b><br><a href="example_workflows/show_o_512_understanding.json">JSON</a> · <a href="example_workflows/show_o_512_understanding.png">PNG</a></td>
</tr>
</table>

---

## License

Apache License 2.0 (see [`LICENSE`](./LICENSE) and [`NOTICE`](./NOTICE), matching upstream `showlab/Show-o`).
