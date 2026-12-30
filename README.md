<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/basalt-lockup-dark.png"><img src="assets/basalt-lockup-light.png" alt="Basalt" width="480"></picture></p>

> Basalt Ada is a fork of [Basalt](https://github.com/jesdga95/basalt) by [jesdga95](https://github.com/jesdga95). This fork extends hardware support backwards: from Blackwell to Ada Lovelace.

*Original Basalt is a local inference engine for large language models: **Qwen3.8-Flash-Next**, **DeepSeek-V4.1-Flash**, **Qwen3.8-27B**, **Qwen4-35B-A3B**, **Qwen3.6-35B-A3B** (opt-in), **Hy4.1-flash**, **Hy4-flash**, **Inkling 2 Mini**, **ERNIE-5.5-Flash**, **Gemma 4**, **GLM-5.3-Flash**, **Mistral 5 Nano** and **Muse Glimmer 1.5**. It runs
only on an NVIDIA Blackwell GPU (sm_120) on Linux and Windows x64, and on the integrated Blackwell of the DGX Spark and the RTX Spark
(Arm64, sm_121), with what does not fit in VRAM
(the experts of a mixture-of-experts model) in system RAM, and optionally on more GPUs. The server speaks the OpenAI and Anthropic APIs. Website: [basaltllm.com](https://basaltllm.com).*

<p align="center"><img src="docs/img/frontend.webp" alt="The Basalt web UI while a reply streams" width="720"></p>

## Supported models and quants

| Model | Quant | Ada Lovelace | Ada with Ada peer | Ada with Blackwell peer |
|-------|-------|--------------|-------------------|-------------------------|
| DeepSeek V4.1 Flash 1214 | [STQ-2.250bpw](https://huggingface.co/florian862-art/DeepSeek-V4.1-Flash-1214-STQ-Basalt/blob/main/DeepSeek-V4.1-Flash-1214-STQ-2.250bpw.basalt) | ✅ | untested | ✅ |
| DeepSeek V4.1 Flash 1214 | [STQ-2.750bpw](https://huggingface.co/florian862-art/DeepSeek-V4.1-Flash-1214-STQ-Basalt/blob/main/DeepSeek-V4.1-Flash-1214-STQ-2.750bpw.basalt) | ✅ | untested | ✅ |
| Qwen3.8 Flash Next | [UD-**Q4**_K_XL](https://huggingface.co/jesdga/Qwen3.8-Flash-Next-Basalt/blob/main/Qwen3.8-FN-UD-Q4_K_XL.basalt) | ✅ | implemented, untested | ✅ |
| Qwen3.8 Flash Next | [UD-**Q5**_K_XL](https://huggingface.co/jesdga/Qwen3.8-Flash-Next-Basalt/blob/main/Qwen3.8-FN-UD-Q5_K_XL.basalt) | ✅ | implemented, untested | ✅ |
| Qwen3.8 Flash Next | [UD-**Q6**_K_XL](https://huggingface.co/jesdga/Qwen3.8-Flash-Next-Basalt/blob/main/Qwen3.8-FN-UD-Q6_K_XL.basalt) | ✅ | implemented, untested | ✅ |

## Performance

Up to date measurements coming soon. Previous ones in git history.

## Requirements

- Linux x86-64 with AVX2, or Windows 10 1903+ x64, with an NVIDIA Blackwell (compute capability 12.0) or Ada Lovelace (8.9) GPU ([platforms](docs/platforms.md)).
- An NVIDIA driver of the R580 branch or newer, and the CUDA 13 toolkit (or its cuBLAS package): Basalt loads cuBLAS at run time.
- To build: CMake 3.30+ with Ninja and GCC 13+ on Linux, or Visual Studio 2022+ with its C++ workload on Windows.
- Python 3.10+, and enough system RAM for the experts that do not fit in VRAM.

## Quick start

We will start shipping prebuilts soon. Before it happens please build Basalt Ada following the instructions below.

### 1. Clone repo
```sh
git clone https://github.com/ilfarpro/basalt-ada && cd basalt-ada
```
### 2. Choose your build type:
- Ada (sm_89) main card, also accepts Ada peer:
  ```sh
  cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=89
  ```

- **Recommended:** Ada main card with a Blackwell peer card (should also accept Ada peer, but untested)
  ```sh
  cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=89 -DPEER_BLACKWELL=ON
  ```

- Blackwell main card with an Ada (sm_89) card beside it as the expert tier
  ```sh
  cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DPEER_ADA=ON
  ```

### 3. Build
```sh
cmake --build build -j
```
- Executables will be in: bin/basalt, bin/basalt-bench, bin/basalt-probe, bin/basalt-vision
- For Windows: add -G Ninja to the configure line, from an x64 VS 2022 prompt ([platforms](docs/platforms.md#building-on-windows))
- One model only: 
  `-DBASALT_MODELS=qwen4exp, deepseek41, qwen35, hy4flash, inkling2, ernie55 or gemma4` ([building](docs/building.md#building-only-some-models))

### 4. Download a model
You also can [repack existing GGUF file](docs/model-file.md).
```sh
hf download jesdga/Qwen3.8-Flash-Next-Basalt Qwen3.8-FN-UD-Q4_K_XL.basalt --local-dir models
```

### 5. Configure

For a native install, save this as `basalt_config.json` in the Basalt folder. Relative paths start at the config file's directory.
For Docker, save it as `appdata/basalt/basalt_config.json` and change `model` to `/models/Qwen4-35B-A3B-NVFP4.basalt`.

```json
{
  "version": 2,
  "models": [
    {
      "model": "models/Qwen3.8-FN-UD-Q4_K_XL.basalt",
      "gpu": "0,1",
      "gpu-mode": "peer",
      "kv": "int8"
    }
  ],
  "engine": {
    "resident-experts": true
  },
  "server": {
    "port": 8080
  }
}
```
Every setting: [configuration](docs/configuration/index.md). More examples:
[example configurations](docs/configuration/examples.md).

### 6. Launch
```sh
bin/basalt config check basalt_config.json
bin/basalt serve --config basalt_config.json
```

The server listens on 127.0.0.1 and 8080 by default. Override with `--host 0.0.0.0` to open it from local network and change port with `--port` if neccessary. Provide optional `--api-key` when opening access from local network.

```sh
bin/basalt serve --config basalt_config.json --host 0.0.0.0 --port 8080 --api-key <your-api-key-here>
```

See [configuration](docs/configuration/index.md) and [example configurations](docs/configuration/examples.md) for other context sizes and multi-GPU setups.
The server's own API reference is at `/openapi.json`, rendered as Swagger UI at `/docs` and ReDoc at `/redoc` ([api](docs/api.md)).

## Documentation

- **About:** [what Basalt is and who makes it](docs/about.md).
- **Setup:** [web console](docs/console.md), [GPU configuration](docs/configuration/gpus.md), [configuration validation](docs/configuration/config-check.md).
- **Run:** [running](docs/running.md), [metrics for sizing](docs/metrics.md), [configuration](docs/configuration/index.md), [models and the router](docs/configuration/models.md),
  [sampling](docs/configuration/sampling.md), [image sources](docs/configuration/image-sources.md),
  [documents](docs/configuration/documents.md),
  [diagnostics](docs/configuration/diagnostics.md), [platforms](docs/platforms.md).
- **Models:** [models](docs/models/index.md), [Flash-Next](docs/models/qwen38-flash-next.md), [DeepSeek](docs/models/deepseek41.md),
  [Qwen3.8-27B](docs/models/qwen38-27b.md), [Qwen4-35B-A3B](docs/models/qwen4-35b-a3b.md), [Qwen3.6-35B-A3B](docs/models/qwen36-35b-a3b.md), [Hy4.1-flash](docs/models/hy41-flash.md), [Hy4-flash](docs/models/hy4-flash.md), [Inkling 2 Mini](docs/models/inkling2.md),
  [ERNIE-5.5-Flash](docs/models/ernie55.md), [Gemma 4](docs/models/gemma4.md), [Mistral 5 Nano](docs/models/mistral5.md), [Muse Glimmer 1.5](docs/models/museglimmer.md),
  [GLM-5.3-Flash](docs/models/glm-5-3-flash.md), [the `.basalt` file](docs/model-file.md), [file format changes](docs/basalt-file-changelog.md).
- **Quality:** [precision](docs/precision/index.md), [method](docs/precision/quality-suite.md).
- **Build and develop:** [building](docs/building.md), [adding a model](docs/architecture/adding-a-model.md), [community runs](docs/community.md),
  [changelog](docs/changelog/index.md), [contributing](CONTRIBUTING.md).
- **Coding agents:** In a Basalt checkout, ask your agent to read [AGENTS.md](AGENTS.md) and follow [CONTRIBUTING.md](CONTRIBUTING.md) before changing or benchmarking Basalt.

## Credits

- **Code:** [Basalt](https://github.com/jesdga95/basalt) (MIT) the project Basalt Ada forks; [Strata](https://github.com/Niko1221/Strata), the project original Basalt forks (MIT); [Infernix](https://github.com/Wallawalla47/Infernix)
  (Ian Ranson and contributors, Apache-2.0), whose kernels are adapted; [ggml and llama.cpp](https://github.com/ggml-org/llama.cpp)
  (MIT); and [NInfer](https://github.com/Neroued/ninfer) (Neroued and contributors, Apache-2.0), whose FP8, int8 and expert
  kernels are adapted. Licences: [THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES).
- **Models:** [Qwen](https://huggingface.co/Qwen), [DeepSeek](https://huggingface.co/deepseek-ai), [Tencent](https://huggingface.co/tencent) (Hy4.1-flash and Hy4-flash), Thinking Machines Lab (Inkling 2 Mini), [Baidu](https://huggingface.co/baidu) (ERNIE-5.5-Flash), [Google](https://huggingface.co/google) (Gemma 4), [Mistral AI](https://huggingface.co/mistralai) (Mistral 5 Nano) and [Meta](https://huggingface.co/meta-models) (Muse Glimmer 1.5), under the licences on their cards;
  [Unsloth](https://huggingface.co/unsloth)'s GGUFs; [NVIDIA](https://huggingface.co/nvidia)'s NVFP4 checkpoints;
  [QUASAR-QAT](https://huggingface.co/QUASAR-QAT/Qwen3.8-27B-QUASAR-NVFP4)'s NVFP4 27B (Apache-2.0); [z-lab](https://huggingface.co/z-lab/Qwen3.8-27B-DFlash2)'s DFlash 2 drafter.
- **Salty:** the animated Salty in the chat is [Cobble](https://github.com/DumiFlex/pixel-mascots), drawn by [DumiFlex](https://github.com/DumiFlex) (MIT).

Thank you to everyone who has [contributed](https://github.com/jesdga95/basalt/graphs/contributors) or
left a [tip](https://github.com/sponsors/jesdga95).

## License

MIT, see [LICENSE](LICENSE).
