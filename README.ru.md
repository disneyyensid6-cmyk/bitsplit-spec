# Zero-PCIe BitSplit-Spec

**Самописный bare-metal LLM-движок на Rust + CUDA (`sm_75`) + Intel AVX-VNNI с нулём внешних Rust-зависимостей — обгоняет официальный `llama.cpp` одновременно на обработке промпта (Prefill) и на генерации текста (Decode) для 14B-моделей на видеокарте с 8 ГБ VRAM, с доказанной 100.0% точностью без потерь.**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Rust](https://img.shields.io/badge/Rust-0%20external%20crates-orange.svg)](engine/Cargo.toml)
[![CUDA](https://img.shields.io/badge/CUDA-sm__75%20%2B%20PTX%20MMA-76B900.svg)](engine/engine_cuda.cu)
[![Exactness](https://img.shields.io/badge/Speculative%20Decode-100.0%25%20Lossless-brightgreen.svg)](#бенчмарки-qwen25-14b-instruct-на-rtx-2060-super-8-гб)

[English version (README.md)](README.md) | [Спецификация бинарного формата BSPLIT v1](docs/BSPLIT_FORMAT.md) | [Полный отчёт по всем 4 этапам исследования](docs/RESEARCH_REPORT.ru.md)

---

## В чём идея (простыми словами)

Когда 4-битная нейросеть (например, **Qwen2.5-14B-Instruct** с контекстом `4096` и FP16 KV-кэшем) не помещается целиком в **8 ГБ видеопамяти** обычной видеокарты (`RTX 2060 SUPER`), классические движки вроде `llama.cpp` переносят часть слоёв в оперативную память (`DDR4`, ~32 ГБ/с — в ~14 раз медленнее `GDDR6` 448 ГБ/с). В итоге каждый сгенерированный токен упирается в чтение слоёв процессором из оперативки.

**Zero-PCIe BitSplit-Spec** режет веса MLP-слоёв не *по слоям*, а **вертикально — по точности (битам)**:
- **Старшие 2 бита (`W_MSB`, «черновик»)** **всех 48 слоёв** + все 4-битные слои внимания постоянно лежат в быстрой видеопамяти (`GDDR6`).
- **Младшие 2 бита (`W_LSB`, «уточнение»)** лежат в оперативной памяти (`DDR4`), а для самых чувствительных крайних слоёв автоматически переносятся в свободный остаток VRAM (**Adaptive Sandwich BitSplit**, `--gpu-lsb-layers N`).
- **На генерации (Decode):**
  1. **Черновик только на GPU (`~43 ток/с`, 0 обращений к DDR4, 0 байт по PCIe):** видеокарта сама быстро «набрасывает» вперёд сразу $K=3$ токена, используя `W_MSB` и общий точный KV-кэш.
  2. **Параллельная точная проверка (1 CUDA Graph + 4 потока AVX-VNNI):** GPU считает `W_MSB`, а CPU инструкциями `{vex} vpdpbusd` параллельно считает `W_LSB` сразу для всех $K+1=4$ токенов за один проход по DDR4. По PCIe передаются только крошечные активации — **0 байт весов по шине PCIe**.
  3. **Точность 100.0%:** алгебраически $W_{\text{MSB}} + W_{\text{LSB}} \equiv W_4$, поэтому результат совпадает с полной 4-битной моделью **токен-в-токен**.
- **На чтении промпта (Prefill):**
  1. По pinned PCIe 3.0 x16 асинхронно стримится только 2-битный остаток `W_LSB` расщеплённых слоёв (`1.59 ГБ` на `12.9 ГБ/с` = `123 мс`), что **на 100% скрывается за вычислениями GPU** — медленный CPU вообще не считает слои.
  2. **Короткие промпты ($L \le 128$):** слитые нативные Turing PTX ядра `mma.m8n8k16` (`INT8`) без записи `FP16`-весов в GDDR6 и без расхода VRAM на `cuBLAS`.
  3. **Длинные промпты ($L > 128$, чанки до 512):** `STG.128` векторизованная деквантизация + M-чанкированный `cuBLAS FP16→FP32` Tensor Core GEMM + слитое ядро `SwiGLU + FWHT-64 → FP16`.
  4. **Внимание:** нативный Turing **FlashAttention-2** на `mma.m16n8k8` (`17.1 мс` по всем 48 слоям при $L=512$ — **в 9× быстрее** скалярного GQA).

```mermaid
flowchart LR
    subgraph GPU["RTX 2060 SUPER (8 ГБ GDDR6, 448 ГБ/с)"]
        ATTN["4-bit Attention + FlashAttn-2 (mma.m16n8k8)"]
        FWHT["FWHT-64 + Q8_0 (warp-shuffle)"]
        MSB["2-bit W_MSB (все 48 слоёв) + Sandwich 4-bit края"]
        DRAFT["Шаг 1: Черновик GPU K=3 (~43 ток/с, 0 байт из RAM)"]
        MERGE["Слияние: Y = Y_MSB + dY + SwiGLU (100% точно)"]
    end

    subgraph PCIE["PCIe 3.0 x16 (Decode: 0 байт весов | Prefill: 2-bit W_LSB DMA)"]
        XQ8["Mapped X_q8 (~16 КБ/слой)"]
        DY["Mapped dY (~64 КБ/слой)"]
    end

    subgraph CPU["Intel Core i3-12100F (4 P-ядра AVX-VNNI + 32 ГБ DDR4)"]
        LSB["2-bit W_LSB (Pinned RAM)"]
        VNNI["Шаг 2: {vex} vpdpbusd за 1 проход на все K+1=4 токена"]
    end

    ATTN --> FWHT --> MSB
    DRAFT -->|"Проверка K+1 токенов"| XQ8 --> VNNI
    LSB --> VNNI --> DY --> MERGE
    MSB -->|"Y_MSB (параллельно)"| MERGE
```

---

## Бенчмарки (`Qwen2.5-14B-Instruct` на RTX 2060 SUPER 8 ГБ)

**Тестовый стенд:**
- **GPU:** NVIDIA GeForce RTX 2060 SUPER (8 ГБ GDDR6, 448 ГБ/с, Turing `sm_75`, 34 SM, ~7.0 GiB свободно в Windows 11)
- **CPU / RAM:** Intel Core i3-12100F (4 физических P-ядра, AVX-VNNI), 32 ГБ DDR4-3200
- **Соперник:** официальный `llama.cpp b13075` (`Qwen2.5-14B-Instruct-Q4_K_M.gguf`, `-fa on -c 4096 -t 4 -tb 8 --load-mode none`) — как в автоматическом режиме (`--fit on`), так и на вручную подобранном пике (`-ngl 38`, FP16 KV и Q8_0 KV)
- **Наш движок:** `bitsplit_llm.exe` (`qwen25_14b.bsplit`, `ASYM16_G64`, `FWHT-64`, `clip=0.88`, `--cpu-embed`, FP16 KV, `ctx=4096`, greedy `temp=0`)
- **Сырые результаты и скрипт воспроизведения:** [benchmarks/results/showdown_14b_v2.json](benchmarks/results/showdown_14b_v2.json) | [benchmarks/run_showdown_14b.py](benchmarks/run_showdown_14b.py)

### 1. Проверка 100.0% точности без потерь (`--verify-exact --draft-k 3`)
- Pure BitSplit (`0L`, `6.9 GiB` VRAM, 52 ток): **`PASS 100.0% (128/128 токенов идентичны)`**
- Sandwich BitSplit (`18L`, `7.8 GiB` VRAM, 52 ток): **`PASS 100.0% (128/128 токенов идентичны)`**
- Sandwich BitSplit (`18L`, многочанковый промпт 759 ток): **`PASS 100.0% (64/64 токенов идентичны)`**

### 2. Интерактивные промпты (`ru_prose`, `rust_code`, `json_report`, `ctx=4096`, 128 токенов)
| Движок и конфигурация | VRAM | Русская проза (`pp` / `tg`) | Код на Rust (`pp` / `tg`) | JSON-отчёт (`pp` / `tg`) | **Среднее `pp` / `tg`** | vs `llama --fit` | vs `llama -ngl 38` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `llama.cpp` `--fit on` (FP16 KV) | ~6.4 GiB | 112.1 / 8.68 | 113.6 / 8.69 | 171.7 / 8.69 | **132.5 / 8.69 ток/с** | 1.00× / 1.00× | 0.83× / 0.70× |
| `llama.cpp` `-ngl 38` (`Q8_0` KV) | ~7.4 GiB | 147.2 / 12.40 | 142.4 / 12.44 | 205.7 / 12.43 | **165.1 / 12.42 ток/с** | 1.25× / 1.43× | 1.04× / 1.01× |
| `llama.cpp` `-ngl 38` (FP16 KV пик) | ~7.8 GiB | 139.8 / 12.37 | 136.6 / 12.37 | 201.3 / 12.30 | **159.2 / 12.35 ток/с** | 1.20× / 1.42× | **1.00× / 1.00×** |
| **`bitsplit_llm` Pure `0L` `Spec(K=3)`** | **6.86 GiB** | 223.5 / 11.09 | 244.4 / 13.37 | 302.0 / 14.78 | **256.6 / 13.08 ток/с** | **1.94× / 1.51×** | **1.61× / 1.06×** (>1 GiB своб.!) |
| **`bitsplit_llm` `18L` `K=1` (без спек.)** | **7.85 GiB** | 274.0 / 13.44 | 284.9 / 13.47 | 335.6 / 13.41 | **298.2 / 13.44 ток/с** | **2.25× / 1.55×** | **1.87× / 1.09×** |
| **`bitsplit_llm` `18L` `Spec(K=3)`** | **7.83 GiB** | **269.9 / 17.11** (89.1%) | **286.7 / 18.00** (94.8%) | **342.1 / 18.45** (94.9%) | **299.6 / 17.85 ток/с** | **2.26× / 2.05×** | **1.88× / 1.45×** |

### 3. Реальные длинные промпты (`~180`, `~400`, `~750` токенов, `ctx=4096`, FP16 KV)
| Промпт | `llama.cpp --fit` (`pp` / `tg`) | `llama.cpp -ngl 38` (`pp` / `tg`) | **`bitsplit_llm` `0L` `Spec(K=3)`** | **`bitsplit_llm` `18L` `Spec(K=3)`** | `18L` vs `-ngl 38` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `long_128` (`174–181t`) | 269.4 (`646 мс`) / 8.79 | 317.4 (`548 мс`) / 12.14 | **401.2** (`451 мс`) / 13.30 | **391.1** (`463 мс`) / **17.57** | **1.23× `pp` / 1.45× `tg`** |
| `long_256` (`397–412t`) | 410.1 (`968 мс`) / 8.66 | 432.2 (`919 мс`) / 11.99 | **499.2** (`825 мс`) / 13.95 | **517.0** (`797 мс`) / **16.77** | **1.20× `pp` / 1.40× `tg`** |
| `long_500` (`724–759t`) | 445.8 (`1624 мс`) / 8.19 | 375.2 (`1930 мс`) / 11.65 | **578.1** (`1313 мс`) / 9.50 | **586.2** (`1295 мс`) / **13.04** | **1.56× `pp` / 1.12× `tg`** |

### 4. Синтетический Prefill Sweep (`pp52..pp512`, строго одинаковое число токенов)
| Движок | `pp52` | `pp80` | `pp128` | `pp256` | `pp512` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `llama-bench` `--fit` (`-t 8 -fa 1 -lm none`) | 162.9 | 222.0 | 311.6 | 439.7 | 555.4 |
| `llama-bench` `-ngl 38` (`-t 8 -fa 1 -lm none`) | 196.8 | 284.8 | 371.2 | 506.7 | 605.6 |
| **`bitsplit_llm` `0L`** (`6.86 GiB` VRAM) | **248.9** | **308.8** | **464.8** | **561.0** | **665.0** |
| **`bitsplit_llm` `18L`** (`7.89 GiB` VRAM) | **288.5** | **316.3** | **483.4** | **556.6** | **675.8** |
| **Ускорение vs `llama-bench -ngl 38`** | **1.47×** | **1.11×** | **1.30×** | **1.11×** | **1.12×** |

---

## Быстрый старт (Windows 10/11)

**Требования:** NVIDIA GPU Turing (`sm_75`, RTX 20xx) или новее + CUDA Toolkit 12.x, процессор с **AVX-VNNI** (Intel 12+ Gen / AMD Zen 5+), Rust (`cargo`), Visual Studio 2022 C++ Build Tools.

```powershell
# 1. Сборка движка (0 внешних Rust-зависимостей!)
cd engine
.\build.ps1                    # по умолчанию sm_75 (RTX 20xx)
# .\build.ps1 -CudaArch sm_86  # для RTX 30xx
# .\build.ps1 -CudaArch sm_89  # для RTX 40xx

# 2. Конвертация модели HuggingFace (Qwen2.5) в .bsplit
pip install -r ..\converter\requirements.txt
python ..\converter\convert_to_bsplit.py `
  --model-dir path\to\Qwen2.5-14B-Instruct `
  --out path\to\qwen25_14b.bsplit `
  --quant-mode asym --clip-ratio 0.88

# 3. Проверка 100% точности и запуск генерации
.\bitsplit_llm.exe `
  --model path\to\qwen25_14b.bsplit `
  --tokenizer path\to\Qwen2.5-14B-Instruct\tokenizer.json `
  --cpu-embed --gpu-lsb-layers 18 --draft-k 3 --threads 4 --ctx 4096 `
  --prompt "Объясни в 4 предложениях, почему локальные нейросети упираются в скорость оперативной памяти."
```

Подробный отчёт с математикой, графиками и всеми промежуточными экспериментами (включая анализ весов `Qwen4-35B-A3B` и микробенчмарки MoE) доступен в [docs/RESEARCH_REPORT.ru.md](docs/RESEARCH_REPORT.ru.md).

---

## Честные ограничения

- Сейчас живой движок поддерживает плотные модели семейства **Qwen2 / Qwen2.5**. Поддержка MoE + DeltaNet (`Qwen4-35B-A3B`) и Llama-3 — в планах.
- CPU-часть написана на inline-ассемблере **Intel AVX-VNNI** (`{vex} vpdpbusd`) под Windows; для старых CPU без AVX-VNNI и Linux нужны отдельные адаптеры (PR приветствуются — см. [CONTRIBUTING.md](CONTRIBUTING.md)).
- Формат `BSPLIT v1` (`7.74 GiB`, равномерные `4.50 bpw`) немного компактнее `Q4_K_M` (`8.38 GiB`, `~4.85 bpw` со смешанными `Q6_K`-тензорами).

## Лицензия

[MIT License](LICENSE)
