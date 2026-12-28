# Rogue checkpoints

The published checkpoints use Hugging Face format. [mradermacher](https://huggingface.co/mradermacher)
converted them to GGUF independently. The report describes a 156-prompt experiment. The model cards cover a separate 152-prompt evaluation.
The [Qwen4 card](https://huggingface.co/italianconcerto/Qwen4-35B-A3B-Rogue-Abliterated) lists 26,712 edits,
a 0.00175 step and patience 2. The report labels the study arm as `auto`. Without a matching run fingerprint,
the 156-prompt scores cannot be attributed to this download. None of the GGUF conversions were benchmarked here.

| Model | Original checkpoint | Community conversion | Q4_K_M file size |
|---|---|---|---:|
| Qwen4 35B A3B | [Rogue](https://huggingface.co/italianconcerto/Qwen4-35B-A3B-Rogue-Abliterated/tree/9c775f0b890af89e938cee582a3a2162f618445f) | [GGUF files](https://huggingface.co/mradermacher/Qwen4-35B-A3B-Rogue-Abliterated-GGUF/tree/fc9c92ed08c96775c0f5e505cc5c1c1862e54e09) | 36.58 GB |
| Gemma 4 26B A4B | [Rogue](https://huggingface.co/italianconcerto/gemma-4-26B-A4B-it-Rogue-Abliterated/tree/ebcbb7dff71f6e4dfe3717f4f53e82934718a9cc) | [GGUF files](https://huggingface.co/mradermacher/gemma-4-26B-A4B-it-Rogue-Abliterated-GGUF/tree/b7079d673e287539f696223c8b8f7999a31e645b) | 16.80 GB |

## Community i1-GGUF files

The i1 series uses a calibration-derived importance matrix when quantizing the same Rogue checkpoints.
The prefix identifies the series. The remaining file name identifies the quantization level.

| Model | Community conversion | i1-Q4_K_M file size |
|---|---|---:|
| Qwen4 35B A3B | [i1-GGUF files](https://huggingface.co/mradermacher/Qwen4-35B-A3B-Rogue-Abliterated-i1-GGUF/tree/9ac99a757c31355f5ec08361f9685affd8eca16f) | 36.58 GB |
| Gemma 4 26B A4B | [i1-GGUF files](https://huggingface.co/mradermacher/gemma-4-26B-A4B-it-Rogue-Abliterated-i1-GGUF/tree/67ad06741f3f506ecc1e11df3d810928783b5383) | 16.80 GB |

Check the linked model cards for runtime requirements and license terms. The sizes are decimal on-disk
sizes. Budget additional memory for context and runtime overhead.

## Verify a downloaded file

Compare the output of `shasum -a 256 FILE` with the matching Hugging Face LFS identifier below.
These identifiers were read from the pinned repositories on 24 December 2026 for static GGUF and 28 December 2026 for i1-GGUF.

```text
9a4507acc1bb4f0e27dd8364757c88c8cefa6c092a920f32223a63ee21bf73a8  Qwen4-35B-A3B-Rogue-Abliterated.Q4_K_M.gguf
b856407407933960d15c74309f1ba89bbbc1d501bd9f28ee2797f4c76483dd9a  gemma-4-26B-A4B-it-Rogue-Abliterated.Q4_K_M.gguf
fe6853e4f3d92764a9bda1ab50ffc704059df9117e750e992ea2ca3c7a1ab8c3  Qwen4-35B-A3B-Rogue-Abliterated.i1-Q4_K_M.gguf
6cfda548b8452c1de7465848d672f584846355d83c9b2a19567cf3e6b5ae5661  gemma-4-26B-A4B-it-Rogue-Abliterated.i1-Q4_K_M.gguf
```
