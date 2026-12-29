# zipformer-rattle

A small, fast engine that runs [Zipformer2](https://arxiv.org/abs/2310.11230) transducer speech recognition models from [icefall](https://github.com/k2-fsa/icefall): sound in, text out. It needs no ONNX Runtime, no sherpa-onnx and no other library. One source in `src/` compiles for Linux, Windows, Android and browsers.

- **Small:** about 0.55 MB as an Android library and 0.3 MB as WebAssembly.
- **Fast:** 2.5 to 4 times as fast as sherpa-onnx on one thread in the measurements below, and it loads a model in about 10 ms.
- **Small models too:** an optional format brings a 66M parameter model from 73 MB of INT8 down to 29 MB, and one file can serve both whole recordings and live streams.

The source is in the dialect of Rust that [Rattle](https://github.com/anthropics/rattle), Anthropic's research language, also accepts. Rattle builds the x86-64 Linux program, and `rustc` builds the same files for everything else. The Rattle build is `--unproved`: the code carries no proofs of correctness.

## Quick start

With Rust 1.100, and Python with `onnx` and `numpy`:

```sh
./build.sh x86
curl -LO https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-streaming-zipformer-en-2023-06-26.tar.bz2
tar xf sherpa-onnx-streaming-zipformer-en-2023-06-26.tar.bz2
python tools/convert.py sherpa-onnx-streaming-zipformer-en-2023-06-26 build/en.zfr
build/zfr-x86 build/en.zfr --live sherpa-onnx-streaming-zipformer-en-2023-06-26/test_wavs/0.wav
# AFTER EARLY NIGHTFALL THE YELLOW LAMPS WOULD LIGHT UP HERE AND THERE THE SQUALID QUARTER OF THE BROTHELS
```

`--live` is for streaming models. Without it, use an offline one, such as `sherpa-onnx-zipformer-en-2023-06-26`. Sound is WAV at 16 kHz, or raw `f32` samples in a `.f32` file. Other options are `--beam N`, `--threads N`, `--times`, `--tail SECONDS`, `--repeat N` and `--phrases FILE`, with one on a line.

## Which models run

INT8 ONNX exports of icefall's Zipformer2 transducers with 80 mel bands and a stateless decoder with a context of 2 tokens, both offline and streaming. Tested with the two public English models above and with Hebrew models of the same shape. The public `small` and `large` models of the same date gave the text of sherpa-onnx too, on the computer and for whole recordings. CTC heads, the first Zipformer and models in float are not supported.

## Building

| For | Command | Makes | Compiler |
|---|---|---|---|
| Linux, x86-64 with AVX2 | `./build.sh rattle` | `build/zfr-rattle` | Rattle |
| Linux, x86-64, also with AVX-VNNI | `./build.sh x86` | `build/zfr-x86`, `build/zfr-x86-vnni`, and the libraries `build/zfr-avx2.so`, `build/zfr-vnni.so` | rustc |
| Windows, x86-64, the same two | `./build.sh windows`, or `build.ps1` on Windows | `build/zfr-avx2.dll`, `build/zfr-vnni.dll` | rustc |
| Browsers | `./build.sh wasm` | `build/zfr.wasm`, `build/zfr-relaxed.wasm`, and both with `-threads` | rustc |
| Android, arm64 with `dotprod` and `fp16` | `./build.sh android` | `build/libzfr.so` | rustc |
| Linux, arm64 with `dotprod` and `fp16` | `./build.sh arm` | `build/zfr-arm`, and `build/zfr-arm-neon`, which needs neither | rustc |

- **rustc:** built with 1.100.1. `std::simd` is unstable, so the script sets `RUSTC_BOOTSTRAP=1`, and other versions may need changes. Add the targets that you want: `rustup target add wasm32-unknown-unknown wasm32-wasip1-threads aarch64-linux-android aarch64-unknown-linux-musl`.
- **Windows:** the target is `x86_64-pc-windows-gnu`, and MSVC isn't needed. On Windows, `powershell -ExecutionPolicy Bypass -File build.ps1` links with the MinGW that rustup brings. From Linux, `./build.sh windows` needs the `mingw-w64` package. The DLLs need nothing but Windows 10 or later. A `.zfr` file is read into memory there, and not mapped.
- **Android:** set `ANDROID_NDK` to the NDK's folder (built with 27.1). The library is for processors with both features, which means most phones since 2018. An app can look for `HWCAP_ASIMDDP` and `HWCAP_ASIMDHP`, and have a second build with `+neon` alone for the rest. That one is much slower: 0.9 seconds for 14 seconds of speech on the fast cores of a Snapdragon 888, where this one takes 0.2, and 4.3 on its slow ones.
- **Rattle:** put the compiler at `.toolchain/rattle/rattle` and its standard library's sources (`rattle/library` in its repository) at `.toolchain/rattle/lib`. Built with commit `3237c1496`. The script runs it in a sandbox, so it also needs `bwrap`.

## Using it

- **C and Android:** `src/zfr.h`. `zfr_open(path, threads)` runs from the model's file itself, which must not change meanwhile: to replace a model, write a new file and move it into place. Threads may share an engine, with a stream for each, which is also how to transcribe a long recording in parallel.
- **Python, on Windows and Linux:** `python/zfr.py` calls the library through `ctypes`, and picks the AVX-VNNI build where the processor has it.
- **More than the text:** after `zfr_detail`, `zfr_paths` also gives the paths that left the beam or came second, for alternatives to words, and for each token when it was emitted and how sure the model was of it. `zfr_score` tells how well given texts fit a part of the sound. The text stays the same.
- **More alternatives:** `zfr_distinct` keeps the beam full of different texts, where the usual search may have fewer once it merges those that are equal. The text may then differ from that of a plain `zfr_stream`.
- **Names and other phrases to prefer:** `zfr_phrases` takes a list, and `zfr_prefer` gives it to a stream. The search then leans towards them where the sound allows it. Below is what it does.
- **A search of your own:** `zfr_encode`, `zfr_decoder` and `zfr_joiner` run the parts of the model one at a time.
- **Browser:** `web/zfr.js` picks the right `.wasm` file. Run it in a worker. On a page with `crossOriginIsolated` it uses up to 4 threads, and otherwise one. Tested in Chromium and node, and not yet in Safari.
- **A GPU in the browser:** `web/gpu.js` runs the encoder of whole recordings with WebGPU, but only of their last 20 seconds: what is before those the processor encodes while the sound arrives. `Gpu.load` compares it with the processor on ten seconds of sound, and gives nothing if it is slower or inexact there. Loading takes one to three seconds, in which the engine can already transcribe on the processor. Live streams stay there, since their chunks are too small to gain. Measured in node with Dawn on an Intel GPU, and in Chromium only with a GPU in software.
- **Threads for one stream:** `--threads N`, or `threads` of `zfr_stream`. The text is the same with any number.

```python
z = Zfr('model.zfr')
r = z.search(np.concatenate([samples, np.zeros(8000)]))  # with half a second of silence
tokens, steps, sure = r.path(0)                          # the text's; r.path(1) and on are the others
z.score(r, 10, 20, (-1, 0), [[5, 7], [5, 9]])            # log P(steps 10 to 19 | tokens) of each
```

```js
const engine = await Zfr.load(await fetch('model.zfp'), wasm => fetch(wasm))
const stream = engine.stream(4, true) // a beam of 4, live
stream.push(samples); console.log(stream.text); stream.finish(); stream.end()

const gpu = await Gpu.load(engine) // undefined if it wouldn't help
const whole = engine.stream()
whole.push(samples); await whole.finish(gpu); console.log(whole.text); whole.end()
```

## Phrases to prefer

A path of the search gains for each letter of a phrase that it writes, and gives it back if it goes on to something else. Phrases are compared by letters, so there is no need to split them into the model's tokens, and names match after Hebrew's prefixes (ו, ל, ש and so on) without a copy for each. Paths in the middle of a phrase get places of their own in the beam, so that they don't push out others.

Names in Hebrew podcasts and news, and other recordings of the same kind, with a beam of 4 and whole recordings. The lists have the 72 names of the recordings and others made up:

| | 85 full names right | Word errors there | Word errors in 150 recordings without them |
|---|---|---|---|
| No list | 66 | 8.55 | 7.00 |
| 402 names | 83 | 6.34 | 7.07 |
| 5,000 names | 83 | 6.15 | 7.07 |

On 175 dictations, a list of 5,000 made up names changed about 1% of the words, for the better as often as for the worse. It takes 5 ms and 2.5 MB to prepare, and adds 4 to 6% to the time on a phone. Of two names on the list that sound the same, either may come out.

## Who speaks when

[diarization-rust](https://github.com/ttv20/diarization-rust) is a second engine over the same kernels: sound in, spans with their speakers out.

## Model files

**`.zfr`, to run from.** `tools/convert.py` writes the weights in the order in which the processor reads them, so the engine neither sorts nor copies anything. Only the Rattle build and plain WebAssembly swap pairs in memory. One file fits all of them.

**Two modes in one file.** An offline and a streaming export of the same model differ only in the output layer: `python tools/convert.py OFFLINE STREAMING both.zfr`, and `--live` chooses. This is only for exports of the same training run.

**`.zfp`, to download.** Some 40% of the size:

```sh
./build.sh calibrate && python tools/shrink.py model.zfr model.zfp calibration/*.wav   # needs scipy, and AVX-VNNI
```

It rounds weights in coarser steps with GPTQ, spends smaller steps on the layers that the words depend on more, and packs the result with a range coder (rANS). It takes some 20 minutes of speech, without texts. The engine opens a `.zfp` in memory as it loads, or once to a file with `zfr --unpack model.zfp model.zfr` (`zfr_unpack` in C). It still computes in INT8, so transcription is as fast as before.

What that costs, as word error rates of a 66M Hebrew model on 9 hours of speech (74,582 words) that had no part in choosing the method. Differences are within about ±0.1:

| | File, both modes | Whole recordings | Live |
|---|---|---|---|
| INT8 | 73.3 MB | 11.33 | 11.91 |
| **`--step 0.10`, the default** | **29.0 MB** | 11.45 | 11.99 |
| `--step 0.14` | 25.3 MB | 11.52 | 12.10 |
| `--step 0.18` | 22.7 MB | 11.69 | 12.38 |
| `--step 0.22` | 20.7 MB | 11.82 | 12.43 |
| Plain 4-bit GPTQ, for comparison | about 35 MB | 11.57 | 12.10 |

The step for each layer was tuned on that model. On the public English models I only checked that the small files work.

**A second model of the same family.** Two models that were trained from the same weights have the same codes in most places, so that whoever has one of them needs little more for the other. `tools/over.py` makes such a file. The Hebrew dictation model goes from 29.1 MB to 9.4 MB over the general one, without any loss: both files unpack to the same bytes.

```sh
python tools/over.py base.zfr model.zfp small.zfp                # base.zfr is what the other model's .zfp unpacks to
build/zfr-x86 --unpack small.zfp model.zfr base.zfp              # or base.zfr
```

In C that is `zfr_unpack_over`, or `zfr_load_over` from memory, and in the browser the last argument of `Zfr.load`. There it takes twice as long to open, as both files are unpacked.

The formats are described in `tools/zfr.py` and `src/unpack.rs`.

## Speed

Milliseconds from sound to text for 17.1 seconds of speech, with a beam of 4, whole recording / live. The model is the Hebrew one, whose live chunks are 128 frames. Each number is the fastest of several rounds, for both engines.

| | Load | 1 thread | 2 | 4 |
|---|---|---|---|---|
| **Snapdragon 888** | 11 | 230 / 260 | 176 / 217 | 121 / 185 |
| sherpa-onnx 2.0.3 | 2001 | 850 / 1088 | 659 / 987 | 606 / 1320 |
| **Core Ultra 5 325**, rustc with AVX-VNNI | 8 | 160 / 194 | 108 / 136 | 82 / 107 |
| Rattle | 49 | 259 / 295 | 152 / 183 | 107 / 139 |
| sherpa-onnx | 912 | 415 / 546 | 264 / 446 | 274 / 706 |
| **WebAssembly in node**, same computer | 355 | 328 / 352 | 192 / 222 | 130 / 162 |
| onnxruntime-web, only the encoder | | 844 | 485 | 313 |

Seconds of speech for each second of work, when several recordings share one model, with a thread for each:

| Recordings at once | 1 | 2 | 4 | 8 |
|---|---|---|---|---|
| **Snapdragon 888** | 68 / 57 | 99 / 87 | 135 / 123 | 159 / 140 |
| sherpa-onnx | 18 / 15 | 29 / 23 | 47 / 36 | 47 / 41 |
| **Core Ultra 5**, AVX-VNNI | 108 / 87 | 207 / 154 | 280 / 242 | 347 / 332 |
| sherpa-onnx | 41 / 29 | 74 / 51 | 102 / 82 | 125 / 107 |

The public English models on the Core Ultra 5, one thread, 16.7 seconds of speech:

| | AVX-VNNI | Rattle | sherpa-onnx |
|---|---|---|---|
| `zipformer-en-2023-06-26` | 169 | 264 | 427 |
| `streaming-zipformer-en-2023-06-26` | 350 | 496 | 1106 |

- Loading is with the file already in the system's cache: a `.zfr` file, but a `.zfp` file for WebAssembly.
- On the phone, a `.zfp` file opens in about 0.23 seconds on one thread, or unpacks once in 0.13 to 0.18 seconds, and over another model in 0.26.
- The computer was not idle, so its numbers are less steady. They are of the version before this one, except for the phone's. Side by side on a busier day, whole recordings with a `.zfp` file's model went from 286 to 217 ms with AVX2 alone, from 174 to 153 with AVX-VNNI and from 284 to 271 with Rattle, on one thread, and from 208 to 129, 127 to 92 and 192 to 166 on four.
- Memory while transcribing on the phone, whole recording / live: 28 / 15 MB, and 70 MB of the model file's pages that the system may drop. An engine keeps its buffers for the next recording until it is unloaded, which takes 3 to 8% off the time of one of up to 20 seconds on the computer and 1 to 4% on the phone. It keeps as many as streams have run at once. After 17 seconds of sound they are 32 MB on the computer, and after 20 seconds 21 MB on the phone, or 42 MB in the build for old ones.
- Whole recordings of more than 20 seconds are cut by the engine, at the quietest place of the last 8 seconds that it can choose from. Both sides of a cut are encoded with 2 seconds of the other, and one search goes on over the joined rows, so no text has to be merged. Six podcasts of 25 minutes had 8.9% word errors, as many as when they were cut at silences beforehand, 9.0% when cut every 28 seconds wherever that was, and 11.6% like that without the 2 seconds. The parts are encoded while the sound arrives, so little is left for `zfr_finish`: 0.2 to 0.3 seconds on one thread of the computer, for any length. Ten minutes that arrived in pieces took 55 MB besides the model, and no longer 0.9 GB, and some 10 seconds instead of 70. Where the speakers changed every ten seconds, whole sentences may still be lost.

## Tests

```sh
./build.sh test    # the phrases
# The features against torchaudio, and the encoder against ONNX Runtime
RUSTC_BOOTSTRAP=1 rustc -Zcrate-attr='feature(portable_simd)' -O -C target-cpu=x86-64-v3 --edition 2024 -o build/dump tests/dump.rs
build/dump model.zfr sound.f32 build/d && python tests/parity.py BUNDLE_FOLDER sound.f32 build/d
```

`tests/wer.py` compares word error rates with sherpa-onnx, `tests/abi.c` tests the C interface with two threads, and with a sound of more than 20 seconds also the cuts, `python tests/detail.py model.zfr sound.f32` compares `zfr_paths` and `zfr_score`, with `zfr_distinct` and without, with a plain search in Python over the parts, for sounds of up to 19 seconds, and `tools/bench.py` measures speed. `node --no-enable-avx-vnni --no-enable-avx-vnni-int8 tools/wasm.mjs --threads 4 model.zfr sound.f32` runs as a browser does on a processor without AVX-VNNI.

The output is not bit for bit that of sherpa-onnx. Dynamic quantization turns any difference in rounding into a change of 2 to 4% in the encoder's output, and ONNX Runtime changes as much by itself when its input gets noise of 10⁻⁵. The converter also rounds the large convolutions at the input to INT8. The Rattle, AVX2 and AVX-VNNI builds give the same text. WebAssembly adds in a different order, so that a word may rarely differ.

The ARM build computes in floats of 16 bits between the INT8 layers, which takes about a fifth off its time on one thread and a third off its memory. That changes some texts and not how good they are: 13,781 errors became 13,776 in four runs over the 792 Hebrew test recordings of FLEURS (13,549 words), with two models, whole and live. Without `+fp16` it computes in 32 bits like the others.

The encoder on a GPU scales the inputs of its INT8 products row by row, and not all rows together, so that its texts differ in some words, too. On the same recordings, whole and with the two models, it made 6,670 errors and WebAssembly on the processor 6,651, which is within chance.

## Credits

The model architecture, its exports and the beam search are those of the [k2-fsa](https://github.com/k2-fsa) project: icefall and sherpa-onnx. Most of this code was written by Claude, Anthropic's AI model.

MIT license. Models have licenses of their own.
