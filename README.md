# BigAI

Run one language model across the PCs on your home network. When a model is too big for one PC,
BigAI borrows memory from another. It has a simple chat page and uses
[llama.cpp](https://github.com/ggml-org/llama.cpp) to run the models.

<p align="center"><img src="docs/demo.gif" width="560" alt="Connecting a laptop, picking a 22.4 GB model and running it across both PCs. Summarising a long text takes 110 seconds on the PC alone and 35 with the laptop."></p>

![The monitor, with a small test model split across two PCs](docs/screenshot.png)

## What to expect

A second PC helps with models that are **too big** for one PC. It isn't a way to speed up a model that
already fits, because the PCs take turns on every token. The app shows how much memory a model needs and
only suggests another PC when it's useful.

## Benchmarks

Qwen3.6-35B-A3B in two sizes, run through the app on two real PCs:

- **Main PC:** RTX 3050 6GB, Core i3-10100F, 16 GB RAM, SATA SSD
- **Helper:** laptop with a Core i5-7300U (no GPU used), 16 GB RAM, on the same home network

| Model | PCs | Load time | Reply speed, average (range) | Summarise a 630-token text |
|---|---|---|---|---|
| 13.7 GB (IQ3_S) | Main PC only | 47 s, 47 s | 10.8 tok/s (7.0-22.7) | 16 s, 10 s |
| 13.7 GB (IQ3_S) | Both | 77 s | 8.8 tok/s (8.4-9.0) | 15 s |
| 22.4 GB (Q4_K_XL) | Main PC only | 69 s | 3.9 tok/s (3.0-5.4) | 110 s |
| 22.4 GB (Q4_K_XL) | Both | 95 s, 98 s | 5.5 tok/s (4.2-7.9) | 34 s, 36 s |

- **The big model gains from the second PC.** It does run on one PC, but parts of it are read from the SSD
  over and over. With both, replies were about 40% faster and the long text took a third of the time.
- **The small model doesn't need it.** Alone, it started slowly and sped up as more of it reached memory.
- **The first load with a new helper takes longer**, because its part has to cross the network. That took
  about 6.5 minutes here with an earlier version. After that, the helper keeps a copy.

How it was measured: December 2026, llama.cpp b13368, 8192-token context, thinking off, the helper's copy
already in place. Each run answered three questions with replies of 44-126 tokens. Setups with two times were
run twice, the others once. Speed varied a lot between runs, so treat these as rough figures.

## Requirements

- 64-bit (x64) Linux or Windows
- Python 3.9 or newer, with no extra packages
- Optional: an NVIDIA GPU on Linux, with the CUDA 13 libraries installed. On Windows, BigAI doesn't use
  the GPU yet: it downloads the CPU version of the engine there.
- On Windows: Microsoft's [Visual C++ Redistributable](https://aka.ms/vs/17/release/vc_redist.x64.exe). BigAI tells you if it's missing.

## Getting started

1. Put `bigai.py` and `ui.html` in a folder on every PC, or clone this repo there.
2. Run the app on each one:

   ```
   python bigai.py
   ```

   The first run downloads the llama.cpp engine and checks its checksum. Then a page opens at
   `http://localhost:8800`.
3. PCs find each other. Press **Connect** on one and **Allow** on the other. They reconnect by themselves
   after a restart.
4. On **one** PC, press **Get more models**, download one and press **Start**. The other PC joins by itself, so don't start
   anything there. It shows who is running the model.

The **Monitor** tab shows how much of the model each PC holds, next to its memory and processor use.

Any PC can start a model, and only that PC needs the model file.

## Models

**Get more models** lists suggestions from 1.3 GB up and shows what fits in your free memory. You can also search
Hugging Face there, or paste a link to a model. BigAI leaves out models its engine can't run, and checks every
download's checksum. Models that need a Hugging Face account have to be downloaded by hand: put the `.gguf` file
in `models/`.

**Settings** on a model changes its context length, instructions, creativity (temperature), reply length and a
few sampling options. Empty fields use the model's own values. A longer context takes more memory, and the
page shows about how much.

Use `python bigai.py --no-browser` to start it without opening a page. You still need the
page on that PC to press Allow.

## If something doesn't work

- **PCs don't see each other:** allow TCP 48801-48802 and UDP 48800 in each PC's firewall, or add the PC
  by its address under **Add a PC**.
- **A model won't start:** look in `engine.log`, or in `lending.log` on the PC lending memory.
- **It's slow:** use a network cable rather than Wi-Fi, and close apps that use a lot of memory.

## Security

Only use BigAI on a network you trust.

- A PC lends nothing until someone presses **Allow** on it. **Disconnect** ends access.
- Connections are saved in `config.json`. It holds the keys, so don't share it.
- Traffic between PCs isn't encrypted, including the key sent when you first connect. While connected, a PC is
  recognised by its IP address.
- llama.cpp describes its RPC feature as experimental and insecure. BigAI keeps it on localhost and only
  lets connected PCs through, but a connected PC has full access to it.
- The chat page is only reachable from the PC it runs on.

## Status

This is an early version. It has been used on two real Linux PCs. The Windows version has only been tested
in a Windows 11 virtual machine with a very small model, both alone and sharing with a Linux PC.
The model downloads and settings are newer than that test, and haven't been tried on Windows or across two PCs yet.

## License

[MIT](LICENSE)
