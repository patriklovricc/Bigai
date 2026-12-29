# BigAI

Run one language model across the PCs on your home network. When a model is too big for one PC,
BigAI borrows memory from another. It has a simple chat page and uses
[llama.cpp](https://github.com/ggml-org/llama.cpp) to run the models.

![The monitor, with a small test model split across two PCs](docs/screenshot.png)

## What to expect

Adding a PC lets you run **bigger** models, not faster ones. The PCs take turns on every token, so a
model that fits on one PC is usually fastest there. The app shows how much memory a model needs and
tells you when a second PC isn't worth it.

One example: Qwen3.6-35B-A3B (13.7 GB quant) ran at about 10-15 tokens per second on a single PC with
an RTX 3050 6GB, an i3-10100F and 16 GB of RAM. That is from two short replies, not a full benchmark.

## Requirements

- 64-bit (x64) Linux or Windows
- Python 3.9 or newer, with no extra packages
- Optional: an NVIDIA GPU on Linux, with the CUDA 13 libraries installed. Windows runs on the CPU only.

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
4. On **one** PC, pick a model, download it and press **Start**. The other PC joins by itself, so don't start
   anything there. It shows who is running the model.

The **Monitor** tab shows how much of the model each PC holds, next to its memory and processor use.

Any PC can start a model, and only that PC needs the model file. You can also put your own `.gguf`
files in `models/`.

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

This is an early version. An earlier build ran a 22.4 GB model across two real Linux PCs. The current
connection and monitor features have only been tested on a simulated network. The Windows version is untested.

## License

[MIT](LICENSE)
