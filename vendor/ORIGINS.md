# OpenPI source and changes

The bundled JAX model, training modules, policy server, WebSocket client and dependency lock are based on [Physical Intelligence OpenPI revision 215abfb](https://github.com/Physical-Intelligence/openpi/tree/215abfb217dbac7d5f1273282331b9b1866c0479). This project uses the training and normalization scripts. Parking-specific code lives in `parking/pi05_model.py`, `parking/visual_data.py` and `pi05_pipeline.py`.

See `openpi/LICENSE` and `openpi/LICENSE_GEMMA.txt`. Visual runs require a pretrained checkpoint and tokenizer. The bicycle benchmark runs offline once installed.

Local modifications include logging in `scripts/train.py`, timeouts and connection cleanup in the WebSocket client, and a 3 GB concurrent I/O budget in `src/openpi/models/model.py` and `src/openpi/training/checkpoints.py` to limit peak host memory during checkpoint loading. Orbax can exceed this budget for a single large array.

The WebSocket server serializes inference requests in a worker thread so the event loop can respond to keepalive messages during JAX compilation.
The Windows policy launcher enables OPENPI_SERIAL_RESTORE. The policy loader transfers the checkpoint in blocks of up to 32 MiB and reconstructs the original tensors on the GPU.
