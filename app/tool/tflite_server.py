"""Server TFLite untuk tool/verify_hand_reader.dart (tes di laptop, bukan bagian aplikasi).

Komunikasi lewat file di <dir>: Dart menulis req.bin (int32 id model + float32 input), server
membalas resp.bin (float32 output). Rename dipakai supaya file tidak terbaca setengah jadi.
Pakai:  .venv-export\\Scripts\\python app\\tool\\tflite_server.py <dir> <detector.tflite> <classifier.tflite>
"""
import json
import os
import sys
import time

import numpy as np
from ai_edge_litert.interpreter import Interpreter

d, paths = sys.argv[1], sys.argv[2:]
models = []
for p in paths:
    it = Interpreter(model_path=p)
    it.allocate_tensors()
    models.append(it)
shapes = [[int(x) for x in m.get_output_details()[0]["shape"]] for m in models]
tmp = os.path.join(d, "ready.tmp")
with open(tmp, "w") as f:
    json.dump(shapes, f)
os.replace(tmp, os.path.join(d, "ready.json"))

req, resp = os.path.join(d, "req.bin"), os.path.join(d, "resp.bin")
while True:
    if os.path.exists(os.path.join(d, "stop")):
        break
    if not os.path.exists(req):
        time.sleep(0.001)
        continue
    try:  # Windows: file bisa masih dipegang proses Dart sesaat
        raw = open(req, "rb").read()
        os.remove(req)
    except PermissionError:
        time.sleep(0.005)
        continue
    mid = int(np.frombuffer(raw[:4], np.int32)[0])
    it = models[mid]
    inp = it.get_input_details()[0]
    x = np.frombuffer(raw[4:], np.float32).reshape(inp["shape"])
    it.set_tensor(inp["index"], x)
    it.invoke()
    y = it.get_tensor(it.get_output_details()[0]["index"]).astype(np.float32)
    with open(resp + ".tmp", "wb") as f:
        f.write(y.tobytes())
    for _ in range(1000):
        try:
            os.replace(resp + ".tmp", resp)
            break
        except PermissionError:
            time.sleep(0.005)
