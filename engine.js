import * as tf from "@tensorflow/tfjs";
import { unzipSync, strFromU8 } from "fflate";
import h5wasm from "h5wasm";

// Only interpret the fixed set of operations used in the notebook. No Python or custom code.
export async function loadCheckpoint(bytes) {
  const files = unzipSync(bytes, {
    filter: (f) =>
      ["config.json", "model.weights.h5"].includes(f.name) &&
      f.originalSize < 64000000,
  });
  const layers = JSON.parse(strFromU8(files["config.json"])).config.layers;
  const base = layers.find((x) => x.class_name === "Functional")?.config;
  const scale = layers.find((x) => x.class_name === "Rescaling")?.config;
  if (
    !base ||
    base.layers.length !== 154 ||
    Math.abs(scale?.scale - 1 / 127.5) > 1e-7 ||
    scale?.offset !== -1 ||
    layers
      .slice(-4)
      .map((l) => l.class_name)
      .join() !== "GlobalAveragePooling2D,Dense,Dropout,Dense" ||
    layers.at(-1).config.activation !== "sigmoid" ||
    layers.at(-3).config.activation !== "relu"
  )
    throw Error("Architecture mismatch");
  await tf.ready();
  const { FS } = await h5wasm.ready;
  FS.writeFile("weights.h5", files["model.weights.h5"]);
  const file = new h5wasm.File("weights.h5", "r");
  const tensors = [],
    counts = {};
  function weights(path, n) {
    return Array.from({ length: n }, (_, i) => {
      const d = file.get("layers/" + path + "/vars/" + i);
      const t = tf.tensor(d.value, d.shape);
      tensors.push(t);
      return t;
    });
  }
  const dispose = () => tf.dispose(tensors);
  try {
    const steps = base.layers.map(
      ({ class_name: type, config: c, inbound_nodes: nodes }) => {
        const key = {
          Conv2D: "conv2d",
          BatchNormalization: "batch_normalization",
          DepthwiseConv2D: "depthwise_conv2d",
        }[type];
        let w = [];
        if (key) {
          const idx = counts[key] || 0;
          counts[key] = idx + 1;
          w = weights(
            "functional/layers/" + key + (idx ? "_" + idx : ""),
            type === "BatchNormalization" ? 4 : 1,
          );
        }
        const parents = (nodes?.[0]?.args || [])
          .flat()
          .map((a) => a.config.keras_history[0]);
        return { type, c, w, parents };
      },
    );
    const [a, b] = weights("dense", 2),
      [d, e] = weights("dense_1", 2);
    if (a.shape.join() !== "1280,128" || d.shape.join() !== "128,1")
      throw Error("Head mismatch");
    const predict = (pixels, h, w) =>
      tf.tidy(() => {
        const input = tf.image
          .resizeBilinear(
            tf.tensor3d(pixels, [h, w, 3], "float32"),
            [224, 224],
            false,
            true,
          )
          .div(127.5)
          .sub(1)
          .expandDims();
        let x = input;
        const values = new Map();
        for (const { type, c, w, parents } of steps) {
          const v = values.get(parents[0]);
          switch (type) {
            case "InputLayer":
              x = input;
              break;
            case "Conv2D":
              x = tf.conv2d(v, w[0], c.strides, c.padding);
              break;
            case "DepthwiseConv2D":
              x = tf.depthwiseConv2d(v, w[0], c.strides, c.padding);
              break;
            case "BatchNormalization":
              x = tf.batchNorm(v, w[2], w[3], w[1], w[0], c.epsilon);
              break;
            case "ZeroPadding2D":
              x = tf.pad(v, [[0, 0], ...c.padding, [0, 0]]);
              break;
            case "ReLU":
              x = tf.relu6(v);
              break;
            case "Add":
              x = v.add(values.get(parents[1]));
              break;
            default:
              throw Error("Unknown layer");
          }
          values.set(c.name, x);
        }
        const hidden = x.mean([1, 2]).matMul(a).add(b).relu();
        const score = hidden.matMul(d).add(e).sigmoid().dataSync()[0];
        if (!Number.isFinite(score)) throw Error("Invalid score");
        // Gradient of predicted-class logit through the ReLU head and average pool.
        const gradient = a
          .matMul(hidden.greater(0).toFloat().transpose().mul(d))
          .reshape([1280])
          .mul(score > 0.5 ? 1 : -1);
        const map = x.mul(gradient).sum(3).relu();
        return {
          score,
          heat: Array.from(map.div(map.max().maximum(1e-12)).dataSync()),
        };
      });
    return { predict, dispose };
  } catch (err) {
    dispose();
    throw err;
  } finally {
    file.close();
    FS.unlink("weights.h5");
  }
}
