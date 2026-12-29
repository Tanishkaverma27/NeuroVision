import React, { useState } from "react";
import { ChartNoAxesColumn, Database, Brain, Info } from "lucide-react";

const split = [
  ["Training", 176, "Learned patterns from these scans."],
  ["Validation", 38, "Used to choose when to stop training."],
  ["Testing", 39, "Used to compare the two trained models."],
];
const total = split.reduce((sum, row) => sum + row[1], 0);
const test = split[2][1];
const models = [
  { name: "MobileNetV2", correct: 35, loss: 0.2494 },
  { name: "Custom CNN", correct: 32, loss: 0.3266 },
];
const metrics = {
  Accuracy: {
    value: (m) => m.correct / test,
    format: (v) => (100 * v).toFixed(2) + "%",
    note: "Accuracy is the share of test images classified correctly. Higher is better.",
  },
  Errors: {
    value: (m) => test - m.correct,
    format: (v) => v + " of " + test,
    note: "Errors count images where the predicted class differed from the dataset label. Fewer is better.",
  },
  Loss: {
    value: (m) => m.loss,
    format: (v) => v.toFixed(4),
    note: "Test loss penalizes confident mistakes more heavily. Lower is better. Bars are relative to the larger loss.",
  },
};
export function Insights({ go }) {
  const [metric, set] = useState("Accuracy");
  const { value, format, note } = metrics[metric];
  const max =
    metric === "Accuracy"
      ? 1
      : metric === "Errors"
        ? test
        : Math.max(...models.map(value));
  return (
    <div className="insights">
      <div className="gridbox">
        <section className="panel">
          <h2>
            <ChartNoAxesColumn />
            Test results
          </h2>
          <div className="choices" role="group" aria-label="Comparison metric">
            {Object.keys(metrics).map((k) => (
              <button
                key={k}
                aria-pressed={metric === k}
                onClick={() => set(k)}
              >
                {k}
              </button>
            ))}
          </div>
          <div aria-live="polite">
            {models.map((m) => (
              <div key={m.name} className="measure">
                <div>
                  <b>{m.name}</b>
                  <strong>{format(value(m))}</strong>
                </div>
                <div className="bar">
                  <div style={{ width: (value(m) / max) * 100 + "%" }} />
                </div>
                {metric !== "Loss" && (
                  <small>
                    {m.correct} correct · {test - m.correct} incorrect
                  </small>
                )}
              </div>
            ))}
            <p>{note}</p>
          </div>
        </section>
        <section className="panel">
          <h2>
            <Database />
            Dataset split
          </h2>
          <strong>{total} labeled MRI images</strong>
          <div className="splitbar" aria-hidden="true">
            {split.map(([k, n]) => (
              <span key={k} style={{ flex: n }} />
            ))}
          </div>
          {split.map(([k, n, desc]) => (
            <div key={k} className="splitrow">
              <div>
                <b>{k}</b>
                <b>{n} images</b>
              </div>
              <small>{desc}</small>
            </div>
          ))}
        </section>
      </div>
      <section className="panel explanation">
        <h2>
          <Brain />
          Why we chose MobileNetV2
        </h2>
        <p>
          MobileNetV2 started with features learned from ImageNet. We trained a
          new classifier on MRI images. The custom CNN learned from scratch. On
          the same 39 test images, MobileNetV2 got three more answers right, a
          gain of 7.69 percentage points.
        </p>
        <p>
          The test set was small. We couldn’t verify whether images from the
          same patient appeared in different groups. These results describe one
          experiment.
        </p>
        <details open>
          <summary>Why don’t my uploads change the results?</summary>
          <p>
            These numbers come from the original Colab test. Each test image had
            a known label. Your uploads have predictions only, so the app can’t
            count them as right or wrong.
          </p>
          <button className="secondary" onClick={() => go(2)}>
            View session history
          </button>
        </details>
      </section>
    </div>
  );
}
export function About({ go, server }) {
  return (
    <div className="gridbox insights">
      <section className="panel">
        <h2>
          <Brain />
          How analysis works
        </h2>
        <p>
          NeuroVision uses MobileNetV2 to classify a single brain MRI slice. It
          resizes the image to 224 × 224 pixels and scales pixel values to the
          range from −1 to 1.
        </p>
        <p>
          A tumor score above 0.5 gives the label “Tumor”. Otherwise the label
          is “No tumor”. A score describes one prediction. Test accuracy
          measures how often predictions matched known labels across many
          images.
        </p>
        <button className="secondary" onClick={() => go(1)}>
          Explore model insights
        </button>
      </section>
      <section className="panel">
        <h2>
          <Info />
          Reading a result
        </h2>
        <p>
          Grad-CAM highlights areas that influenced the predicted class,
          including “No tumor”. The colors don’t identify tumor boundaries.
          Scores are uncalibrated and the model can also produce a prediction
          for an unrelated image.
        </p>
        <p>
          Use de-identified teaching images only.{" "}
          {server
            ? "Images are sent to FastAPI for processing."
            : "Images are processed in your browser."}{" "}
          History clears when you reload or close this tab.
        </p>
        <button className="primary" onClick={() => go(0)}>
          Analyze a scan
        </button>
      </section>
    </div>
  );
}
