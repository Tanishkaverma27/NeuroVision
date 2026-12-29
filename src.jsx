import React, { useState, useRef, useEffect } from "react";
import { createRoot } from "react-dom/client";
import {
  Brain,
  ScanLine,
  ChartNoAxesColumn,
  History,
  CircleHelp,
  CloudUpload,
  Activity,
  ShieldCheck,
  Cpu,
  X,
  FileImage,
  FlaskConical,
  FolderOpen,
  Scan,
  Printer,
  Layers,
  Trash2,
  Check,
  ImagePlus,
  LoaderCircle,
} from "lucide-react";
import "./style.css";
const pages = ["Analyze", "Performance", "History"],
  icons = [ScanLine, ChartNoAxesColumn, History];
const local = import.meta.env.VITE_INFERENCE === "api";
const fmt = (x) => (100 * x).toFixed(2) + "%";
function Wave() {
  return (
    <svg viewBox="0 0 300 96" className="wave" aria-hidden="true">
      <defs>
        <linearGradient id="stroke">
          <stop stopColor="#fff" />
          <stop offset=".5" stopColor="#6194ff" />
          <stop offset="1" stopColor="#fff" />
        </linearGradient>
      </defs>
      {Array.from({ length: 50 }, (_, i) => (
        <path
          key={i}
          d={"M" + i * 6 + " 44v8"}
          stroke="#d8e6ff"
          strokeWidth="1.5"
        />
      ))}
      <path
        d="M0 48H70 Q78 48 81 41T89 48T99 48H114 L121 28 132 75 145 6 157 89 169 33 179 53 187 46 194 48H212 Q218 30 224 48 H300"
        stroke="url(#stroke)"
        strokeWidth="2.4"
        fill="none"
        strokeLinejoin="round"
      />
    </svg>
  );
}
function Heat({ data }) {
  const ref = useRef();
  useEffect(() => {
    let c = ref.current.getContext("2d");
    data.forEach((v, i) => {
      c.fillStyle = "hsla(" + (1 - v) * 205 + ",100%,50%," + 0.8 * v + ")";
      c.fillRect(i % 7, Math.floor(i / 7), 1, 1);
    });
  }, [data]);
  return <canvas ref={ref} width="7" height="7" />;
}
function App() {
  const [page, setPage] = useState(0),
    [modal, show] = useState(false),
    [scan, setScan] = useState(null),
    [res, result] = useState(null),
    [error, err] = useState(""),
    [busy, wait] = useState(""),
    [drag, setDrag] = useState(false),
    [heat, toggle] = useState(false),
    [name, modelName] = useState(""),
    [history, log] = useState([]);
  const picker = useRef(),
    modelFile = useRef(),
    engine = useRef(),
    dialog = useRef();
  useEffect(() => {
    if (modal) dialog.current.showModal();
    else dialog.current.close();
  }, [modal]);
  useEffect(
    () => () => {
      if (scan) URL.revokeObjectURL(scan.url);
    },
    [scan],
  );
  function reset() {
    setScan(null);
    result(null);
    toggle(false);
    err("");
  }
  async function select(file) {
    if (!file || busy) return;
    reset();
    if (
      file.size > 10 * 1024 * 1024 ||
      !["image/png", "image/jpeg"].includes(file.type)
    )
      return err("Choose a JPG or PNG file up to 10 MB.");
    const url = URL.createObjectURL(file),
      img = new Image();
    img.src = url;
    wait("Opening scan");
    try {
      await img.decode();
      if (img.width * img.height > 16000000) throw Error();
      setScan({ file, url, img });
    } catch {
      URL.revokeObjectURL(url);
      err("Choose a readable JPG or PNG image up to 16 megapixels.");
    } finally {
      wait("");
    }
  }
  async function connect(file) {
    if (!file || busy) return;
    err("");
    wait("Loading model");
    try {
      if (!/\.keras$/i.test(file.name) || file.size > 64e6) throw Error();
      const { loadCheckpoint } = await import("./engine.js");
      const candidate = await loadCheckpoint(
        new Uint8Array(await file.arrayBuffer()),
      );
      engine.current?.dispose();
      engine.current = candidate;
      modelName(file.name);
      result(null);
      toggle(false);
    } catch {
      err(
        "Could not open this model. Select the original best_mobilenet.keras from your Colab notebook.",
      );
    } finally {
      wait("");
    }
  }
  async function analyze() {
    if (!scan || busy) return;
    if (!local && !name) return modelFile.current.click();
    wait("Analyzing scan");
    err("");
    try {
      let output;
      if (local) {
        const body = new FormData();
        body.append("file", scan.file);
        const reply = await fetch("/api/predict", { method: "POST", body });
        if (!reply.ok) throw Error();
        output = await reply.json();
      } else {
        const { img } = scan,
          c = document.createElement("canvas");
        c.width = img.naturalWidth;
        c.height = img.naturalHeight;
        const ctx = c.getContext("2d");
        ctx.drawImage(img, 0, 0);
        const rgba = ctx.getImageData(0, 0, c.width, c.height).data,
          rgb = new Uint8Array(c.width * c.height * 3);
        for (let i = 0, j = 0; i < rgba.length; i++)
          if (i % 4 !== 3) rgb[j++] = rgba[i];
        output = engine.current.predict(rgb, c.height, c.width);
      }
      let r = {
        ...output,
        label: output.score > 0.5 ? "Tumor" : "No tumor",
        time: new Date().toLocaleString(),
        model: name || "FastAPI",
      };
      result(r);
      log((items) => [r, ...items]);
    } catch {
      err(
        local
          ? "Check that FastAPI is running and the checkpoint is installed."
          : "Could not analyze this image. Check the model and try a smaller MRI image.",
      );
    } finally {
      wait("");
    }
  }
  return (
    <>
      <header>
        <div className="wrap top">
          <button className="brand" onClick={() => setPage(0)}>
            <Brain size={36} strokeWidth={2.1} />
            Neuro<span>Vision</span>
          </button>
          <nav>
            {pages.map((p, i) => {
              const Icon = icons[i];
              return (
                <button
                  className={page === i ? "active" : ""}
                  key={p}
                  onClick={() => setPage(i)}
                >
                  <Icon size={18} />
                  {p}
                </button>
              );
            })}
          </nav>
          <div className="tools">
            <span>
              <FlaskConical size={16} />
              Research only
            </span>
            <button aria-label="Help" onClick={() => show(true)}>
              <CircleHelp size={22} />
            </button>
          </div>
        </div>
      </header>
      <main className="wrap">
        <section className="hero">
          <div className="art" />
          <div className="copy">
            <div className="tag">
              <span />{" "}
              {
                ["Image classification", "Experiment results", "Session log"][
                  page
                ]
              }
            </div>
            <h1>
              {
                ["Brain MRI analysis", "Model performance", "Analysis history"][
                  page
                ]
              }
            </h1>
            <p>
              {
                [
                  "Upload a brain MRI scan to classify it with MobileNetV2.",
                  "Compare two models on the same 39 test images.",
                  "Review predictions made in this tab during your session.",
                ][page]
              }
            </p>
          </div>
        </section>
        {page === 0 ? (
          <>
            <div className="gridbox">
              <section className="panel">
                <h2>
                  <ScanLine />
                  Upload MRI scan
                </h2>
                <input
                  ref={picker}
                  hidden
                  type="file"
                  accept="image/jpeg,image/png"
                  onChange={(e) => {
                    select(e.target.files[0]);
                    e.target.value = "";
                  }}
                />
                <input
                  hidden
                  ref={modelFile}
                  type="file"
                  accept=".keras"
                  onChange={(e) => {
                    connect(e.target.files[0]);
                    e.target.value = "";
                  }}
                />
                {!scan ? (
                  <div
                    className={"drop " + (drag ? "drag" : "")}
                    onDragOver={(e) => {
                      e.preventDefault();
                      setDrag(true);
                    }}
                    onDragLeave={() => setDrag(false)}
                    onDrop={(e) => {
                      e.preventDefault();
                      setDrag(false);
                      select(e.dataTransfer.files[0]);
                    }}
                  >
                    <div className="bubble">
                      <CloudUpload size={32} strokeWidth={1.75} />
                    </div>
                    <strong>Drag and drop your MRI scan</strong>
                    <small>JPG or PNG · Up to 10 MB</small>
                    <button
                      disabled={!!busy}
                      className="primary"
                      onClick={() => picker.current.click()}
                    >
                      <FolderOpen size={18} />
                      Browse files
                    </button>
                  </div>
                ) : (
                  <>
                    <div className="viewer">
                      <div>
                        <img alt="Selected MRI" src={scan.url} />
                        {heat && res && <Heat data={res.heat} />}
                      </div>
                      <button
                        aria-label="Remove scan"
                        disabled={!!busy}
                        onClick={reset}
                      >
                        <X size={18} />
                      </button>
                    </div>
                    <div className="filename">
                      <FileImage size={17} />
                      <span>{scan.file.name}</span>
                      <button
                        onClick={() => picker.current.click()}
                        disabled={!!busy}
                      >
                        Replace
                      </button>
                    </div>
                  </>
                )}
                <div className="model">
                  <Cpu size={19} />
                  <b>MobileNetV2</b>
                  {local ? (
                    <small>Local API</small>
                  ) : (
                    <button
                      disabled={!!busy}
                      onClick={() => modelFile.current.click()}
                      title={name || "Choose best_mobilenet.keras"}
                    >
                      {name ? (
                        <>
                          <Check size={16} />
                          Change model
                        </>
                      ) : (
                        "Load model"
                      )}
                    </button>
                  )}
                </div>
                {error && (
                  <p className="error" role="alert">
                    {error}
                  </p>
                )}
                {scan && !name && !local && (
                  <small>
                    Load best_mobilenet.keras from Colab to enable analysis.
                  </small>
                )}
                {scan && (local || name) && !res && (
                  <button
                    disabled={!!busy}
                    className="primary w-full mt-4"
                    onClick={analyze}
                  >
                    <Scan size={18} />
                    Analyze scan
                  </button>
                )}
              </section>
              <section className="panel output" aria-live="polite">
                <h2>
                  <Activity />
                  Analysis results
                </h2>
                {res ? (
                  <div className="report">
                    <small>Predicted class</small>
                    <h3>{res.label}</h3>
                    {["Tumor", "No tumor"].map((label, i) => {
                      const n = i ? 1 - res.score : res.score;
                      return (
                        <div key={label} className="my-4">
                          <div className="flex justify-between">
                            {label} score <b>{fmt(n)}</b>
                          </div>
                          <div className="bar">
                            <div style={{ width: fmt(n) }} />
                          </div>
                        </div>
                      );
                    })}
                    <small>
                      Model scores are uncalibrated. Grad-CAM highlights areas
                      that influenced the classification.
                    </small>
                    <div className="flex flex-wrap gap-3 mt-5">
                      <button
                        className="secondary"
                        onClick={() => toggle(!heat)}
                      >
                        <Layers size={17} />
                        {heat ? "Hide" : "Show"} Grad-CAM
                      </button>
                      <button
                        className="secondary"
                        onClick={() => window.print()}
                      >
                        <Printer size={17} />
                        Print / PDF
                      </button>
                    </div>
                    <p className="mt-4 text-sm">
                      {res.time} · Research use only
                    </p>
                  </div>
                ) : (
                  <div className="empty">
                    {busy ? (
                      <LoaderCircle
                        size={40}
                        className="animate-spin text-blue-500 mb-6"
                      />
                    ) : (
                      <Wave />
                    )}
                    <strong>
                      {busy ||
                        (scan
                          ? name || local
                            ? "Ready to analyze"
                            : "Model required"
                          : "Awaiting scan")}
                    </strong>
                    <p>
                      {busy
                        ? "Please keep this tab open."
                        : scan
                          ? name || local
                            ? "Select Analyze scan to see the prediction."
                            : "Choose your MobileNetV2 checkpoint to continue."
                          : "Your prediction and class scores will appear here after analysis."}
                    </p>
                  </div>
                )}
              </section>
            </div>
            <aside>
              <ShieldCheck size={18} />
              {local
                ? "Scans are processed by your local FastAPI server."
                : "Scans and model files stay in your browser."}
            </aside>
          </>
        ) : page === 1 ? (
          <section className="panel">
            <h2>
              <ChartNoAxesColumn />
              Test accuracy
            </h2>
            {["MobileNetV2", "Custom CNN"].map((label, i) => (
              <div key={label} className="my-7">
                <div className="flex justify-between">
                  <b>{label}</b>
                  <b>{i ? "82.05%" : "89.74%"}</b>
                </div>
                <div className="bar">
                  <div
                    style={{
                      width: i ? "82.05%" : "89.74%",
                      background: i ? "#8fa6cd" : "",
                    }}
                  />
                </div>
                <small>
                  {i
                    ? "32 of 39 correct · Test loss 0.3266"
                    : "35 of 39 correct · Test loss 0.2494"}
                </small>
              </div>
            ))}
            <p>
              MobileNetV2 classified three more images correctly in the original
              Colab experiment. The split used 176 training, 38 validation and
              39 test images. Patient independence was not verified.
            </p>
            <small>
              These figures describe the original experiment. Loading a new
              checkpoint does not update them.
            </small>
          </section>
        ) : (
          <section className="panel">
            <h2>
              <History />
              This session
            </h2>
            {history.length ? (
              <>
                {history.map((r, i) => (
                  <div key={i} className="model flex-wrap">
                    <b>
                      {r.label} · {fmt(Math.max(r.score, 1 - r.score))}
                    </b>
                    <small>{r.time}</small>
                    <small>{r.model}</small>
                  </div>
                ))}
                <button className="secondary mt-6" onClick={() => log([])}>
                  <Trash2 size={17} />
                  Clear history
                </button>
              </>
            ) : (
              <div className="empty">
                <History size={40} className="mb-5 text-blue-400" />
                <strong>No analyses yet</strong>
                <p>Results appear here until you refresh or close this tab.</p>
                <button className="primary mt-5" onClick={() => setPage(0)}>
                  <ImagePlus size={18} />
                  Upload scan
                </button>
              </div>
            )}
          </section>
        )}
        <footer>
          Educational research prototype only. Do not use for medical diagnosis.
        </footer>
      </main>
      <dialog ref={dialog} onClose={() => show(false)}>
        <h2>
          Using NeuroVision
          <button
            className="ml-auto"
            aria-label="Close"
            onClick={() => show(false)}
          >
            <X />
          </button>
        </h2>
        <p>
          Use a de-identified brain MRI image from your test set. Choose a
          single JPG or PNG slice. The classifier cannot verify that the input
          is an MRI.
        </p>
        {!local && (
          <p>
            In Colab, open Files and download <b>best_mobilenet.keras</b>.
            Select Load model here and choose the trusted Keras 3 checkpoint
            from your MobileNetV2 notebook. Reload it each time you refresh the
            page.
          </p>
        )}
        <p>
          Choose Analyze scan. Scores above 0.5 for the tumor class produce the
          Tumor label. The overlay shows model attention and cannot establish a
          tumor boundary.
        </p>
        <p>
          Use Performance for the original experiment and History for results
          from this session.
        </p>
        <a
          href="/NeuroVision.zip"
          download
          className="text-blue-600 mt-5 block font-semibold"
        >
          Download project source (.zip)
        </a>
      </dialog>
    </>
  );
}
createRoot(document.getElementById("root")).render(<App />);
