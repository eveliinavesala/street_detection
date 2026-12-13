"use strict";

const form = document.getElementById("upload-form");
const fileInput = document.getElementById("file-input");
const previewWrap = document.getElementById("preview-wrap");
const preview = document.getElementById("preview");
const btn = document.getElementById("classify-btn");
const statusEl = document.getElementById("status");
const errorEl = document.getElementById("error");
const resultsEl = document.getElementById("results");

fileInput.addEventListener("change", () => {
  const file = fileInput.files[0];
  if (!file) return;
  preview.src = URL.createObjectURL(file);
  previewWrap.hidden = false;
  clearResults();
});

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  const file = fileInput.files[0];
  if (!file) return;

  setLoading(true);
  clearResults();

  try {
    const formData = new FormData();
    formData.append("file", file);
    const response = await fetch("/api/predict", { method: "POST", body: formData });
    if (!response.ok) {
      let detail = response.statusText;
      try {
        const err = await response.json();
        if (err.detail) detail = err.detail;
      } catch { /* ei JSONia */ }
      throw new Error(detail);
    }
    render(await response.json());
  } catch (err) {
    showError(err.message || "Tuntematon virhe.");
  } finally {
    setLoading(false);
  }
});

function setLoading(loading) {
  btn.disabled = loading;
  statusEl.textContent = loading ? "Luokitellaan..." : "";
}

function clearResults() {
  resultsEl.hidden = true;
  resultsEl.innerHTML = "";
  errorEl.hidden = true;
  errorEl.textContent = "";
}

function showError(message) {
  errorEl.textContent = "Virhe: " + message;
  errorEl.hidden = false;
}

function render(data) {
  const heading = document.createElement("h2");
  heading.textContent = `Todennäköisin: ${data.label} (${fmt(data.confidence)})`;
  resultsEl.appendChild(heading);

  for (const pred of data.predictions) {
    const row = document.createElement("div");
    row.className = "result-row";

    const label = document.createElement("span");
    label.className = "label";
    label.textContent = pred.label;

    const bar = document.createElement("div");
    bar.className = "bar";
    const fill = document.createElement("div");
    fill.className = "bar-fill";
    fill.style.width = `${pred.confidence * 100}%`;
    bar.appendChild(fill);

    const value = document.createElement("span");
    value.className = "value";
    value.textContent = (pred.confidence * 100).toFixed(1) + " %";

    row.append(label, bar, value);
    resultsEl.appendChild(row);
  }
  resultsEl.hidden = false;
}

function fmt(confidence) {
  return (confidence * 100).toFixed(1) + " %";
}
