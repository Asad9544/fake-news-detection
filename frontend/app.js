const $ = (id) => document.getElementById(id);

let loadedSamples = [];

async function fetchSamples() {
  const res = await fetch("/api/samples");
  const data = await res.json();
  loadedSamples = data.samples || [];
  const bar = $("sampleBar");
  loadedSamples.forEach((s, idx) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = `chip-btn ${s.true_label.toLowerCase()}`;
    btn.textContent = `${s.true_label} #${idx + 1} (${s.category})`;
    btn.addEventListener("click", () => {
      $("articleTitle").value = s.title;
      $("articleText").value = s.text;
      classifyCurrent();
    });
    bar.appendChild(btn);
  });

  if (loadedSamples.length > 0) {
    $("articleTitle").value = loadedSamples[0].title;
    $("articleText").value = loadedSamples[0].text;
  }
}

async function classifyCurrent() {
  $("errorMsg").textContent = "";
  const title = $("articleTitle").value.trim();
  const text = $("articleText").value.trim();
  const model = $("modelSelect").value;
  if (!title && !text) {
    $("errorMsg").textContent = "Please enter an article headline or body text.";
    return;
  }

  const res = await fetch("/api/predict", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ title, text, model, save_history: true }),
  });
  const data = await res.json();
  if (!res.ok) {
    $("errorMsg").textContent = data.error || "Classification failed.";
    return;
  }
  renderPrediction(data);
  loadHistory();
}

function renderPrediction(data) {
  const card = $("verdictCard");
  card.classList.remove("is-real", "is-fake");
  card.classList.add(data.label === "Fake" ? "is-fake" : "is-real");

  $("verdictLabel").textContent = data.label === "Fake" ? "LIKELY FAKE" : "REAL NEWS";
  $("verdictLabel").style.color = data.label === "Fake" ? "#fb7185" : "#34d399";
  $("verdictConf").textContent = `${data.confidence}%`;
  $("modelBadge").textContent = data.model_used;

  $("realProbText").textContent = `Real: ${data.real_probability}%`;
  $("fakeProbText").textContent = `Fake: ${data.fake_probability}%`;
  $("realBar").style.width = `${data.real_probability}%`;
  $("fakeBar").style.width = `${data.fake_probability}%`;

  const sigList = $("signalsList");
  sigList.innerHTML = "";
  (data.top_signals || []).forEach((sig) => {
    const row = document.createElement("div");
    row.className = "signal-row";
    const col = sig.direction === "Fake" ? "#fb7185" : "#34d399";
    row.innerHTML = `
      <strong>${sig.term}</strong>
      <span style="color:#94a3b8">TF-IDF ${sig.tfidf}</span>
      <span style="text-align:right;font-weight:700;color:${col}">→ ${sig.direction}</span>
    `;
    sigList.appendChild(row);
  });

  $("tokenCount").textContent = data.token_count;
  const tokBox = $("tokensBox");
  tokBox.innerHTML = "";
  (data.preprocessed_tokens || []).forEach((t) => {
    const span = document.createElement("span");
    span.className = "token-tag";
    span.textContent = t;
    tokBox.appendChild(span);
  });
}

async function loadHistory() {
  const res = await fetch("/api/history");
  const data = await res.json();
  const list = $("historyList");
  list.innerHTML = "";
  const items = data.history || [];
  if (!items.length) {
    list.innerHTML = `<p class="muted-label">No articles classified yet.</p>`;
    return;
  }
  items.slice(0, 9).forEach((item) => {
    const div = document.createElement("div");
    div.className = "history-item";
    const col = item.label === "Fake" ? "#fb7185" : "#34d399";
    div.innerHTML = `
      <div style="display:flex;justify-content:space-between;margin-bottom:4px;">
        <strong style="color:${col}">${item.label.toUpperCase()} (${item.confidence}%)</strong>
        <span style="color:#94a3b8">${item.model_used.replace("TF-IDF + ", "")}</span>
      </div>
      <div style="font-weight:600;margin-bottom:4px;">${item.title}</div>
      <div style="color:#94a3b8">${item.text_preview}</div>
    `;
    list.appendChild(div);
  });
}

async function loadMetrics() {
  const res = await fetch("/api/metrics");
  const data = await res.json();
  const lr = data.logistic_regression;
  $("kAcc").textContent = `${lr.accuracy}%`;
  $("kCv").textContent = `5-Fold CV: ${lr.cv_5fold_accuracy}%`;
  $("kPrec").textContent = `${lr.precision}%`;
  $("kRec").textContent = `${lr.recall}%`;
  $("kF1").textContent = `${lr.f1_score}%`;
  $("kVocab").textContent = `Vocab: ${data.dataset.vocab_size} n-grams • ${data.dataset.total_articles} articles`;
}

window.addEventListener("DOMContentLoaded", async () => {
  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".tab-btn").forEach((b) => b.classList.toggle("active", b === btn));
      document.querySelectorAll(".tab-panel").forEach((p) => p.classList.toggle("active", p.id === `tab-${btn.dataset.tab}`));
    });
  });

  $("predictBtn").addEventListener("click", classifyCurrent);
  $("clearBtn").addEventListener("click", () => {
    $("articleTitle").value = "";
    $("articleText").value = "";
  });
  $("clearHistoryBtn").addEventListener("click", async () => {
    await fetch("/api/history", { method: "DELETE" });
    loadHistory();
  });

  await fetchSamples();
  await loadMetrics();
  await classifyCurrent();
});
