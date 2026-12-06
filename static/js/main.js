(() => {
  const canvas = document.getElementById("canvas");
  const ctx = canvas.getContext("2d");
  const $ = id => document.getElementById(id);

  const brush = $("brush");
  const predictBtn = $("predictBtn");
  const errorEl = $("error");
  let drawing = false;
  let lastX = 0, lastY = 0;
  let requestId = 0;
  let timer;
  const undoStack = [];

  // ---------- canvas setup ----------
  function resetCanvas() {
    ctx.fillStyle = "#000";
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    ctx.strokeStyle = "#fff";
    ctx.lineCap = "round";
    ctx.lineJoin = "round";
    ctx.lineWidth = Number(brush.value);   // keep slider value after Clear
  }
  resetCanvas();

  function pos(e) {
    const r = canvas.getBoundingClientRect();
    return [(e.clientX - r.left) * (canvas.width / r.width),
            (e.clientY - r.top) * (canvas.height / r.height)];
  }

  function saveState() {
    undoStack.push(ctx.getImageData(0, 0, canvas.width, canvas.height));
    if (undoStack.length > 20) undoStack.shift();
  }

  canvas.addEventListener("pointerdown", e => {
    e.preventDefault();
    canvas.setPointerCapture(e.pointerId);
    saveState();
    drawing = true;
    [lastX, lastY] = pos(e);
    // draw a dot so a single tap leaves a mark
    ctx.beginPath();
    ctx.moveTo(lastX, lastY);
    ctx.lineTo(lastX + 0.01, lastY + 0.01);
    ctx.stroke();
  });
  canvas.addEventListener("pointermove", e => {
    if (!drawing) return;
    const [x, y] = pos(e);
    ctx.beginPath();
    ctx.moveTo(lastX, lastY);
    ctx.lineTo(x, y);
    ctx.stroke();
    [lastX, lastY] = [x, y];
  });
  const endStroke = () => {
    if (!drawing) return;
    drawing = false;
    if ($("liveMode").checked) {
      clearTimeout(timer);
      timer = setTimeout(predict, 300);
    }
  };
  canvas.addEventListener("pointerup", endStroke);
  canvas.addEventListener("pointercancel", endStroke);

  // ---------- controls ----------
  brush.addEventListener("input", () => {
    ctx.lineWidth = Number(brush.value);
    $("brushVal").textContent = brush.value;
  });
  $("undoBtn").onclick = () => {
    const s = undoStack.pop();
    if (s) ctx.putImageData(s, 0, 0);
  };
  $("clearBtn").onclick = () => {
    saveState();
    resetCanvas();
    renderResult(null);
    $("feedbackBox").hidden = true;
    showError("");
  };
  predictBtn.onclick = predict;

  document.addEventListener("keydown", e => {
    const t = e.target.tagName;
    if (t === "INPUT" && e.target.type !== "range" || t === "SELECT") return;
    if (e.key === "Enter") predict();
    if (e.key === "Escape") $("clearBtn").click();
    if (e.ctrlKey && e.key.toLowerCase() === "z") { e.preventDefault(); $("undoBtn").click(); }
  });

  // ---------- result bars ----------
  const bars = $("bars");
  bars.innerHTML = Array.from({ length: 10 }, (_, i) =>
    `<div class="bar" id="bar${i}"><span>${i}</span><div class="track"><div class="fill"></div></div><span class="pct">0%</span></div>`
  ).join("");

  function renderResult(data) {
    if (!data) {
      $("digit").textContent = "?";
      $("confidence").textContent = "Draw a digit and press Predict";
      for (let i = 0; i < 10; i++) {
        const b = $("bar" + i);
        b.classList.remove("top");
        b.querySelector(".fill").style.width = "0%";
        b.querySelector(".pct").textContent = "0%";
      }
      return;
    }
    $("digit").textContent = data.prediction;
    $("confidence").textContent =
      `Confidence ${(data.confidence * 100).toFixed(1)}% · ${data.model.toUpperCase()} model`;
    data.probabilities.forEach((p, i) => {
      const b = $("bar" + i);
      b.classList.toggle("top", i === data.prediction);
      b.querySelector(".fill").style.width = (p * 100).toFixed(1) + "%";
      b.querySelector(".pct").textContent = (p * 100).toFixed(1) + "%";
    });
  }

  function showError(msg) {
    errorEl.textContent = msg;
    errorEl.hidden = !msg;
  }

  function setLoading(on) {
    predictBtn.disabled = on;
    predictBtn.querySelector(".spinner").hidden = !on;
    predictBtn.querySelector(".label").textContent = on ? "Predicting..." : "Predict";
  }

  // ---------- predict ----------
  async function predict() {
    const select = $("modelSelect");
    if (!select.value) { showError("No trained model available. Run the training scripts first."); return; }
    const myId = ++requestId;
    setLoading(true);
    showError("");
    try {
      const res = await fetch("/api/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ image: canvas.toDataURL("image/png"), model: select.value }),
      });
      const data = await res.json();
      if (myId !== requestId) return;            // a newer request replaced this one
      if (!res.ok) {
        showError(data.error || "Prediction failed");
        return;
      }
      renderResult(data);
      addHistory(data);
      $("feedbackBox").hidden = false;
      $("fbMsg").textContent = "";
      $("correctLabel").value = "";
    } catch (err) {
      showError("Could not reach the server. Is Flask running?");
    } finally {
      if (myId === requestId) setLoading(false);
    }
  }

  // ---------- history ----------
  function loadHistory() {
    try { return JSON.parse(localStorage.getItem("history") || "[]"); } catch { return []; }
  }
  function addHistory(data) {
    const list = loadHistory();
    // small thumbnail so localStorage stays tiny
    const t = document.createElement("canvas");
    t.width = t.height = 56;
    t.getContext("2d").drawImage(canvas, 0, 0, 56, 56);
    list.unshift({
      digit: data.prediction,
      conf: (data.confidence * 100).toFixed(1),
      model: data.model,
      thumb: t.toDataURL("image/png"),
      time: new Date().toLocaleTimeString(),
    });
    try { localStorage.setItem("history", JSON.stringify(list.slice(0, 8))); } catch {}
    renderHistory();
  }
  function renderHistory() {
    $("history").innerHTML = loadHistory().map(h =>
      `<li><img src="${h.thumb}" width="36" height="36" alt="drawn digit"> <b>${h.digit}</b> (${h.conf}%) <small>${h.model ? h.model.toUpperCase() + " · " : ""}${h.time}</small></li>`
    ).join("");
  }
  $("clearHistory").onclick = () => {
    try { localStorage.removeItem("history"); } catch {}
    renderHistory();
  };
  renderHistory();

  // ---------- feedback ----------
  $("sendFeedback").onclick = async () => {
    const raw = $("correctLabel").value;
    const label = parseInt(raw, 10);
    const msg = $("fbMsg");
    if (raw === "" || isNaN(label) || label < 0 || label > 9) {
      msg.textContent = "Enter a digit between 0 and 9.";
      return;
    }
    try {
      const res = await fetch("/api/feedback", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ image: canvas.toDataURL("image/png"), label }),
      });
      const data = await res.json();
      msg.textContent = res.ok ? "Thanks! Saved for retraining." : (data.error || "Could not save feedback.");
    } catch {
      msg.textContent = "Could not reach the server.";
    }
  };
})();
