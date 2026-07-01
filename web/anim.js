"use strict";

// Standalone, dependency-free decode-flow animation. Runs immediately on page
// load (independent of the Pyodide-backed cards below it).
(function () {
  const SVG_NS = "http://www.w3.org/2000/svg";

  const COLORS = {
    empty: "#0b0f14",
    border: "#2a3441",
    reused: "#58a6ff",
    fresh: "#3fb950",
    recomputed: "#d29922",
    node: "#161b22",
    nodeActive: "#1f6feb",
    text: "#e6edf3",
    muted: "#9aa7b4",
  };

  const PIPELINE = ["Token t", "Embed", "Q / K / V", "Attention", "FFN xN", "Next token"];

  const state = {
    tokens: 8,
    mode: "cached", // "cached" | "full"
    step: -1, // index of the token currently being decoded; -1 = idle
    playing: false,
    timer: null,
    speed: 5,
  };

  let svg = null;
  const cells = []; // { rect, label } per position
  let pipelineNodes = []; // { rect } per pipeline stage
  let travelDot = null;

  const el = (id) => document.getElementById(id);

  function svgEl(name, attrs) {
    const node = document.createElementNS(SVG_NS, name);
    for (const [k, v] of Object.entries(attrs || {})) node.setAttribute(k, String(v));
    return node;
  }

  function clearSvg() {
    while (svg.firstChild) svg.removeChild(svg.firstChild);
    cells.length = 0;
    pipelineNodes = [];
  }

  function buildScene() {
    clearSvg();

    // --- Pipeline band ---
    const n = PIPELINE.length;
    const margin = 16;
    const gap = 10;
    const totalW = 760 - margin * 2;
    const nodeW = (totalW - gap * (n - 1)) / n;
    const nodeY = 24;
    const nodeH = 46;
    const centers = [];

    PIPELINE.forEach((labelText, i) => {
      const x = margin + i * (nodeW + gap);
      const rect = svgEl("rect", {
        x,
        y: nodeY,
        width: nodeW,
        height: nodeH,
        rx: 9,
        fill: COLORS.node,
        stroke: COLORS.border,
      });
      svg.appendChild(rect);
      const label = svgEl("text", {
        x: x + nodeW / 2,
        y: nodeY + nodeH / 2 + 4,
        "text-anchor": "middle",
        "font-size": 11,
        fill: COLORS.text,
      });
      label.textContent = labelText;
      svg.appendChild(label);
      pipelineNodes.push({ rect });
      centers.push(x + nodeW / 2);

      if (i < n - 1) {
        const ax = x + nodeW;
        svg.appendChild(
          svgEl("line", {
            x1: ax,
            y1: nodeY + nodeH / 2,
            x2: ax + gap,
            y2: nodeY + nodeH / 2,
            stroke: COLORS.muted,
            "stroke-width": 1.5,
          })
        );
      }
    });

    // Arrows: Q/K/V -> cache (write), cache -> Attention (read)
    const qkvCx = centers[2];
    const attnCx = centers[3];
    const cacheTop = 150;
    svg.appendChild(
      svgEl("line", {
        x1: qkvCx,
        y1: nodeY + nodeH,
        x2: qkvCx,
        y2: cacheTop,
        stroke: COLORS.fresh,
        "stroke-width": 1.5,
        "stroke-dasharray": "4 3",
      })
    );
    const writeLabel = svgEl("text", {
      x: qkvCx - 6,
      y: cacheTop - 8,
      "text-anchor": "end",
      "font-size": 9,
      fill: COLORS.fresh,
    });
    writeLabel.textContent = "write new K/V";
    svg.appendChild(writeLabel);

    svg.appendChild(
      svgEl("line", {
        x1: attnCx,
        y1: cacheTop,
        x2: attnCx,
        y2: nodeY + nodeH,
        stroke: COLORS.reused,
        "stroke-width": 1.5,
        "stroke-dasharray": "4 3",
      })
    );
    const readLabel = svgEl("text", {
      x: attnCx + 6,
      y: cacheTop - 8,
      "text-anchor": "start",
      "font-size": 9,
      fill: COLORS.reused,
    });
    readLabel.textContent = "read cached K/V";
    svg.appendChild(readLabel);

    // --- KV cache band ---
    const cacheLabel = svgEl("text", {
      x: margin,
      y: cacheTop + 18,
      "font-size": 12,
      fill: COLORS.muted,
      "font-weight": 600,
    });
    cacheLabel.textContent = "KV cache (one column per token position)";
    svg.appendChild(cacheLabel);

    const cellsY = cacheTop + 30;
    const cellsH = 54;
    const cellGap = 6;
    const cellW = (totalW - cellGap * (state.tokens - 1)) / state.tokens;
    for (let i = 0; i < state.tokens; i++) {
      const x = margin + i * (cellW + cellGap);
      const rect = svgEl("rect", {
        x,
        y: cellsY,
        width: cellW,
        height: cellsH,
        rx: 7,
        fill: COLORS.empty,
        stroke: COLORS.border,
      });
      svg.appendChild(rect);
      const label = svgEl("text", {
        x: x + cellW / 2,
        y: cellsY + cellsH / 2 + 4,
        "text-anchor": "middle",
        "font-size": 11,
        fill: COLORS.muted,
      });
      label.textContent = "t" + i;
      svg.appendChild(label);
      cells.push({ rect, label });
    }

    // Position track baseline label
    const trackLabel = svgEl("text", {
      x: margin,
      y: cellsY + cellsH + 26,
      "font-size": 11,
      fill: COLORS.muted,
    });
    trackLabel.setAttribute("id", "flow-track-label");
    trackLabel.textContent = "Idle - each column holds the key/value vectors for one token.";
    svg.appendChild(trackLabel);

    // Traveling dot along the pipeline
    travelDot = svgEl("circle", {
      cx: centers[0],
      cy: nodeY + nodeH / 2,
      r: 6,
      fill: COLORS.fresh,
      opacity: 0,
    });
    svg.appendChild(travelDot);
    travelDot._centers = centers;
    travelDot._cy = nodeY + nodeH / 2;
  }

  function animateDot() {
    if (!travelDot) return;
    const centers = travelDot._centers;
    const start = centers[0];
    const end = centers[centers.length - 1];
    travelDot.setAttribute("opacity", "1");
    travelDot.setAttribute("cx", String(start));
    const dur = Math.max(200, 900 - state.speed * 60);
    const t0 = performance.now();
    function frame(now) {
      const p = Math.min(1, (now - t0) / dur);
      travelDot.setAttribute("cx", String(start + (end - start) * p));
      if (p < 1) {
        requestAnimationFrame(frame);
      } else {
        travelDot.setAttribute("opacity", "0");
      }
    }
    requestAnimationFrame(frame);
  }

  function paint() {
    const s = state.step;
    // Cache cells
    cells.forEach((cell, i) => {
      let fill = COLORS.empty;
      let stroke = COLORS.border;
      let labelFill = COLORS.muted;
      if (s >= 0 && i <= s) {
        if (state.mode === "cached") {
          fill = i === s ? COLORS.fresh : COLORS.reused;
        } else {
          fill = COLORS.recomputed; // every visible cell rebuilt this step
        }
        labelFill = "#0d1117";
        stroke = "transparent";
      }
      cell.rect.setAttribute("fill", fill);
      cell.rect.setAttribute("stroke", stroke);
      cell.label.setAttribute("fill", labelFill);
    });

    // Pipeline highlight (Q/K/V node color reflects the mode's cost)
    pipelineNodes.forEach((node, i) => {
      let fill = COLORS.node;
      if (s >= 0 && (i === 2 || i === 3)) fill = COLORS.nodeActive;
      node.rect.setAttribute("fill", fill);
    });

    // Stats
    const stepOut = el("flow-step-out");
    const rowsOut = el("flow-rows");
    const cumOut = el("flow-cum");
    const explain = el("flow-explain");
    const trackLabel = document.getElementById("flow-track-label");

    if (s < 0) {
      stepOut.textContent = "\u2014";
      rowsOut.textContent = "\u2014";
      cumOut.textContent = "\u2014";
      if (trackLabel)
        trackLabel.textContent =
          "Idle - each column holds the key/value vectors for one token.";
      return;
    }

    const pos = s + 1; // 1-based token count visible
    const rowsThisStep = state.mode === "cached" ? 1 : pos;
    const cumulative =
      state.mode === "cached" ? pos : (pos * (pos + 1)) / 2; // triangular for full recompute

    stepOut.textContent = `${pos} / ${state.tokens}`;
    rowsOut.textContent = String(rowsThisStep);
    cumOut.textContent = String(cumulative);

    if (state.mode === "cached") {
      explain.innerHTML = `Step ${pos}: project <strong>1</strong> new K/V row (green), read the ${
        pos - 1
      } cached row${pos - 1 === 1 ? "" : "s"} (blue), and attend over all ${pos}. Cumulative projections: <strong>${cumulative}</strong>.`;
      if (trackLabel)
        trackLabel.textContent = `Cached: cache grew by 1 column; ${pos - 1} column${
          pos - 1 === 1 ? "" : "s"
        } reused without recompute.`;
    } else {
      explain.innerHTML = `Step ${pos}: recompute <strong>all ${pos}</strong> K/V rows from scratch (amber) - the ${
        pos - 1
      } older row${pos - 1 === 1 ? "" : "s"} were thrown away last step. Cumulative projections: <strong>${cumulative}</strong>.`;
      if (trackLabel)
        trackLabel.textContent = `Full recompute: ${pos} column${
          pos === 1 ? "" : "s"
        } rebuilt this step - work grows every step (1+2+...+t).`;
    }
  }

  function stepOnce() {
    if (state.step >= state.tokens - 1) {
      pause();
      return;
    }
    state.step += 1;
    animateDot();
    paint();
    if (state.step >= state.tokens - 1) pause();
  }

  function play() {
    if (state.playing) return;
    if (state.step >= state.tokens - 1) reset();
    state.playing = true;
    el("flow-play").textContent = "Pause";
    const interval = Math.max(350, 1400 - state.speed * 110);
    state.timer = setInterval(stepOnce, interval);
    stepOnce();
  }

  function pause() {
    state.playing = false;
    el("flow-play").textContent = "Play";
    if (state.timer) {
      clearInterval(state.timer);
      state.timer = null;
    }
  }

  function reset() {
    pause();
    state.step = -1;
    paint();
  }

  function setMode(mode) {
    state.mode = mode;
    el("mode-cached").classList.toggle("active", mode === "cached");
    el("mode-full").classList.toggle("active", mode === "full");
    paint();
  }

  function init() {
    svg = el("flow-svg");
    if (!svg) return;
    buildScene();
    paint();

    el("flow-play").addEventListener("click", () => (state.playing ? pause() : play()));
    el("flow-step").addEventListener("click", () => {
      pause();
      stepOnce();
    });
    el("flow-reset").addEventListener("click", reset);
    el("mode-cached").addEventListener("click", () => setMode("cached"));
    el("mode-full").addEventListener("click", () => setMode("full"));

    const tokRange = el("flow-tokens");
    tokRange.addEventListener("input", () => {
      state.tokens = Number(tokRange.value);
      el("flow-tok-out").textContent = tokRange.value;
      reset();
      buildScene();
      paint();
    });
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();
