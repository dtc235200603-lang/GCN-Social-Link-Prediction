const state = {
  dataset: "cora",
  modelView: "compare", // "compare" | "improved" | "baseline"
  topK: 10,
  datasetsMeta: {},
  lastPrediction: null,
  activeTargetId: null,
  cy: null,
  // Stage 3: Reports & Charts
  reportsData: null,
  reportDataset: "cora",
  figureFilter: "all",
  chartAucAp: null,
  chartGnnMetrics: null,
  // Stage 4: Custom Graph Upload
  customGraphId: null,
  customMeta: null,
  customCy: null,
  customLastData: null,
  customActiveTarget: null,
  exploreLayout: "concentric",
  customLayout: "concentric",
};

document.addEventListener("DOMContentLoaded", () => {
  initTabs();
  initExploreControls();
  initPairForm();
  initReportControls();
  initLightbox();
  initQuickGuideModal();
  initCustomUploadControls();
  initHistoryAndExportControls();
  bootstrapApp();
});

/* ============================================================
   1. NAVIGATION TABS
   ============================================================ */
function initTabs() {
  const buttons = document.querySelectorAll(".tab-btn");
  buttons.forEach((btn) => {
    btn.addEventListener("click", () => {
      const targetId = btn.dataset.tab;
      buttons.forEach((b) => {
        const isActive = b === btn;
        b.classList.toggle("active", isActive);
        b.setAttribute("aria-selected", String(isActive));
      });
      document.querySelectorAll(".tab-panel").forEach((panel) => {
        panel.classList.toggle("active", panel.id === targetId);
      });
      if (targetId === "tab-explore" && state.cy) {
        setTimeout(() => {
          state.cy.resize();
          state.cy.fit(undefined, 28);
        }, 50);
      }
      if (targetId === "tab-upload" && state.customCy) {
        setTimeout(() => {
          state.customCy.resize();
          state.customCy.fit(undefined, 28);
        }, 50);
      }
      if (targetId === "tab-reports") {
        ensureReportsLoaded();
      }
    });
  });
}

/* ============================================================
   2. BOOTSTRAP & HEALTH CHECK
   ============================================================ */
async function bootstrapApp() {
  const statusEl = document.getElementById("server-status-text");
  try {
    const healthRes = await fetch("/api/health");
    if (!healthRes.ok) throw new Error("Server chưa sẵn sàng");
    const health = await healthRes.json();
    statusEl.textContent = `FastAPI Online • ${health.device.toUpperCase()}`;

    await loadDatasetAndPresets(state.dataset);
    const presets = state.datasetsMeta[state.dataset]?.demo_presets || [];
    const initialNode = presets.length > 0 ? presets[0].node_id : 0;
    document.getElementById("node-id-input").value = initialNode;
    document.getElementById("pair-u").value = initialNode;
    await fetchNodePrediction(initialNode);
  } catch (err) {
    statusEl.textContent = "Mất kết nối FastAPI";
    showExploreError("Không thể kết nối tới Backend FastAPI. Hãy đảm bảo server đang chạy.");
  }
}

async function loadDatasetAndPresets(datasetKey) {
  setGraphLoading(true, `Đang nạp mô hình thật cho ${datasetKey === "cora" ? "Cora" : "SNAP Facebook"}...`);
  try {
    const res = await fetch(`/api/datasets?preload=${encodeURIComponent(datasetKey)}`);
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Không tải được danh sách dataset");

    data.datasets.forEach((ds) => {
      state.datasetsMeta[ds.key] = ds;
    });
    renderPresetButtons(datasetKey);
  } finally {
    setGraphLoading(false);
  }
}

function renderPresetButtons(datasetKey) {
  const container = document.getElementById("preset-buttons");
  const presets = state.datasetsMeta[datasetKey]?.demo_presets || [];
  if (!presets.length) {
    container.innerHTML = `<span class="muted-text">Không có nút mẫu</span>`;
    return;
  }
  container.innerHTML = presets
    .map(
      (p) => `
      <button class="preset-chip" data-node-id="${p.node_id}">
        ${p.label}: #${p.node_id} (bậc ${p.degree})
      </button>`
    )
    .join("");

  container.querySelectorAll(".preset-chip").forEach((chip) => {
    chip.addEventListener("click", () => {
      const nid = Number(chip.dataset.nodeId);
      document.getElementById("node-id-input").value = nid;
      document.getElementById("pair-u").value = nid;
      fetchNodePrediction(nid);
    });
  });
}

/* ============================================================
   3. TAB 1 CONTROLS & PREDICTION API
   ============================================================ */
function initExploreControls() {
  // Chuyển bộ dữ liệu Cora / Facebook
  document.querySelectorAll("#dataset-selector .seg-btn").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const nextDs = btn.dataset.dataset;
      if (nextDs === state.dataset) return;
      state.dataset = nextDs;

      document.querySelectorAll("#dataset-selector .seg-btn").forEach((b) => {
        b.classList.toggle("active", b === btn);
      });
      hideExploreError();
      try {
        await loadDatasetAndPresets(nextDs);
        const presets = state.datasetsMeta[nextDs]?.demo_presets || [];
        const nid = presets.length > 0 ? presets[0].node_id : 0;
        document.getElementById("node-id-input").value = nid;
        document.getElementById("pair-u").value = nid;
        document.getElementById("pair-result").classList.add("hidden");
        await fetchNodePrediction(nid);
      } catch (err) {
        showExploreError(err.message);
      }
    });
  });

  // Đổi chế độ hiển thị mô hình
  document.querySelectorAll("#model-view-selector .seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.modelView = btn.dataset.view;
      document.querySelectorAll("#model-view-selector .seg-btn").forEach((b) => {
        b.classList.toggle("active", b === btn);
      });
      if (state.lastPrediction) {
        renderRecommendations(state.lastPrediction);
      }
    });
  });

  // Nút phân tích ID
  const nodeInput = document.getElementById("node-id-input");
  const triggerPredict = () => {
    const val = Number(nodeInput.value);
    if (!Number.isInteger(val) || val < 0) {
      showExploreError("Vui lòng nhập ID nút là số nguyên không âm.");
      return;
    }
    document.getElementById("pair-u").value = val;
    fetchNodePrediction(val);
  };
  document.getElementById("btn-predict-node").addEventListener("click", triggerPredict);
  nodeInput.addEventListener("keydown", (e) => {
    if (e.key === "Enter") triggerPredict();
  });

  // Chọn nút ngẫu nhiên
  document.getElementById("btn-random-node").addEventListener("click", async () => {
    hideExploreError();
    try {
      const res = await fetch(`/api/predict/random?dataset=${encodeURIComponent(state.dataset)}`);
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Không lấy được nút ngẫu nhiên");
      nodeInput.value = data.node_id;
      document.getElementById("pair-u").value = data.node_id;
      await fetchNodePrediction(data.node_id);
    } catch (err) {
      showExploreError(err.message);
    }
  });

  // Đổi Top-K
  document.getElementById("topk-select").addEventListener("change", (e) => {
    state.topK = Number(e.target.value);
    const currentId = state.lastPrediction?.selected_node?.node_id ?? Number(nodeInput.value);
    fetchNodePrediction(currentId);
  });

  // Nút điều khiển Cytoscape
  document.getElementById("explore-layout-select").addEventListener("change", (e) => {
    state.exploreLayout = e.target.value;
    if (state.cy) runSmartLayout(state.cy, state.exploreLayout);
  });
  document.getElementById("btn-zoom-in").addEventListener("click", () => {
    if (state.cy) state.cy.zoom({ level: state.cy.zoom() * 1.22, renderedPosition: getCyCenter() });
  });
  document.getElementById("btn-zoom-out").addEventListener("click", () => {
    if (state.cy) state.cy.zoom({ level: state.cy.zoom() / 1.22, renderedPosition: getCyCenter() });
  });
  document.getElementById("btn-fit").addEventListener("click", () => {
    if (state.cy) state.cy.fit(undefined, 32);
  });
  document.getElementById("btn-reset-hl").addEventListener("click", () => {
    clearGraphHighlight();
  });
}

async function fetchNodePrediction(nodeId) {
  hideExploreError();
  setGraphLoading(true, `Đang suy luận Top-${state.topK} cho nút #${nodeId}...`);
  state.activeTargetId = null;

  try {
    const url = `/api/predict/node?dataset=${encodeURIComponent(state.dataset)}&node_id=${encodeURIComponent(nodeId)}&top_k=${state.topK}`;
    const res = await fetch(url);
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Lỗi suy luận dự đoán liên kết");

    state.lastPrediction = data;
    renderSummaryStrip(data);
    renderRecommendations(data);
    renderCytoscapeGraph(data);
    fetchAndRenderHistory();
  } catch (err) {
    showExploreError(err.message);
  } finally {
    setGraphLoading(false);
  }
}

function renderSummaryStrip(data) {
  const sn = data.selected_node;
  const cmp = data.comparison;
  document.getElementById("sum-node-id").textContent = `${data.node_label} #${sn.node_id}`;
  document.getElementById("sum-node-degree").textContent = `${sn.degree} kết nối`;

  let metaTxt = sn.topic ? sn.topic : sn.has_features ? "Có hồ sơ thuộc tính" : "Thiếu thuộc tính";
  document.getElementById("sum-node-meta").textContent = metaTxt;
  document.getElementById("sum-hidden-hits").textContent =
    `${cmp.improved_hidden_hits} / ${cmp.baseline_hidden_hits} (tổng ẩn: ${sn.hidden_test_count})`;
  document.getElementById("sum-infer-ms").textContent = `${data.inference_ms} ms`;

  document.getElementById("cmp-both").textContent = cmp.both_count;
  document.getElementById("cmp-only-imp").textContent = cmp.only_improved_count;
  document.getElementById("cmp-only-base").textContent = cmp.only_baseline_count;
  document.getElementById("subgraph-note").textContent = data.subgraph.note;
  document.getElementById("observation-note").textContent = data.observation_note;

  const lw = data.model_internals?.layer_weights;
  if (Array.isArray(lw) && lw.length === 3) {
    document.getElementById("lw-0hop").textContent = `0-hop: ${(lw[0] * 100).toFixed(1)}%`;
    document.getElementById("lw-1hop").textContent = `1-hop: ${(lw[1] * 100).toFixed(1)}%`;
    document.getElementById("lw-2hop").textContent = `2-hop: ${(lw[2] * 100).toFixed(1)}%`;
  }
}

/* ============================================================
   4. RENDER RECOMMENDATIONS & COMPARISON
   ============================================================ */
function renderRecommendations(data) {
  const listEl = document.getElementById("recommendations-list");
  const bothSet = new Set(data.comparison.both_ids);
  const items =
    state.modelView === "baseline"
      ? data.recommendations_baseline
      : data.recommendations_improved;

  if (!items || !items.length) {
    listEl.innerHTML = `<div class="empty-state">Không có ứng viên liên kết nào.</div>`;
    return;
  }

  listEl.innerHTML = items
    .map((item, idx) => {
      const impPct = (item.improved_prob * 100).toFixed(1);
      const basePct = (item.baseline_prob * 100).toFixed(1);
      const inBoth = bothSet.has(item.node_id);

      const sourceBadge = inBoth
        ? `<span class="badge badge-both">Cùng đề xuất</span>`
        : state.modelView === "baseline"
        ? `<span class="badge badge-base">Chỉ Baseline</span>`
        : `<span class="badge badge-imp">Chỉ Improved GCN</span>`;

      const hiddenBadge = item.in_hidden_test
        ? `<span class="badge badge-hit">✓ Khớp tập Test ẩn</span>`
        : "";

      const rankDelta = item.rank_diff;
      const rankBadge =
        state.modelView === "compare"
          ? `<span class="badge badge-rank" title="Hạng Improved #${item.improved_rank} vs Baseline #${item.baseline_rank}">
              Hạng: #${item.improved_rank} vs #${item.baseline_rank} (${rankDelta >= 0 ? "+" : ""}${rankDelta})
            </span>`
          : "";

      const cosineStr =
        item.feature_cosine !== null && item.feature_cosine !== undefined
          ? `${(item.feature_cosine * 100).toFixed(1)}%`
          : "Chưa có hồ sơ";

      let probHtml = "";
      if (state.modelView === "compare") {
        probHtml = `
          <div class="prob-row">
            <span class="prob-name">Improved GCN</span>
            <div class="prob-track"><div class="prob-fill-imp" style="width:${impPct}%"></div></div>
            <span class="prob-num" style="color:#dc2626">${impPct}%</span>
          </div>
          <div class="prob-row">
            <span class="prob-name">GCN Baseline</span>
            <div class="prob-track"><div class="prob-fill-base" style="width:${basePct}%"></div></div>
            <span class="prob-num" style="color:#2563eb">${basePct}%</span>
          </div>`;
      } else if (state.modelView === "improved") {
        probHtml = `
          <div class="prob-row">
            <span class="prob-name">Improved GCN</span>
            <div class="prob-track"><div class="prob-fill-imp" style="width:${impPct}%"></div></div>
            <span class="prob-num" style="color:#dc2626">${impPct}%</span>
          </div>`;
      } else {
        probHtml = `
          <div class="prob-row">
            <span class="prob-name">GCN Baseline</span>
            <div class="prob-track"><div class="prob-fill-base" style="width:${basePct}%"></div></div>
            <span class="prob-num" style="color:#2563eb">${basePct}%</span>
          </div>`;
      }

      return `
        <div class="rec-item" data-target-id="${item.node_id}">
          <div class="rec-top">
            <div class="rec-title">
              <span class="rank-pill">${idx + 1}</span>
              <span>${data.node_label} #${item.node_id}</span>
              <span class="muted-text">(bậc ${item.degree}${item.topic ? " • " + item.topic : ""})</span>
            </div>
            <div class="rec-badges">${sourceBadge}${hiddenBadge}${rankBadge}</div>
          </div>
          <div class="prob-rows">${probHtml}</div>
          <div class="rec-meta">
            <span>Bạn chung (CN): <strong>${item.common_neighbors}</strong></span>
            <span>Adamic-Adar: <strong>${item.adamic_adar}</strong></span>
            <span>Tương đồng thuộc tính: <strong>${cosineStr}</strong></span>
          </div>
        </div>`;
    })
    .join("");

  listEl.querySelectorAll(".rec-item").forEach((card) => {
    card.addEventListener("click", () => {
      const tid = Number(card.dataset.targetId);
      const item = items.find((x) => x.node_id === tid);
      document.getElementById("pair-v").value = tid;
      if (state.activeTargetId === tid) {
        clearGraphHighlight();
      } else {
        state.activeTargetId = tid;
        listEl.querySelectorAll(".rec-item").forEach((c) => c.classList.toggle("active", c === card));
        highlightRecommendationOnGraph(data.selected_node.node_id, tid, item?.shared_neighbor_ids || []);
      }
    });
  });
}

/* ============================================================
   5. CYTOSCAPE.JS INTERACTIVE GRAPH
   ============================================================ */
function renderCytoscapeGraph(data) {
  const container = document.getElementById("cy-container");
  if (typeof window.cytoscape === "undefined") {
    container.innerHTML =
      `<div style="padding:24px;color:#991b1b;font-weight:600;">Không tải được thư viện Cytoscape.js (kiểm tra kết nối Internet để tải CDN). Các chức năng dự đoán bảng bên phải vẫn hoạt động bình thường.</div>`;
    return;
  }

  if (state.cy) {
    state.cy.destroy();
    state.cy = null;
  }

  const elements = [...data.subgraph.nodes, ...data.subgraph.edges];

  const cy = window.cytoscape({
    container,
    elements,
    wheelSensitivity: 0.25,
    style: [
      {
        selector: "node",
        style: {
          label: "data(label)",
          "font-family": "Plus Jakarta Sans, Segoe UI, sans-serif",
          "font-size": 10,
          "font-weight": 700,
          color: "#0f172a",
          "text-valign": "bottom",
          "text-margin-y": 5,
          "text-background-color": "#ffffff",
          "text-background-opacity": 0.82,
          "text-background-padding": 2,
          "background-color": "#64748b",
          width: 22,
          height: 22,
          "border-width": 2,
          "border-color": "#ffffff",
        },
      },
      {
        selector: 'node[role="selected"]',
        style: {
          "background-color": "#2563eb",
          width: 38,
          height: 38,
          "font-size": 11.5,
          color: "#1d4ed8",
          "border-width": 4,
          "border-color": "#bfdbfe",
          "z-index": 30,
        },
      },
      {
        selector: 'node[role="mutual"]',
        style: {
          "background-color": "#f59e0b",
          width: 26,
          height: 26,
          "border-color": "#fef3c7",
          "border-width": 3,
        },
      },
      {
        selector: 'node[role="recommended"]',
        style: {
          "background-color": "#dc2626",
          width: 28,
          height: 28,
          color: "#b91c1c",
          "border-color": "#fecaca",
          "border-width": 3,
        },
      },
      {
        selector: "edge",
        style: {
          width: 1.0,
          "line-color": "#cbd5e1",
          "curve-style": "bezier",
          opacity: 0.28,
        },
      },
      {
        selector: 'edge[edge_type="bridge"]',
        style: {
          width: 1.2,
          "line-color": "#fbbf24",
          opacity: 0.28,
        },
      },
      {
        selector: 'edge[edge_type="predicted"]',
        style: {
          width: 2.0,
          "line-color": "#ef4444",
          "line-style": "dashed",
          opacity: 0.65,
        },
      },
      {
        selector: 'edge[edge_type="predicted"].highlighted',
        style: {
          width: 3.0,
          "line-color": "#dc2626",
          label: "data(label)",
          "font-size": 10,
          "font-weight": 800,
          color: "#b91c1c",
          "text-background-color": "#ffffff",
          "text-background-opacity": 0.95,
          "text-background-padding": 3,
          opacity: 1,
        },
      },
      {
        selector: 'edge[edge_type="bridge"].highlighted',
        style: {
          width: 2.4,
          "line-color": "#f59e0b",
          opacity: 0.95,
        },
      },
      {
        selector: ".dimmed",
        style: {
          opacity: 0.1,
        },
      },
      {
        selector: ".highlighted",
        style: {
          opacity: 1,
          "z-index": 25,
        },
      },
    ],
  });

  runSmartLayout(cy, state.exploreLayout);

  cy.on("tap", "node", (evt) => {
    const d = evt.target.data();
    const roleMap = {
      selected: "Nút đang chọn",
      neighbor: "Bạn hiện tại",
      mutual: "Bạn chung cầu nối",
      recommended: "Nút gợi ý tiềm năng",
    };
    const extra =
      d.role === "recommended"
        ? ` • Improved GCN: <strong>${(d.improved_prob * 100).toFixed(1)}%</strong> | Baseline: ${(d.baseline_prob * 100).toFixed(1)}% | CN: ${d.common_neighbors}`
        : "";
    const pivotBtn =
      d.role !== "selected"
        ? `<button class="btn btn-primary btn-xs" id="btn-pivot-node">Khám phá nút #${d.node_id}</button>`
        : "";

    const infoBox = document.getElementById("clicked-node-info");
    infoBox.innerHTML = `
      <span>
        <strong>${data.node_label} #${d.node_id}</strong> (${roleMap[d.role] || d.role}) •
        Bậc: <strong>${d.degree}</strong>${d.topic ? ` • Chủ đề: ${d.topic}` : ""}${extra}
      </span>
      ${pivotBtn}`;

    const btnPivot = document.getElementById("btn-pivot-node");
    if (btnPivot) {
      btnPivot.addEventListener("click", () => {
        document.getElementById("node-id-input").value = d.node_id;
        document.getElementById("pair-u").value = d.node_id;
        fetchNodePrediction(d.node_id);
      });
    }
  });

  state.cy = cy;
}

function runSmartLayout(cy, mode = "concentric") {
  if (mode === "columns") {
    // Sắp xếp 3 cột cực thoáng: Trái (Bạn hiện tại + Khác) | Giữa (Nút chọn + Bạn chung) | Phải (Gợi ý Top-K)
    const leftNodes = [];
    const midNodes = [];
    const rightNodes = [];
    let selectedNode = null;

    cy.nodes().forEach((n) => {
      const role = n.data("role");
      if (role === "selected") selectedNode = n;
      else if (role === "mutual") midNodes.push(n);
      else if (role === "recommended") rightNodes.push(n);
      else leftNodes.push(n);
    });

    const positions = {};
    const spreadY = (arr, x, gap) => {
      const startY = -((arr.length - 1) * gap) / 2;
      arr.forEach((n, idx) => {
        positions[n.id()] = { x, y: startY + idx * gap };
      });
    };

    if (selectedNode) positions[selectedNode.id()] = { x: 0, y: 0 };
    spreadY(leftNodes, -320, 48);
    // Đặt bạn chung cầu nối xen kẽ phía trên & dưới nút đang chọn ở cột giữa
    const midGap = 52;
    midNodes.forEach((n, idx) => {
      const side = idx % 2 === 0 ? -1 : 1;
      const step = Math.floor(idx / 2) + 1;
      positions[n.id()] = { x: 135, y: side * step * midGap };
    });
    spreadY(rightNodes, 340, 52);

    cy.layout({
      name: "preset",
      positions: (node) => positions[node.id()] || { x: 0, y: 0 },
      animate: true,
      animationDuration: 320,
      padding: 36,
    }).run();
    return;
  }

  if (mode === "cose") {
    cy.layout({
      name: "cose",
      animate: true,
      animationDuration: 400,
      idealEdgeLength: 130,
      nodeRepulsion: 18000,
      nodeOverlap: 28,
      gravity: 0.25,
      padding: 36,
    }).run();
    return;
  }

  // Mặc định: Vòng đồng tâm thoáng, tách rõ tầng không chồng chữ
  cy.layout({
    name: "concentric",
    animate: true,
    animationDuration: 350,
    avoidOverlap: true,
    minNodeSpacing: 58,
    spacingFactor: 1.25,
    padding: 36,
    concentric: (node) => {
      const role = node.data("role");
      if (role === "selected") return 5;
      if (role === "mutual") return 4;
      if (role === "neighbor") return 3;
      if (role === "recommended") return 2;
      return 1; // other nodes vòng ngoài cùng
    },
    levelWidth: () => 1,
  }).run();
}

function highlightRecommendationOnGraph(sourceId, targetId, sharedIds) {
  if (!state.cy) return;
  const cy = state.cy;
  cy.elements().removeClass("highlighted").addClass("dimmed");

  const keepNodeIds = new Set([String(sourceId), String(targetId), ...sharedIds.map(String)]);
  cy.nodes().forEach((n) => {
    if (keepNodeIds.has(n.id())) {
      n.removeClass("dimmed").addClass("highlighted");
    }
  });

  cy.edges().forEach((e) => {
    const s = e.source().id();
    const t = e.target().id();
    if (keepNodeIds.has(s) && keepNodeIds.has(t)) {
      e.removeClass("dimmed").addClass("highlighted");
    }
  });
}

function clearGraphHighlight() {
  state.activeTargetId = null;
  document.querySelectorAll(".rec-item").forEach((c) => c.classList.remove("active"));
  if (state.cy) {
    state.cy.elements().removeClass("dimmed highlighted");
  }
}

function getCyCenter() {
  if (!state.cy) return { x: 0, y: 0 };
  return { x: state.cy.width() / 2, y: state.cy.height() / 2 };
}

/* ============================================================
   6. PAIR CHECKER (Mục 7.E)
   ============================================================ */
function initPairForm() {
  const form = document.getElementById("pair-form");
  form.addEventListener("submit", async (e) => {
    e.preventDefault();
    const errEl = document.getElementById("pair-error");
    const resEl = document.getElementById("pair-result");
    errEl.classList.add("hidden");

    const u = Number(document.getElementById("pair-u").value);
    const v = Number(document.getElementById("pair-v").value);

    try {
      const res = await fetch("/api/predict/pair", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ dataset: state.dataset, u, v }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Không thể dự đoán cặp nút này.");

      const impPct = (data.improved_prob * 100).toFixed(2);
      const basePct = (data.baseline_prob * 100).toFixed(2);
      const st = data.structural_info;
      const cosTxt =
        st.feature_cosine !== null && st.feature_cosine !== undefined
          ? `${(st.feature_cosine * 100).toFixed(1)}%`
          : "Chưa có hồ sơ";

      const connStatus = data.already_connected
        ? `<span class="badge badge-base">Đã có liên kết trong đồ thị quan sát</span>`
        : data.in_hidden_test
        ? `<span class="badge badge-hit">Chưa nối ở input • ✓ Có liên kết thật trong tập Test ẩn</span>`
        : `<span class="badge badge-rank">Chưa có liên kết</span>`;

      resEl.innerHTML = `
        <div class="pair-status-row">
          <strong>Cặp (#${data.u.node_id}, #${data.v.node_id})</strong>
          ${connStatus}
        </div>
        <div class="prob-rows">
          <div class="prob-row">
            <span class="prob-name">Improved GCN</span>
            <div class="prob-track"><div class="prob-fill-imp" style="width:${impPct}%"></div></div>
            <span class="prob-num" style="color:#dc2626">${impPct}%</span>
          </div>
          <div class="prob-row">
            <span class="prob-name">GCN Baseline</span>
            <div class="prob-track"><div class="prob-fill-base" style="width:${basePct}%"></div></div>
            <span class="prob-num" style="color:#2563eb">${basePct}%</span>
          </div>
        </div>
        <div class="pair-metrics-grid">
          <div class="mini-box"><span>Bạn chung (CN)</span><strong>${st.common_neighbors}</strong></div>
          <div class="mini-box"><span>Adamic-Adar / Jaccard</span><strong>${st.adamic_adar} / ${st.jaccard}</strong></div>
          <div class="mini-box"><span>Tương đồng thuộc tính</span><strong>${cosTxt}</strong></div>
          <div class="mini-box"><span>Thời gian suy luận</span><strong>${data.inference_ms} ms</strong></div>
        </div>
        ${data.explanation_summary ? `<div class="pair-explain"><strong>Giải thích mô hình:</strong> ${escapeHtml(data.explanation_summary)}</div>` : ""}`;
      resEl.classList.remove("hidden");
      fetchAndRenderHistory();
    } catch (err) {
      resEl.classList.add("hidden");
      errEl.textContent = err.message;
      errEl.classList.remove("hidden");
    }
  });
}

/* ============================================================
   7. UI HELPERS
   ============================================================ */
function setGraphLoading(isLoading, text = "Đang xử lý...") {
  const el = document.getElementById("graph-loading");
  document.getElementById("graph-loading-text").textContent = text;
  el.classList.toggle("hidden", !isLoading);
}

function showExploreError(msg) {
  const el = document.getElementById("explore-alert");
  el.textContent = msg;
  el.classList.remove("hidden");
}

function hideExploreError() {
  document.getElementById("explore-alert").classList.add("hidden");
}

/* ============================================================
   8. TAB 3 — BÁO CÁO THỰC NGHIỆM, CHART.JS & LIGHTBOX 9 BIỂU ĐỒ
   ============================================================ */
function initReportControls() {
  document.querySelectorAll("#report-dataset-selector .seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.reportDataset = btn.dataset.reportDs;
      document.querySelectorAll("#report-dataset-selector .seg-btn").forEach((b) => {
        b.classList.toggle("active", b === btn);
      });
      if (state.reportsData) {
        renderMainComparisonSection();
      }
    });
  });

  document.querySelectorAll("#figure-filter-selector .seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.figureFilter = btn.dataset.figFilter;
      document.querySelectorAll("#figure-filter-selector .seg-btn").forEach((b) => {
        b.classList.toggle("active", b === btn);
      });
      if (state.reportsData) {
        renderFiguresGallery();
      }
    });
  });
}

async function ensureReportsLoaded() {
  if (state.reportsData) {
    renderMainComparisonSection();
    return;
  }
  try {
    const res = await fetch("/api/reports");
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Không tải được báo cáo thực nghiệm.");
    state.reportsData = data;
    renderReportKpis();
    renderMainComparisonSection();
    renderAblationTable();
    renderDegreeGroupTable();
    renderMultiSeedTable();
    renderFiguresGallery();
  } catch (err) {
    document.getElementById("figures-gallery").innerHTML =
      `<div class="alert-banner">${err.message}</div>`;
  }
}

function renderReportKpis() {
  const coraRows = state.reportsData.tables.cora_comparison || [];
  const fbRows = state.reportsData.tables.facebook_comparison || [];
  const ablRows = state.reportsData.tables.ablation_cora || [];

  const coraImp = coraRows.find((r) => r.method === "Improved GCN");
  const coraBase = coraRows.find((r) => r.method === "GCN Baseline");
  if (coraImp && coraBase) {
    const dAuc = ((Number(coraImp.auc_roc) - Number(coraBase.auc_roc)) * 100).toFixed(2);
    const dF1 = ((Number(coraImp.f1) - Number(coraBase.f1)) * 100).toFixed(2);
    document.getElementById("kpi-cora-auc").textContent = `AUC ${coraImp.auc_roc} • F1 ${coraImp.f1}`;
    document.getElementById("kpi-cora-sub").textContent = `AP ${coraImp.ap} • +${dAuc}% AUC & +${dF1}% F1 so với GCN gốc`;
  }

  const fbImp = fbRows.find((r) => r.method === "Improved GCN");
  const fbAA = fbRows.find((r) => r.method === "Adamic-Adar");
  if (fbImp) {
    document.getElementById("kpi-fb-auc").textContent = `AUC ${fbImp.auc_roc} • F1 ${fbImp.f1}`;
    document.getElementById("kpi-fb-sub").textContent =
      `AP ${fbImp.ap} • Vượt cả 3 GNN cơ sở & Adamic-Adar (${fbAA ? fbAA.auc_roc : "0.9921"})`;
  }

  const noStruct = ablRows.find((r) => r.variant.includes("Local Struct"));
  if (noStruct) {
    document.getElementById("kpi-ablation-val").textContent = `4/4 khối đóng góp dương`;
    document.getElementById("kpi-ablation-sub").textContent =
      `Bỏ CN/AA lõi vẫn đạt AUC ${noStruct.test_auc} > GAT (0.8940)`;
  }
}

function renderMainComparisonSection() {
  const isCora = state.reportDataset === "cora";
  const rows = isCora
    ? state.reportsData.tables.cora_comparison
    : state.reportsData.tables.facebook_comparison;

  const dsLabel = isCora ? "Cora" : "SNAP ego-Facebook";
  document.getElementById("chart-auc-title").textContent = `So sánh AUC-ROC & Average Precision (AP) — ${dsLabel}`;
  document.getElementById("chart-gnn-title").textContent = `So sánh 4 chỉ số phân loại (Nhóm GNN, ngưỡng 0.5) — ${dsLabel}`;

  // 1. Render Table
  const tbody = document.querySelector("#table-main-comparison tbody");
  tbody.innerHTML = rows
    .map((r) => {
      const isHighlight = r.method === "Improved GCN";
      const fmt = (v) => (v && v.trim() !== "" ? v : "—");
      const paramsFmt = Number(r.params || 0).toLocaleString("vi-VN");
      return `
        <tr class="${isHighlight ? "row-highlight" : ""}">
          <td>${r.method}</td>
          <td>${r.group}</td>
          <td>${paramsFmt}</td>
          <td><strong>${fmt(r.auc_roc)}</strong></td>
          <td><strong>${fmt(r.ap)}</strong></td>
          <td>${fmt(r.accuracy)}</td>
          <td>${fmt(r.precision)}</td>
          <td>${fmt(r.recall)}</td>
          <td><strong>${fmt(r.f1)}</strong></td>
          <td>${fmt(r.p_at_100)}</td>
          <td>${fmt(r.p_at_500)}</td>
          <td>${fmt(r.r_at_500)}</td>
        </tr>`;
    })
    .join("");

  // 2. Render Chart.js
  if (typeof window.Chart === "undefined") return;

  const labelsAll = rows.map((r) => r.method);
  const aucVals = rows.map((r) => Number(r.auc_roc));
  const apVals = rows.map((r) => Number(r.ap));

  if (state.chartAucAp) state.chartAucAp.destroy();
  state.chartAucAp = new window.Chart(document.getElementById("chart-auc-ap"), {
    type: "bar",
    data: {
      labels: labelsAll,
      datasets: [
        { label: "AUC-ROC", data: aucVals, backgroundColor: "#2563eb", borderRadius: 5 },
        { label: "Average Precision (AP)", data: apVals, backgroundColor: "#0ea5e9", borderRadius: 5 },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      scales: {
        y: { min: isCora ? 0.6 : 0.95, max: 1.0 },
      },
      plugins: {
        legend: { position: "bottom" },
      },
    },
  });

  const gnnRows = rows.filter((r) => r.group === "GNN");
  const gnnLabels = gnnRows.map((r) => r.method);
  if (state.chartGnnMetrics) state.chartGnnMetrics.destroy();
  state.chartGnnMetrics = new window.Chart(document.getElementById("chart-gnn-metrics"), {
    type: "bar",
    data: {
      labels: gnnLabels,
      datasets: [
        { label: "Accuracy", data: gnnRows.map((r) => Number(r.accuracy)), backgroundColor: "#64748b", borderRadius: 5 },
        { label: "Precision", data: gnnRows.map((r) => Number(r.precision)), backgroundColor: "#2563eb", borderRadius: 5 },
        { label: "Recall", data: gnnRows.map((r) => Number(r.recall)), backgroundColor: "#f59e0b", borderRadius: 5 },
        { label: "F1-score", data: gnnRows.map((r) => Number(r.f1)), backgroundColor: "#dc2626", borderRadius: 5 },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      scales: {
        y: { min: isCora ? 0.55 : 0.65, max: 1.02 },
      },
      plugins: {
        legend: { position: "bottom" },
      },
    },
  });
}

function renderAblationTable() {
  const rows = state.reportsData.tables.ablation_cora || [];
  const tbody = document.querySelector("#table-ablation tbody");
  tbody.innerHTML = rows
    .map((r, idx) => {
      const isFull = idx === 0;
      return `
        <tr class="${isFull ? "row-highlight" : ""}">
          <td>${r.variant}</td>
          <td>${Number(r.params).toLocaleString("vi-VN")}</td>
          <td><strong>${r.test_auc}</strong></td>
          <td class="${isFull ? "" : "delta-neg"}">${isFull ? "—" : r.delta_auc_vs_full}</td>
          <td>${r.test_ap}</td>
          <td><strong>${r.test_f1}</strong></td>
          <td class="${isFull ? "" : "delta-neg"}">${isFull ? "—" : r.delta_f1_vs_full}</td>
        </tr>`;
    })
    .join("");
}

function renderDegreeGroupTable() {
  const rows = state.reportsData.tables.degree_cora || [];
  const groupKeys = [
    { key: "Low degree (avg <= 2.5)", label: "Bậc thấp (avg ≤ 2.5)" },
    { key: "Medium degree (2.5 < avg <= 5.0)", label: "Bậc trung bình (2.5–5.0)" },
    { key: "High degree (avg > 5.0)", label: "Bậc cao (avg > 5.0)" },
  ];

  const lookup = {};
  rows.forEach((r) => {
    lookup[`${r.degree_group}__${r.method}`] = r;
  });

  const tbody = document.querySelector("#table-degree-group tbody");
  tbody.innerHTML = groupKeys
    .map((g) => {
      const aa = lookup[`${g.key}__Adamic-Adar`];
      const gcn = lookup[`${g.key}__GCN Baseline`];
      const gat = lookup[`${g.key}__GAT`];
      const imp = lookup[`${g.key}__Improved GCN`];
      if (!imp) return "";
      return `
        <tr>
          <td><strong>${g.label}</strong></td>
          <td>${imp.num_pairs} (${imp.num_pos}/${imp.num_neg})</td>
          <td>${aa ? aa.auc_roc : "—"}</td>
          <td>${gcn ? `${gcn.auc_roc} / ${gcn.f1}` : "—"}</td>
          <td>${gat ? `${gat.auc_roc} / ${gat.f1}` : "—"}</td>
          <td><strong style="color:#dc2626">${imp.auc_roc} / ${imp.f1}</strong></td>
        </tr>`;
    })
    .join("");
}

function renderMultiSeedTable() {
  const rows = state.reportsData.tables.multi_seed_cora || [];
  const tbody = document.querySelector("#table-multi-seed tbody");
  if (!tbody) return;
  if (!rows.length) {
    tbody.innerHTML = `<tr><td colspan="8" class="muted-text">Chưa có dữ liệu kiểm chứng đa seed.</td></tr>`;
    return;
  }
  tbody.innerHTML = rows
    .map((r) => {
      const isImp = r.model === "Improved GCN";
      return `
        <tr class="${isImp ? "row-highlight" : ""}">
          <td>${r.model}</td>
          <td>${r.num_seeds} (${r.seeds})</td>
          <td><strong>${r.auc_summary}</strong></td>
          <td><strong>${r.ap_summary}</strong></td>
          <td>${r.accuracy_summary}</td>
          <td><strong>${r.precision_summary}</strong></td>
          <td>${r.recall_summary}</td>
          <td><strong>${r.f1_summary}</strong></td>
        </tr>`;
    })
    .join("");
}

function renderFiguresGallery() {
  const figs = state.reportsData.figures || [];
  const filtered =
    state.figureFilter === "all"
      ? figs
      : figs.filter((f) => f.dataset === state.figureFilter);

  const gallery = document.getElementById("figures-gallery");
  if (!filtered.length) {
    gallery.innerHTML = `<div class="empty-state">Không có biểu đồ phù hợp.</div>`;
    return;
  }

  gallery.innerHTML = filtered
    .map(
      (f, idx) => `
      <article class="figure-card" data-fig-idx="${idx}">
        <img class="figure-thumb" src="${f.url}" alt="${f.title}" loading="lazy" />
        <div class="figure-body">
          <div class="figure-meta">
            <span class="badge badge-base">${f.dataset}</span>
            <span class="muted-text">${f.size_kb} KB • 300 DPI</span>
          </div>
          <h4 class="figure-title">${f.title}</h4>
          <p class="figure-caption">${f.caption}</p>
        </div>
      </article>`
    )
    .join("");

  gallery.querySelectorAll(".figure-card").forEach((card) => {
    card.addEventListener("click", () => {
      const fig = filtered[Number(card.dataset.figIdx)];
      if (fig) openLightbox(fig);
    });
  });
}

function initLightbox() {
  const close = () => document.getElementById("lightbox-modal").classList.add("hidden");
  document.getElementById("lightbox-close").addEventListener("click", close);
  document.getElementById("lightbox-backdrop").addEventListener("click", close);
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") close();
  });
}

function openLightbox(fig) {
  document.getElementById("lightbox-img").src = fig.url;
  document.getElementById("lightbox-img").alt = fig.title;
  document.getElementById("lightbox-title").textContent = fig.title;
  document.getElementById("lightbox-desc").textContent = fig.caption;
  document.getElementById("lightbox-modal").classList.remove("hidden");
}

function initQuickGuideModal() {
  const modal = document.getElementById("guide-modal");
  const openBtn = document.getElementById("btn-open-guide");
  if (!modal || !openBtn) return;
  const close = () => modal.classList.add("hidden");
  openBtn.addEventListener("click", () => modal.classList.remove("hidden"));
  document.getElementById("guide-close")?.addEventListener("click", close);
  document.getElementById("guide-backdrop")?.addEventListener("click", close);
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") close();
  });
}

/* ============================================================
   9. TAB 2 — UPLOAD & PHÂN TÍCH MẠNG XÃ HỘI TÙY CHỈNH (GIAI ĐOẠN 4)
   ============================================================ */
function initCustomUploadControls() {
  const dropzone = document.getElementById("upload-dropzone");
  const fileInput = document.getElementById("custom-file-input");

  document.getElementById("btn-choose-file").addEventListener("click", (e) => {
    e.stopPropagation();
    fileInput.click();
  });
  dropzone.addEventListener("click", () => fileInput.click());

  dropzone.addEventListener("dragover", (e) => {
    e.preventDefault();
    dropzone.classList.add("dragover");
  });
  dropzone.addEventListener("dragleave", () => dropzone.classList.remove("dragover"));
  dropzone.addEventListener("drop", (e) => {
    e.preventDefault();
    dropzone.classList.remove("dragover");
    const file = e.dataTransfer.files?.[0];
    if (file) uploadCustomFile(file);
  });

  fileInput.addEventListener("change", () => {
    const file = fileInput.files?.[0];
    if (file) uploadCustomFile(file);
    fileInput.value = "";
  });

  document.getElementById("btn-load-sample-graph").addEventListener("click", async () => {
    hideCustomError();
    try {
      const res = await fetch("/api/custom/sample", { method: "POST" });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Không tải được mạng mẫu.");
      await handleCustomGraphLoaded(data);
    } catch (err) {
      showCustomError(err.message);
    }
  });

  document.getElementById("btn-custom-predict").addEventListener("click", () => {
    const nodeName = document.getElementById("custom-node-select").value;
    if (nodeName) fetchCustomNodePrediction(nodeName);
  });

  document.getElementById("custom-node-select").addEventListener("change", (e) => {
    if (e.target.value) fetchCustomNodePrediction(e.target.value);
  });

  document.getElementById("custom-topk-select").addEventListener("change", () => {
    const nodeName = document.getElementById("custom-node-select").value;
    if (nodeName) fetchCustomNodePrediction(nodeName);
  });

  document.getElementById("btn-train-custom-gcn").addEventListener("click", async () => {
    if (!state.customGraphId) return;
    hideCustomError();
    const btn = document.getElementById("btn-train-custom-gcn");
    btn.disabled = true;
    setCustomLoading(true, "Đang chia Train/Val/Test và huấn luyện đối chứng GCN Baseline vs Improved GCN...");

    try {
      const res = await fetch(`/api/custom/train?graph_id=${encodeURIComponent(state.customGraphId)}`, {
        method: "POST",
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Huấn luyện Chế độ 2 thất bại.");

      const m = data.metrics;
      const b = data.baseline_metrics;
      const box = document.getElementById("custom-train-result");
      const compareRows = b
        ? `
        <table class="custom-compare-table">
          <thead>
            <tr>
              <th>Mô hình (cùng tập chia Train/Val/Test)</th>
              <th>Test AUC</th>
              <th>Test AP</th>
              <th>Precision</th>
              <th>Recall</th>
              <th>Test F1</th>
              <th>Tham số</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <td>GCN Baseline (Gốc)</td>
              <td>${b.test_auc}</td>
              <td>${b.test_ap}</td>
              <td>${b.test_precision}</td>
              <td>${b.test_recall}</td>
              <td>${b.test_f1}</td>
              <td>${b.params.toLocaleString("vi-VN")}</td>
            </tr>
            <tr style="background:#fef2f2;font-weight:700;">
              <td style="color:#b91c1c;">Improved GCN (Đề xuất 3 khối)</td>
              <td style="color:#b91c1c;">${m.test_auc}</td>
              <td style="color:#b91c1c;">${m.test_ap}</td>
              <td>${m.test_precision}</td>
              <td>${m.test_recall}</td>
              <td style="color:#b91c1c;">${m.test_f1}</td>
              <td>${m.params.toLocaleString("vi-VN")}</td>
            </tr>
          </tbody>
        </table>`
        : `<span>Val AUC: <strong>${m.val_auc}</strong> | Test AUC: <strong>${m.test_auc}</strong> | Test AP: <strong>${m.test_ap}</strong> | Test F1: <strong>${m.test_f1}</strong></span>`;

      box.innerHTML = `
        <strong>✓ Huấn luyện đối chứng hoàn tất trong ${m.train_seconds} giây</strong>
        (Data Leakage = ${m.data_leakage} • Train: ${m.train_pairs}, Val: ${m.val_pairs}, Test: ${m.test_pairs} cặp)
        ${compareRows}
      `;
      box.classList.remove("hidden");

      const currentNode = document.getElementById("custom-node-select").value;
      if (currentNode) await fetchCustomNodePrediction(currentNode);
      fetchAndRenderHistory();
    } catch (err) {
      showCustomError(err.message);
    } finally {
      btn.disabled = false;
      setCustomLoading(false);
    }
  });

  document.getElementById("custom-layout-select").addEventListener("change", (e) => {
    state.customLayout = e.target.value;
    if (state.customCy) runSmartLayout(state.customCy, state.customLayout);
  });
  document.getElementById("btn-custom-fit").addEventListener("click", () => {
    if (state.customCy) state.customCy.fit(undefined, 32);
  });
  document.getElementById("btn-custom-reset-hl").addEventListener("click", () => {
    clearCustomGraphHighlight();
  });
}

async function uploadCustomFile(file) {
  hideCustomError();
  const formData = new FormData();
  formData.append("file", file);

  try {
    const res = await fetch("/api/custom/upload", { method: "POST", body: formData });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "File không hợp lệ.");
    await handleCustomGraphLoaded(data);
  } catch (err) {
    showCustomError(err.message);
  }
}

async function handleCustomGraphLoaded(data) {
  state.customGraphId = data.graph_id;
  state.customMeta = data;

  document.getElementById("custom-workspace").classList.remove("hidden");
  document.getElementById("custom-train-result").classList.add("hidden");

  document.getElementById("custom-filename-label").textContent = `Tệp đã nạp: ${data.filename}`;
  const c = data.cleaning_report;
  document.getElementById("custom-cleaning-summary").textContent =
    `Báo cáo làm sạch: ${c.raw_valid_rows} dòng đọc được → loại ${c.self_loops_removed} self-loop, ` +
    `${c.duplicate_edges_removed} cạnh trùng, ${c.missing_rows_removed} dòng thiếu, ${c.invalid_id_rows_removed} ID lỗi → còn ${c.final_unique_edges} cạnh vô hướng duy nhất.`;

  document.getElementById("custom-compat-note").innerHTML =
    `<strong>Kiểm tra tương thích Chế độ 1 (Mô hình sẵn):</strong> ${data.mode1_compatibility.reason}<br />` +
    `<strong>Chế độ 2 (Huấn luyện trên đồ thị mới):</strong> ${data.mode2_training.note}`;

  const trainBtn = document.getElementById("btn-train-custom-gcn");
  trainBtn.disabled = !data.mode2_training.eligible;

  const s = data.stats;
  document.getElementById("cs-nodes").textContent = s.num_nodes.toLocaleString("vi-VN");
  document.getElementById("cs-edges").textContent = s.num_edges.toLocaleString("vi-VN");
  document.getElementById("cs-deg").textContent = `${s.avg_degree} (${s.min_degree} / ${s.max_degree})`;
  document.getElementById("cs-dens").textContent = `${s.density} / ${s.avg_clustering}`;
  document.getElementById("cs-cc").textContent = `${s.connected_components} (lớn nhất ${s.largest_cc_ratio}%)`;

  const sel = document.getElementById("custom-node-select");
  sel.innerHTML = data.nodes
    .map((n) => `<option value="${escapeHtml(n.name)}">${escapeHtml(n.name)} (bậc ${n.degree})</option>`)
    .join("");
  sel.value = data.default_node;

  await fetchCustomNodePrediction(data.default_node);
}

async function fetchCustomNodePrediction(nodeName) {
  if (!state.customGraphId) return;
  hideCustomError();
  setCustomLoading(true, `Đang dự đoán liên kết cho nút '${nodeName}'...`);
  const topK = Number(document.getElementById("custom-topk-select").value);

  try {
    const url = `/api/custom/predict?graph_id=${encodeURIComponent(state.customGraphId)}&node_name=${encodeURIComponent(nodeName)}&top_k=${topK}`;
    const res = await fetch(url);
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Không thể dự đoán cho nút này.");

    const isGcn = data.mode_used === "improved_gcn_custom";
    document.getElementById("custom-mode-label").textContent = isGcn
      ? `Chế độ 2: Improved GCN vừa huấn luyện trên đồ thị này (${data.inference_ms} ms)`
      : `Chế độ phân tích cấu trúc: Xếp hạng Adamic-Adar / CN / Jaccard (${data.inference_ms} ms)`;

    document.getElementById("custom-subgraph-note").textContent = data.subgraph.note;
    document.getElementById("custom-clicked-info").innerHTML =
      `<span>Đang chọn: <strong>${escapeHtml(data.selected_node.name)}</strong> • Bậc: <strong>${data.selected_node.degree}</strong> ` +
      `• Kết nối hiện tại: ${data.selected_node.neighbors.slice(0, 8).map(escapeHtml).join(", ")}${data.selected_node.neighbors.length > 8 ? "..." : ""}</span>`;

    state.customLastData = data;
    state.customActiveTarget = null;
    renderCustomRecommendations(data);
    renderCustomCytoscape(data);
  } catch (err) {
    showCustomError(err.message);
  } finally {
    setCustomLoading(false);
  }
}

function renderCustomRecommendations(data) {
  const listEl = document.getElementById("custom-rec-list");
  const recs = data.recommendations || [];
  if (!recs.length) {
    listEl.innerHTML = `<div class="empty-state">Không còn ứng viên nào để gợi ý.</div>`;
    return;
  }

  listEl.innerHTML = recs
    .map((r) => {
      const probBar =
        r.improved_prob !== null && r.improved_prob !== undefined
          ? `<div class="prob-rows">
              <div class="prob-row">
                <span class="prob-name">Improved GCN</span>
                <div class="prob-track"><div class="prob-fill-imp" style="width:${(r.improved_prob * 100).toFixed(1)}%"></div></div>
                <span class="prob-num" style="color:#dc2626">${(r.improved_prob * 100).toFixed(1)}%</span>
              </div>
              ${
                r.baseline_prob !== null && r.baseline_prob !== undefined
                  ? `<div class="prob-row">
                      <span class="prob-name">GCN Baseline</span>
                      <div class="prob-track"><div class="prob-fill-base" style="width:${(r.baseline_prob * 100).toFixed(1)}%"></div></div>
                      <span class="prob-num" style="color:#2563eb">${(r.baseline_prob * 100).toFixed(1)}%</span>
                    </div>`
                  : ""
              }
            </div>`
          : "";
      return `
        <div class="rec-item" data-custom-target="${escapeHtml(r.node_name)}">
          <div class="rec-top">
            <div class="rec-title">
              <span class="rank-pill">${r.rank}</span>
              <span>${escapeHtml(r.node_name)}</span>
              <span class="muted-text">(bậc ${r.degree})</span>
            </div>
            <span class="badge ${r.improved_prob !== null ? "badge-imp" : "badge-base"}">
              ${r.improved_prob !== null ? "Improved GCN" : "Adamic-Adar"}
            </span>
          </div>
          ${probBar}
          <div class="rec-meta">
            <span>Bạn chung (CN): <strong>${r.common_neighbors}</strong></span>
            <span>Adamic-Adar: <strong>${r.adamic_adar}</strong></span>
            <span>Jaccard: <strong>${r.jaccard}</strong></span>
          </div>
        </div>`;
    })
    .join("");

  listEl.querySelectorAll(".rec-item").forEach((card) => {
    card.addEventListener("click", () => {
      const targetName = card.dataset.customTarget;
      const item = recs.find((x) => x.node_name === targetName);
      if (state.customActiveTarget === targetName) {
        clearCustomGraphHighlight();
      } else {
        state.customActiveTarget = targetName;
        listEl.querySelectorAll(".rec-item").forEach((c) => c.classList.toggle("active", c === card));
        highlightCustomRecommendation(data.selected_node.name, targetName, item?.shared_neighbors || []);
      }
    });
  });
}

function renderCustomCytoscape(data) {
  const container = document.getElementById("cy-custom-container");
  if (typeof window.cytoscape === "undefined") return;
  if (state.customCy) {
    state.customCy.destroy();
    state.customCy = null;
  }

  const cy = window.cytoscape({
    container,
    elements: [...data.subgraph.nodes, ...data.subgraph.edges],
    wheelSensitivity: 0.25,
    style: [
      {
        selector: "node",
        style: {
          label: "data(label)",
          "font-family": "Plus Jakarta Sans, Segoe UI, sans-serif",
          "font-size": 10,
          "font-weight": 700,
          color: "#0f172a",
          "text-valign": "bottom",
          "text-margin-y": 5,
          "text-background-color": "#ffffff",
          "text-background-opacity": 0.85,
          "text-background-padding": 2,
          "background-color": "#cbd5e1",
          width: 20,
          height: 20,
          "border-width": 2,
          "border-color": "#ffffff",
        },
      },
      { selector: 'node[role="neighbor"]', style: { "background-color": "#64748b", width: 23, height: 23 } },
      { selector: 'node[role="mutual"]', style: { "background-color": "#f59e0b", width: 26, height: 26, "border-color": "#fef3c7", "border-width": 3 } },
      { selector: 'node[role="recommended"]', style: { "background-color": "#dc2626", width: 27, height: 27, color: "#b91c1c", "border-color": "#fecaca", "border-width": 3 } },
      {
        selector: 'node[role="selected"]',
        style: { "background-color": "#2563eb", width: 36, height: 36, color: "#1d4ed8", "border-width": 4, "border-color": "#bfdbfe", "z-index": 30 },
      },
      { selector: "edge", style: { width: 1.0, "line-color": "#cbd5e1", "curve-style": "bezier", opacity: 0.22 } },
      { selector: 'edge[edge_type="bridge"]', style: { width: 1.2, "line-color": "#fbbf24", opacity: 0.28 } },
      {
        selector: 'edge[edge_type="predicted"]',
        style: {
          width: 2.0,
          "line-color": "#ef4444",
          "line-style": "dashed",
          opacity: 0.65,
        },
      },
      {
        selector: 'edge[edge_type="predicted"].highlighted',
        style: {
          width: 3.0,
          "line-color": "#dc2626",
          label: "data(label)",
          "font-size": 10,
          "font-weight": 800,
          color: "#b91c1c",
          "text-background-color": "#ffffff",
          "text-background-opacity": 0.95,
          "text-background-padding": 3,
          opacity: 1,
        },
      },
      {
        selector: 'edge[edge_type="bridge"].highlighted',
        style: {
          width: 2.4,
          "line-color": "#f59e0b",
          opacity: 0.95,
        },
      },
      { selector: ".dimmed", style: { opacity: 0.1 } },
      { selector: ".highlighted", style: { opacity: 1, "z-index": 25 } },
    ],
  });

  runSmartLayout(cy, state.customLayout);

  cy.on("tap", "node", (evt) => {
    const name = evt.target.data("id");
    if (name && name !== data.selected_node.name) {
      document.getElementById("custom-node-select").value = name;
      fetchCustomNodePrediction(name);
    }
  });

  state.customCy = cy;
}

function highlightCustomRecommendation(sourceName, targetName, sharedNames) {
  if (!state.customCy) return;
  const cy = state.customCy;
  cy.elements().removeClass("highlighted").addClass("dimmed");

  const keep = new Set([sourceName, targetName, ...sharedNames]);
  cy.nodes().forEach((n) => {
    if (keep.has(n.id())) n.removeClass("dimmed").addClass("highlighted");
  });
  cy.edges().forEach((e) => {
    if (keep.has(e.source().id()) && keep.has(e.target().id())) {
      e.removeClass("dimmed").addClass("highlighted");
    }
  });
}

function clearCustomGraphHighlight() {
  state.customActiveTarget = null;
  document.querySelectorAll("#custom-rec-list .rec-item").forEach((c) => c.classList.remove("active"));
  if (state.customCy) {
    state.customCy.elements().removeClass("dimmed highlighted");
  }
}

function setCustomLoading(isLoading, text = "Đang xử lý...") {
  const el = document.getElementById("custom-loading");
  document.getElementById("custom-loading-text").textContent = text;
  el.classList.toggle("hidden", !isLoading);
}

function showCustomError(msg) {
  const el = document.getElementById("upload-error");
  el.textContent = msg;
  el.classList.remove("hidden");
}

function hideCustomError() {
  document.getElementById("upload-error").classList.add("hidden");
}

function escapeHtml(str) {
  return String(str)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#39;");
}

/* ============================================================
   11. LỊCH SỬ DỰ ĐOÁN (CSDL) & XUẤT KẾT QUẢ CSV
   ============================================================ */
function initHistoryAndExportControls() {
  const btnRefresh = document.getElementById("btn-refresh-history");
  if (btnRefresh) {
    btnRefresh.addEventListener("click", () => fetchAndRenderHistory());
  }

  const btnExportExplore = document.getElementById("btn-export-explore-csv");
  if (btnExportExplore) {
    btnExportExplore.addEventListener("click", exportExploreCsv);
  }

  const btnExportCustom = document.getElementById("btn-export-custom-csv");
  if (btnExportCustom) {
    btnExportCustom.addEventListener("click", exportCustomCsv);
  }
}

async function fetchAndRenderHistory() {
  const tbody = document.querySelector("#table-history tbody");
  const badge = document.getElementById("history-storage-badge");
  if (!tbody) return;

  try {
    const res = await fetch("/api/history?limit=12");
    if (!res.ok) return;
    const data = await res.json();

    if (badge) {
      const backend = String(data.storage_backend || "sqlite");
      const label = backend.startsWith("postgresql")
        ? `CSDL: PostgreSQL (Clever Cloud)`
        : `CSDL: SQLite (Localhost)`;
      badge.textContent = label;
    }

    const items = data.items || [];
    if (!items.length) {
      tbody.innerHTML = `<tr><td colspan="7" class="empty-state">Chưa có lịch sử dự đoán nào.</td></tr>`;
      return;
    }

    const actionLabels = {
      predict_node: "Gợi ý Top-K nút",
      predict_pair: "Kiểm tra cặp (u, v)",
      custom_train: "Huấn luyện Chế độ 2",
    };

    const dsLabels = {
      cora: "Cora",
      facebook: "SNAP Facebook",
      custom_csv: "Mạng tùy chỉnh (CSV)",
    };

    tbody.innerHTML = items
      .map((item) => {
        const canReplay = item.action_type === "predict_node" || item.action_type === "predict_pair";
        const actionBtn = canReplay
          ? `<button type="button" class="btn btn-secondary history-replay-btn"
                data-action="${escapeHtml(item.action_type)}"
                data-dataset="${escapeHtml(item.dataset)}"
                data-summary="${escapeHtml(item.query_summary)}">Mở lại</button>`
          : `<span class="muted-text">—</span>`;
        return `
          <tr>
            <td>${escapeHtml(item.created_at)}</td>
            <td><strong>${escapeHtml(actionLabels[item.action_type] || item.action_type)}</strong></td>
            <td>${escapeHtml(dsLabels[item.dataset] || item.dataset)}</td>
            <td>${escapeHtml(item.query_summary)}</td>
            <td>${escapeHtml(item.top_result)}</td>
            <td>${item.inference_ms} ms</td>
            <td>${actionBtn}</td>
          </tr>`;
      })
      .join("");

    tbody.querySelectorAll(".history-replay-btn").forEach((btn) => {
      btn.addEventListener("click", () => replayHistoryItem(btn.dataset.action, btn.dataset.dataset, btn.dataset.summary));
    });
  } catch {
    // Bỏ qua lỗi mạng tạm thời cho bảng lịch sử
  }
}

async function replayHistoryItem(actionType, datasetKey, summary) {
  if (datasetKey !== "cora" && datasetKey !== "facebook") return;

  if (state.dataset !== datasetKey) {
    state.dataset = datasetKey;
    document.querySelectorAll("#dataset-selector .seg-btn").forEach((b) => {
      b.classList.toggle("active", b.dataset.dataset === datasetKey);
    });
    await loadDatasetAndPresets(datasetKey);
  }

  if (actionType === "predict_node") {
    const m = summary.match(/Node #(\d+)/);
    if (!m) return;
    const nid = Number(m[1]);
    document.getElementById("node-id-input").value = nid;
    document.getElementById("pair-u").value = nid;
    window.scrollTo({ top: 0, behavior: "smooth" });
    await fetchNodePrediction(nid);
  } else if (actionType === "predict_pair") {
    const m = summary.match(/Pair \(#(\d+),\s*#(\d+)\)/);
    if (!m) return;
    document.getElementById("pair-u").value = Number(m[1]);
    document.getElementById("pair-v").value = Number(m[2]);
    document.getElementById("pair-form").scrollIntoView({ behavior: "smooth", block: "center" });
    document.getElementById("pair-form").requestSubmit();
  }
}

function downloadCsvFile(filename, headers, rows) {
  const escapeCsvCell = (val) => {
    const s = val === null || val === undefined ? "" : String(val);
    if (/[",\n\r]/.test(s)) return `"${s.replaceAll('"', '""')}"`;
    return s;
  };
  const lines = [headers.map(escapeCsvCell).join(","), ...rows.map((r) => r.map(escapeCsvCell).join(","))];
  const blob = new Blob(["\uFEFF" + lines.join("\r\n")], { type: "text/csv;charset=utf-8;" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  URL.revokeObjectURL(url);
}

function exportExploreCsv() {
  const data = state.lastPrediction;
  if (!data) {
    showExploreError("Chưa có dữ liệu dự đoán để xuất CSV.");
    return;
  }
  const items =
    state.modelView === "baseline" ? data.recommendations_baseline : data.recommendations_improved;
  if (!items || !items.length) return;

  const headers = [
    "Hang",
    "Bo_du_lieu",
    "Nut_nguon",
    "Nut_goi_y",
    "Bac_nut_goi_y",
    "Chu_de",
    "Improved_GCN_Prob",
    "GCN_Baseline_Prob",
    "Ban_chung_CN",
    "Adamic_Adar",
    "Cosine_Thuoc_tinh",
    "Khop_tap_Test_an",
  ];
  const rows = items.map((it, idx) => [
    idx + 1,
    data.dataset,
    data.selected_node.node_id,
    it.node_id,
    it.degree,
    it.topic || "",
    it.improved_prob,
    it.baseline_prob,
    it.common_neighbors,
    it.adamic_adar,
    it.feature_cosine !== null && it.feature_cosine !== undefined ? it.feature_cosine : "",
    it.in_hidden_test ? "Co" : "Khong",
  ]);
  downloadCsvFile(
    `du_doan_${data.dataset}_node_${data.selected_node.node_id}_top${items.length}.csv`,
    headers,
    rows
  );
}

function exportCustomCsv() {
  const data = state.customLastData;
  if (!data || !data.recommendations || !data.recommendations.length) {
    showCustomError("Chưa có kết quả dự đoán trên mạng tùy chỉnh để xuất CSV.");
    return;
  }
  const headers = [
    "Hang",
    "Che_do",
    "Nut_nguon",
    "Nut_goi_y",
    "Bac_nut_goi_y",
    "Improved_GCN_Prob",
    "Ban_chung_CN",
    "Adamic_Adar",
    "Jaccard",
  ];
  const rows = data.recommendations.map((r) => [
    r.rank,
    data.mode_used,
    data.selected_node.name,
    r.node_name,
    r.degree,
    r.improved_prob !== null && r.improved_prob !== undefined ? r.improved_prob : "",
    r.common_neighbors,
    r.adamic_adar,
    r.jaccard,
  ]);
  const safeNode = String(data.selected_node.name).replace(/[^a-zA-Z0-9_-]/g, "_");
  downloadCsvFile(`du_doan_mang_tuy_chinh_${safeNode}_top${rows.length}.csv`, headers, rows);
}

