const state = {
  datasets: [],
  dataset: "",
  scope: "default",
  session: null,
  selectedSeeds: new Set(),
  selectedExamples: new Set(),
  selectedSeedClass: "",
  selectedNode: null,
  selectedRun: null,
  latestGeneratedRun: null,
  lastNewIris: new Set(),
  nodePositions: new Map(),
  graphView: { x: 0, y: 0, scale: 1 },
  graphSize: { width: 720, height: 520 },
  dragState: null,
  alpha: 0,
  simulationFrame: null,
  graphPaused: false,
  fixedNodes: new Set(),
  nodeLabelBoxes: [],
  openrouterAvailable: false,
  graphSearch: "",
  neighborhoodOnly: false,
  neighborhoodDepth: 1,
  demoUndoneSteps: new Set(),
  workflowOpenSteps: new Set(),
  selectionListOrder: { seeds: null, examples: null },
  liveRun: null,
  expandedRunKey: null,
  sessionRequestId: 0,
};

const RANDOM_SEED_COUNT = 3;
const RANDOM_EXAMPLE_COUNT = 5;
const DRAG_THRESHOLD_PX = 4;
const DEMO_STEP_ORDER = ["loaded", "seeds", "examples", "validation", "evidence"];
const MIN_GRAPH_SCALE = 0.35;
const MAX_GRAPH_SCALE = 3;

const $ = (id) => document.getElementById(id);

function toast(message) {
  const el = $("toast");
  el.textContent = message;
  el.hidden = false;
  clearTimeout(el._timer);
  el._timer = setTimeout(() => {
    el.hidden = true;
  }, 5200);
}

function asCount(value) {
  return Number(value || 0).toLocaleString();
}

async function fetchJson(url, options = {}) {
  const response = await fetch(url, options);
  const text = await response.text();
  let data = {};
  if (text) {
    try {
      data = JSON.parse(text);
    } catch (error) {
      data = { detail: text };
    }
  }
  if (!response.ok) {
    const detail = data.detail || data.message || response.statusText;
    throw new Error(typeof detail === "string" ? detail : detail.message || JSON.stringify(detail));
  }
  return data;
}

function currentDataset() {
  return state.datasets.find((item) => item.name === state.dataset);
}

function currentScope() {
  const ds = currentDataset();
  return (ds?.scopes || []).find((item) => item.id === state.scope);
}

function resetGraphInteraction() {
  cancelAnimationFrame(state.simulationFrame);
  state.simulationFrame = null;
  state.nodePositions = new Map();
  state.fixedNodes = new Set();
  state.graphView = { x: 0, y: 0, scale: 1 };
  state.dragState = null;
  state.alpha = 0;
  state.nodeLabelBoxes = [];
}

function stopSimulation() {
  cancelAnimationFrame(state.simulationFrame);
  state.simulationFrame = null;
  state.alpha = 0;
}

function setKeyPill() {
  const el = $("key-pill");
  if (state.openrouterAvailable) {
    el.textContent = "OpenRouter ready";
    el.className = "pill";
  } else {
    el.textContent = "API key missing";
    el.className = "pill warn";
  }
  renderRunControls();
}

function setModePill(label, className = "pill") {
  const el = $("mode-pill");
  el.textContent = label;
  el.className = className;
}

function populateDatasetSelectors() {
  const datasetSelect = $("dataset-select");
  datasetSelect.innerHTML = "";
  for (const item of state.datasets) {
    const option = document.createElement("option");
    option.value = item.name;
    option.textContent = `${item.name} · ${item.domain || "endpoint"}`;
    datasetSelect.appendChild(option);
  }
  datasetSelect.value = state.dataset;
  populateScopeSelector();
}

function populateScopeSelector() {
  const scopeSelect = $("scope-select");
  scopeSelect.innerHTML = "";
  const ds = currentDataset();
  const scopes = ds?.scopes?.length ? ds.scopes : [{ id: "default", label: "Default endpoint" }];
  if (!scopes.find((scope) => scope.id === state.scope)) {
    state.scope = scopes[0].id;
  }
  for (const scope of scopes) {
    const option = document.createElement("option");
    option.value = scope.id;
    option.textContent = scope.label || scope.id;
    scopeSelect.appendChild(option);
  }
  scopeSelect.value = state.scope;
  renderArtifactStatus();
}

function renderArtifactStatus() {
  const ds = currentDataset();
  const scope = currentScope();
  const endpointLabel = scope?.endpoint_host || scope?.endpoint || ds?.endpoint || "not configured";
  const rows = [
    ["Selected endpoint", endpointLabel],
    ["Imported example questions", ds?.has_seed_questions ? "ready" : "missing"],
    ["Knowledge graph", scope?.has_bootstrap_kg ? "ready" : "missing"],
  ];
  $("artifact-status").innerHTML = rows.map(([label, value]) => (
    `<div class="status-row"><span>${label}</span><strong>${value}</strong></div>`
  )).join("");
}

async function loadDatasets() {
  const data = await fetchJson("/api/datasets");
  state.datasets = data.datasets || [];
  state.openrouterAvailable = Boolean(data.openrouter_available);
  if (!state.datasets.find((item) => item.name === state.dataset) && state.datasets.length) {
    state.dataset = state.datasets[0].name;
  }
  populateDatasetSelectors();
  setKeyPill();
}

async function loadSession() {
  const requestedDataset = state.dataset;
  const requestedScope = state.scope;
  const requestId = ++state.sessionRequestId;
  const url = `/api/session?dataset=${encodeURIComponent(requestedDataset)}&scope=${encodeURIComponent(requestedScope)}`;
  state.session = null;
  state.selectedSeeds = new Set();
  state.selectedExamples = new Set();
  state.selectedSeedClass = "";
  state.selectedNode = null;
  state.selectedRun = null;
  state.latestGeneratedRun = null;
  state.lastNewIris = new Set();
  state.graphSearch = "";
  state.neighborhoodOnly = false;
  state.expandedRunKey = null;
  resetGraphInteraction();
  renderSessionLoading();
  try {
    const session = await fetchJson(url);
    if (
      requestId !== state.sessionRequestId
      || requestedDataset !== state.dataset
      || requestedScope !== state.scope
    ) return;
    state.session = session;
    state.demoUndoneSteps = new Set();
    state.workflowOpenSteps = new Set();
    state.selectionListOrder = { seeds: null, examples: null };
    state.liveRun = null;
    setModePill(state.openrouterAvailable ? "Live ready" : "Local data loaded", state.openrouterAvailable ? "pill" : "pill warn");
    $("session-subtitle").textContent = `${state.session.dataset.name} · ${state.session.dataset.scope_label} · ${state.session.dataset.endpoint || "endpoint"}`;
    renderAll();
  } catch (error) {
    if (requestId !== state.sessionRequestId) return;
    state.session = null;
    renderMissingReplay(error.message);
  }
}

function renderSessionLoading() {
  const scope = currentScope();
  setModePill("Loading endpoint", "pill muted");
  $("session-subtitle").textContent = `${state.dataset} · ${scope?.label || state.scope}`;
  $("graph-caption").textContent = "Loading the selected local KG and generated-question log";
  $("stat-triples").textContent = "0";
  $("stat-nodes").textContent = "0";
  $("stat-predicates").textContent = "0";
  $("stat-questions").textContent = "0";
  $("graph-svg").innerHTML = "";
  $("triple-table").innerHTML = "";
  $("node-details").innerHTML = "";
  renderArtifactStatus();
  renderDemoScript();
  renderSeeds();
  renderExamples();
  renderRuns();
  renderGraphSearch();
  renderRunControls();
}

function renderMissingReplay(message) {
  state.graphSearch = "";
  $("session-subtitle").textContent = "Local dataset preparation required";
  $("graph-caption").textContent = `${message} Add example questions and build the local KG as described in README.md, then reload.`;
  $("stat-triples").textContent = "0";
  $("stat-nodes").textContent = "0";
  $("stat-predicates").textContent = "0";
  $("stat-questions").textContent = "0";
  $("graph-svg").innerHTML = "";
  $("triple-table").innerHTML = "";
  $("node-details").innerHTML = "";
  renderDemoScript();
  renderSeeds();
  renderExamples();
  renderRuns();
  renderGraphSearch();
  renderRunControls();
  if ($("run-status")) {
    $("run-status").textContent = "Prepare the example questions and local KG before starting a generation run.";
  }
}

function renderAll() {
  renderArtifactStatus();
  renderStats();
  renderGraphSearch();
  renderDemoScript();
  renderSeeds();
  renderExamples();
  renderRuns();
  renderGraph();
  if (state.selectedRun) {
    focusSelectedRunHighlights();
  }
  renderTriples();
  renderNodeDetails();
  renderRunControls();
}

function renderStats() {
  const graph = state.session?.graph || {};
  const stats = graph.stats || {};
  $("stat-triples").textContent = asCount(stats.triples);
  $("stat-nodes").textContent = asCount(stats.nodes);
  $("stat-predicates").textContent = asCount(stats.predicates);
  $("stat-questions").textContent = asCount((state.session?.runs || []).length);
  renderGraphCaption();
}

function baseGraphNodes() {
  return state.session?.graph?.nodes || [];
}

function selectedRunQueryGraph() {
  const graph = state.selectedRun?.query_graph;
  return graph && typeof graph === "object" ? graph : { nodes: [], edges: [] };
}

function graphNodes() {
  const baseNodes = baseGraphNodes();
  return uniqueGraphNodes([...baseNodes, ...selectedRunQueryOverlayNodes(baseNodes)]);
}

function graphEdgeKey(edge) {
  return JSON.stringify([edge.source || "", edge.predicate || edge.label || "", edge.target || ""]);
}

function uniqueGraphNodes(nodes) {
  const byId = new Map();
  for (const candidate of nodes) {
    if (!candidate?.id) continue;
    const existing = byId.get(candidate.id);
    if (!existing) {
      byId.set(candidate.id, { ...candidate });
      continue;
    }
    const classes = new Map(
      [...(existing.classes || []), ...(candidate.classes || [])]
        .filter((item) => item?.iri || item?.label)
        .map((item) => [item.iri || item.label, item]),
    );
    byId.set(candidate.id, {
      ...existing,
      ...candidate,
      label: existing.label || candidate.label,
      iri: existing.iri || candidate.iri,
      degree: Math.max(Number(existing.degree || 0), Number(candidate.degree || 0)),
      classes: Array.from(classes.values()),
      answer_entity: Boolean(existing.answer_entity || candidate.answer_entity),
      local_kg_evidence: Boolean(existing.local_kg_evidence || candidate.local_kg_evidence),
    });
  }
  return Array.from(byId.values());
}

function uniqueGraphEdges(edges) {
  const byTriple = new Map();
  for (const candidate of edges) {
    if (!candidate?.source || !candidate?.target) continue;
    const key = graphEdgeKey(candidate);
    const existing = byTriple.get(key);
    byTriple.set(key, existing ? {
      ...existing,
      ...candidate,
      queryEdge: Boolean(existing.queryEdge || candidate.queryEdge),
      local_kg_evidence: Boolean(existing.local_kg_evidence || candidate.local_kg_evidence),
    } : { ...candidate });
  }
  return Array.from(byTriple.values());
}

function graphEdgePairKey(edge) {
  return [edge.source, edge.target].sort().join("\u0000");
}

function layoutParallelEdges(edges) {
  const groups = new Map();
  for (const edge of edges) {
    const key = graphEdgePairKey(edge);
    if (!groups.has(key)) groups.set(key, []);
    groups.get(key).push(edge);
  }
  const laidOut = [];
  for (const group of groups.values()) {
    group.sort((a, b) => graphEdgeKey(a).localeCompare(graphEdgeKey(b)));
    const midpoint = (group.length - 1) / 2;
    group.forEach((edge, index) => {
      laidOut.push({
        ...edge,
        parallelIndex: index,
        parallelCount: group.length,
        parallelOffset: (index - midpoint) * 22,
      });
    });
  }
  return laidOut;
}

function graphEdges() {
  const baseEdges = state.session?.graph?.edges || [];
  if (!state.selectedRun) return layoutParallelEdges(uniqueGraphEdges(baseEdges));
  const queryEdges = selectedRunQueryGraph().edges || [];
  const queryKeys = new Set(queryEdges.map(graphEdgeKey));
  const baseKeys = new Set(baseEdges.map(graphEdgeKey));
  return layoutParallelEdges(uniqueGraphEdges([
    ...baseEdges.map((edge) => ({ ...edge, queryEdge: queryKeys.has(graphEdgeKey(edge)) })),
    ...queryEdges
      .filter((edge) => !baseKeys.has(graphEdgeKey(edge)))
      .map((edge) => ({ ...edge, queryEdge: true })),
  ]));
}

function selectedRunQueryNodeIds() {
  return new Set((selectedRunQueryGraph().nodes || []).map((node) => node.id).filter(Boolean));
}

function selectedRunAnswerNodeIds() {
  return new Set(
    (selectedRunQueryGraph().nodes || [])
      .filter((node) => node.answer_entity || node.answerEntity)
      .map((node) => node.id)
      .filter(Boolean),
  );
}

function selectedRunQueryOverlayNodes(baseNodes) {
  if (!state.selectedRun) return [];
  const existingIds = new Set(baseNodes.map((node) => node.id));
  return (selectedRunQueryGraph().nodes || [])
    .filter((node) => node.id && !existingIds.has(node.id))
    .map((node) => ({
      ...node,
      classes: node.classes || [],
      runOverlay: true,
      localKgEvidence: Boolean(node.local_kg_evidence),
    }));
}

function selectedRunHighlightCounts() {
  const counts = { query: 0, answers: 0, edges: 0, overlays: 0 };
  const highlights = graphHighlightSets();
  for (const node of graphNodes()) {
    const flags = nodeWorkflowFlags(node, highlights);
    if (flags.sparqlEntity) counts.query += 1;
    if (flags.answerEntity) counts.answers += 1;
    if (flags.runOverlay) counts.overlays += 1;
  }
  counts.edges = graphEdges().filter((edge) => edge.queryEdge).length;
  return counts;
}

function renderGraphCaption() {
  const caption = $("graph-caption");
  if (!caption) return;
  const stats = state.session?.graph?.stats || {};
  if (!state.selectedRun) {
    caption.textContent = `${asCount(stats.shown_edges)} shown edges · ${asCount(stats.triples)} triples in local KG`;
    return;
  }
  const counts = selectedRunHighlightCounts();
  const queryGraph = selectedRunQueryGraph();
  if (!counts.edges) {
    caption.textContent = queryGraph.message || "No matching triples were found in the local KG cache.";
    return;
  }
  const overlay = counts.overlays
    ? ` · ${asCount(counts.overlays)} query terms outside the displayed local-KG sample`
    : "";
  const endpointWitnesses = Number(queryGraph.endpoint_result_triples || 0);
  const source = endpointWitnesses
    ? ` · ${asCount(endpointWitnesses)} triples from the endpoint query witness`
    : "";
  caption.textContent = `Selected question · ${asCount(counts.edges)} matching KG triples · ${asCount(counts.query)} query terms · ${asCount(counts.answers)} returned answers${source}${overlay}`;
}

function nodeSearchText(node) {
  return `${node.label || ""} ${node.iri || ""} ${node.id || ""} ${node.kind || ""}`.toLowerCase();
}

function graphSearchMatches() {
  const query = state.graphSearch.trim().toLowerCase();
  if (!query) return new Set();
  const matches = new Set();
  for (const node of graphNodes()) {
    if (nodeSearchText(node).includes(query)) {
      matches.add(node.id);
    }
  }
  return matches;
}

function graphHighlightSets() {
  return {
    searchMatches: graphSearchMatches(),
    classSeedIris: seedIrisForSelectedClass(),
    queryNodeIds: selectedRunQueryNodeIds(),
    answerNodeIds: selectedRunAnswerNodeIds(),
  };
}

function nodeWorkflowFlags(node, highlights = graphHighlightSets()) {
  const iri = node?.iri || "";
  const runSelected = Boolean(state.selectedRun);
  const sparqlEntity = Boolean(node?.id && highlights.queryNodeIds.has(node.id));
  const answerEntity = Boolean(node?.id && highlights.answerNodeIds.has(node.id));
  return {
    clicked: state.selectedNode?.id === node?.id,
    search: highlights.searchMatches.has(node?.id),
    classSeed: Boolean(!runSelected && iri && highlights.classSeedIris?.has(iri)),
    localKg: !node?.runOverlay || Boolean(node?.localKgEvidence),
    runOverlay: Boolean(node?.runOverlay),
    seed: Boolean(!runSelected && iri && state.selectedSeeds.has(iri)),
    newLocal: Boolean(!runSelected && iri && state.lastNewIris.has(iri)),
    sparqlEntity,
    answerEntity,
    runContextDim: runSelected && !sparqlEntity && !answerEntity,
  };
}

function nodeWorkflowClasses(flags) {
  return [
    flags.localKg ? "local-kg" : "",
    flags.runOverlay ? "run-overlay" : "",
    flags.classSeed ? "class-filter-match" : "",
    flags.seed ? "seeded" : "",
    flags.newLocal ? "new-local" : "",
    flags.sparqlEntity ? "sparql-entity" : "",
    flags.answerEntity ? "answer-entity" : "",
    flags.runContextDim ? "run-context-dim" : "",
    flags.clicked ? "selected" : "",
    flags.search ? "search-match" : "",
  ].filter(Boolean).join(" ");
}

function nodeWorkflowShape(node, flags) {
  if (flags.newLocal) return "newLocal";
  if (node?.kind === "literal") return "literal";
  if (node?.kind === "blank") return "blank";
  return "local";
}

function activeNeighborhoodAnchors() {
  const anchors = new Set();
  const highlights = graphHighlightSets();
  for (const node of graphNodes()) {
    const flags = nodeWorkflowFlags(node, highlights);
    if (
      flags.clicked ||
      flags.search ||
      flags.classSeed ||
      flags.seed ||
      flags.newLocal ||
      flags.sparqlEntity ||
      flags.answerEntity
    ) {
      anchors.add(node.id);
    }
  }
  return anchors;
}

function neighborhoodNodeIds() {
  if (!state.neighborhoodOnly) return null;
  const anchors = activeNeighborhoodAnchors();
  if (!anchors.size) return null;
  const adjacency = new Map(graphNodes().map((node) => [node.id, new Set()]));
  for (const edge of graphEdges()) {
    if (!adjacency.has(edge.source) || !adjacency.has(edge.target)) continue;
    adjacency.get(edge.source).add(edge.target);
    adjacency.get(edge.target).add(edge.source);
  }
  const seen = new Set(anchors);
  let frontier = new Set(anchors);
  for (let depth = 0; depth < state.neighborhoodDepth; depth += 1) {
    const next = new Set();
    for (const id of frontier) {
      for (const neighbor of adjacency.get(id) || []) {
        if (!seen.has(neighbor)) {
          seen.add(neighbor);
          next.add(neighbor);
        }
      }
    }
    frontier = next;
    if (!frontier.size) break;
  }
  return seen;
}

function visibleGraphData() {
  const allNodes = graphNodes();
  const allEdges = graphEdges();
  const visibleIds = neighborhoodNodeIds();
  if (!visibleIds) {
    return {
      nodes: allNodes,
      edges: allEdges,
      visibleIds: null,
      totalNodes: allNodes.length,
      totalEdges: allEdges.length,
    };
  }
  return {
    nodes: allNodes.filter((node) => visibleIds.has(node.id)),
    edges: allEdges.filter((edge) => visibleIds.has(edge.source) && visibleIds.has(edge.target)),
    visibleIds,
    totalNodes: allNodes.length,
    totalEdges: allEdges.length,
  };
}

function renderGraphSearch() {
  const input = $("node-search-input");
  if (!input) return;
  if (input.value !== state.graphSearch) {
    input.value = state.graphSearch;
  }
  const matches = graphSearchMatches();
  const query = state.graphSearch.trim();
  const visible = visibleGraphData();
  const filterText = state.neighborhoodOnly ? ` · ${asCount(visible.nodes.length)} shown` : "";
  $("node-search-count").textContent = query ? `${asCount(matches.size)} matches${filterText}` : (state.neighborhoodOnly ? `${asCount(visible.nodes.length)} shown` : "Search graph");
  $("focus-search-button").disabled = matches.size === 0;
  $("clear-search-button").disabled = !query;
  const neighborhoodToggle = $("neighborhood-toggle");
  const neighborhoodDepth = $("neighborhood-depth");
  if (neighborhoodToggle) {
    neighborhoodToggle.checked = state.neighborhoodOnly;
  }
  if (neighborhoodDepth) {
    neighborhoodDepth.value = String(state.neighborhoodDepth);
    neighborhoodDepth.disabled = !state.neighborhoodOnly;
  }
}

function renderDemoScript() {
  const list = $("demo-script-steps");
  if (!list) return;
  const steps = demoScriptSteps();
  let priorStepsDone = true;
  const viewSteps = steps.map((step, index) => {
    const rawDone = Boolean(step.done && !state.demoUndoneSteps.has(step.key));
    const done = priorStepsDone && rawDone;
    const status = done ? "done" : (priorStepsDone ? "active" : "pending");
    priorStepsDone = priorStepsDone && done;
    return { ...step, done, status };
  });
  list.innerHTML = viewSteps.map((step, index) => {
    const status = step.status;
    const runningStep = step.key === "validation" && state.liveRun?.running;
    const action = runningStep ? "" : (status === "done" ? "undo" : (status === "active" ? "advance" : ""));
    const label = runningStep ? "running" : (status === "done" ? "done" : (status === "active" ? "next" : "pending"));
    const disabled = action ? "" : " disabled";
    const open = status === "active" || state.workflowOpenSteps.has(step.key) ? " open" : "";
    const detailId = step.key === "seeds" ? "seed-count"
      : (step.key === "examples" ? "example-count" : `${step.key}-step-detail`);
    return `<li class="${status}" data-demo-step="${escapeAttr(step.key)}">
      <details class="workflow-step" data-workflow-step="${escapeAttr(step.key)}"${open}>
        <summary class="workflow-step-summary">
          <span class="step-index">${index + 1}</span>
          <div><b>${escapeHtml(step.label)}</b><small id="${escapeAttr(detailId)}">${escapeHtml(step.detail)}</small></div>
          <button type="button" class="step-status" data-demo-step="${escapeAttr(step.key)}" data-demo-action="${escapeAttr(action)}"${disabled}>${label}</button>
        </summary>
        <div class="workflow-step-content">${renderDemoStepContent(step)}</div>
      </details>
    </li>`;
  }).join("");
  for (const button of list.querySelectorAll("[data-demo-action]")) {
    const action = button.getAttribute("data-demo-action");
    if (!action) continue;
    button.addEventListener("click", (event) => {
      event.preventDefault();
      event.stopPropagation();
      handleDemoStepAction(button.getAttribute("data-demo-step"), action);
    });
  }
  for (const details of list.querySelectorAll("[data-workflow-step]")) {
    details.addEventListener("toggle", () => {
      const key = details.getAttribute("data-workflow-step");
      if (!key) return;
      const status = details.closest("li")?.className || "";
      if (details.open) {
        if (status !== "active") {
          state.workflowOpenSteps.add(key);
        }
      } else {
        state.workflowOpenSteps.delete(key);
        if (key === "seeds" || key === "examples") {
          prioritizeSelectionList(key);
          if (key === "seeds") renderSeeds();
          if (key === "examples") renderExamples();
        }
      }
    });
  }
  const latestButton = $("open-latest-run-button");
  if (latestButton) {
    latestButton.addEventListener("click", () => {
      selectRun(state.latestGeneratedRun);
      openSelectedRunDetails();
    });
  }
  bindOptionalClick("random-seeds-button", randomSelectSeeds);
  bindOptionalClick("clear-seeds-button", clearSeeds);
  bindOptionalClick("random-examples-button", randomSelectExamples);
  bindOptionalClick("clear-examples-button", clearExamples);
  bindOptionalClick("generate-run-button", generateRun);
  const button = $("demo-reset-button");
  if (button) {
    button.disabled = !state.session;
  }
  const caption = $("demo-script-caption");
  if (caption) {
    caption.textContent = state.openrouterAvailable
      ? "Live path: select seed entities, select example questions, generate, inspect the appended run"
      : "Local KG loaded; configure OPENROUTER_API_KEY to run live generation";
  }
}

function bindOptionalClick(id, handler) {
  const button = $(id);
  if (!button) return;
  button.addEventListener("click", handler);
}

function renderDemoStepContent(step) {
  if (step.key === "loaded") {
    const stats = state.session?.graph?.stats || {};
    const endpoint = state.session?.dataset?.endpoint || "endpoint";
    return `<div class="workflow-note">The local bootstrap KG is the visible context for this generation session.</div>
      <div class="workflow-mini-stats">
        <div><strong>${asCount(stats.triples)}</strong><span>triples</span></div>
        <div><strong>${asCount(stats.nodes)}</strong><span>nodes</span></div>
        <div><strong>${asCount(stats.predicates)}</strong><span>predicates</span></div>
      </div>
      <code class="path-line">${escapeHtml(endpoint)}</code>`;
  }
  if (step.key === "seeds") {
    return `${renderSeedClassControls()}
      <div class="button-row seed-actions">
        <button id="random-seeds-button" type="button" title="Randomly select seed entities">Random seeds</button>
        <button id="clear-seeds-button" type="button" title="Clear selected seed entities">Clear</button>
      </div>
      <div id="seed-list" class="seed-list"></div>`;
  }
  if (step.key === "examples") {
    return `<div class="button-row seed-actions">
        <button id="random-examples-button" type="button" title="Randomly select example questions">Random example questions</button>
        <button id="clear-examples-button" type="button" title="Clear selected example questions">Clear</button>
      </div>
      <div id="example-list" class="example-list"></div>`;
  }
  if (step.key === "validation") {
    const liveSeedCount = state.liveRun?.seedCount ?? state.selectedSeeds.size;
    const liveExampleCount = state.liveRun?.exampleCount ?? state.selectedExamples.size;
    const latestRun = state.latestGeneratedRun;
    return `<div class="run-summary">
        <div><span id="run-seed-total">${asCount(liveSeedCount)}</span><small>selected seed entities</small></div>
        <div><span id="run-example-total">${asCount(liveExampleCount)}</span><small>selected example questions</small></div>
      </div>
      <div id="run-status" class="run-status">Select seed entities and example questions, then generate.</div>
      ${renderLiveRunProgress()}
      ${latestRun ? renderGenerationArtifacts(latestRun, { compact: true }) : ""}
      <div class="button-row">
        <button id="generate-run-button" type="button" title="Generate a question and SPARQL query">Generate</button>
      </div>`;
  }
  if (step.key === "evidence") {
    return renderLatestRunEvidence();
  }
  return "";
}

function renderLiveRunProgress() {
  const liveRun = state.liveRun;
  if (!liveRun) return "";
  const active = liveRun.phase || liveRun.status || "queued";
  const phases = [
    ["prepare", "Inputs + KG"],
    ["examples", "Example questions"],
    ["endpoint_check", "Endpoint check"],
    ["expand", "Fetch endpoint triples"],
    ["prompt", "Build LLM prompt"],
    ["openrouter", "OpenRouter"],
    ["parse", "Parse generated YAML"],
    ["validate", "Execute generated SPARQL"],
    ["repair", "Repair failed SPARQL"],
    ["judge", "LLM-as-Judge"],
    ["accepted", "Store accepted run"],
  ];
  const phaseAliases = {
    queued: "prepare",
    starting: "prepare",
    running: "expand",
    expand_error: "expand",
    merge: "expand",
    rejected: "validate",
    judge_error: "judge",
    failed: "validate",
    complete: liveRun.resultStatus === "accepted"
      ? "accepted"
      : (liveRun.failureCategory === "Endpoint unavailable" ? "endpoint_check" : "validate"),
    persist: "accepted",
  };
  const normalizedActive = phaseAliases[active] || active;
  const activeIndex = Math.max(0, phases.findIndex(([key]) => key === normalizedActive));
  const failed = active === "failed" || active === "rejected" || liveRun.resultStatus === "rejected";
  const items = phases.map(([key, label], index) => {
    let className = index < activeIndex || liveRun.resultStatus === "accepted" ? "done" : "";
    if (key === normalizedActive && liveRun.running) className = "active";
    if (failed && index === Math.min(activeIndex, phases.length - 1)) className = "failed";
    return `<li class="${className}"><span></span>${escapeHtml(label)}</li>`;
  }).join("");
  const elapsed = liveRun.startedAt ? `${Math.max(0, Math.round((Date.now() - liveRun.startedAt) / 1000))}s` : "0s";
  return `<div class="live-progress">
    <ol>${items}</ol>
    <small>${escapeHtml(liveRunStatusMessage(liveRun))} · ${escapeHtml(elapsed)}</small>
    ${renderLiveRunSummary(liveRun)}
  </div>`;
}

function liveRunStatusMessage(liveRun) {
  const latest = latestProgressEvent(liveRun);
  if (!latest) return liveRun.message || "Live run in progress";
  const phase = progressPhaseLabel(latest.phase || liveRun.phase || liveRun.status || "running");
  const details = latest.details || {};
  if (details.candidate_index && details.candidate_total) {
    return `${phase}: endpoint query entity ${details.candidate_index} of ${details.candidate_total}`;
  }
  return liveRun.message || latest.message || phase;
}

function renderLiveRunSummary(liveRun) {
  const events = liveRun.events || [];
  if (!events.length) return "";
  const latest = latestProgressEvent(liveRun) || {};
  const latestDetails = latest.details || {};
  const candidateEvent = latestEventWith(events, (event) => event.details?.candidate_index && event.details?.candidate_total);
  const resultEvent = latestEventWith(events, (event) => event.details?.triples_returned !== undefined || event.details?.fresh_triples_added !== undefined);
  const errorEvent = latestEventWith(events, (event) => event.phase === "expand_error" || event.details?.error);
  const rows = [];
  if (candidateEvent) {
    const details = candidateEvent.details || {};
    rows.push(["Query entity", `${details.candidate_index} of ${details.candidate_total}`]);
  }
  if (latestDetails.iri) {
    rows.push(["Entity", compactValueLabel(String(latestDetails.iri))]);
  }
  if (latestDetails.source) {
    rows.push(["Why queried", expansionSourceLabel(latestDetails.source)]);
  }
  if (resultEvent) {
    const details = resultEvent.details || {};
    const returned = details.triples_returned !== undefined ? `${details.triples_returned} returned` : "";
    const runAdded = details.fresh_triples_added !== undefined ? `${details.fresh_triples_added} added to this run subgraph` : "";
    rows.push(["Endpoint result", [returned, runAdded].filter(Boolean).join(" · ")]);
  }
  if (errorEvent && errorEvent === latest) {
    rows.push(["Issue", String(errorEvent.details?.error || errorEvent.message || "Endpoint triple fetch failed")]);
  }
  if (!rows.length) return "";
  return `<div class="live-progress-summary">
    ${rows.map(([label, value]) => `<div><b>${escapeHtml(label)}</b><span>${escapeHtml(value)}</span></div>`).join("")}
  </div>`;
}

function latestProgressEvent(liveRun) {
  const events = liveRun.events || [];
  return events.length ? events[events.length - 1] : null;
}

function latestEventWith(events, predicate) {
  for (let index = events.length - 1; index >= 0; index -= 1) {
    if (predicate(events[index])) return events[index];
  }
  return null;
}

function progressPhaseLabel(phase) {
  const labels = {
    prepare: "Inputs",
    examples: "Example questions",
    endpoint_check: "Endpoint check",
    expand: "Endpoint triple fetch",
    expand_error: "Endpoint error",
    merge: "Local KG cache update",
    prompt: "Prompt construction",
    openrouter: "OpenRouter",
    parse: "Parse generated YAML",
    validate: "Execute generated SPARQL",
    repair: "Repair failed SPARQL",
    judge: "LLM-as-Judge",
    judge_error: "Judge unavailable",
    accepted: "Validation passed",
    rejected: "Validation failed",
    failed: "Failed",
  };
  return labels[phase] || phase;
}

function renderLatestRunEvidence() {
  const run = state.latestGeneratedRun;
  if (!run) {
    return `<div class="run-status">After a live run, the generated question, SPARQL result rows, and local KG cache update appear here and in the collapsed list at the bottom.</div>`;
  }
  const validation = run.validation || {};
  const kg = run.kg_delta || {};
  return `<div class="run-status"><strong>${escapeHtml(run.accepted ? "Validation passed" : (run.status === "rejected" ? "Validation failed" : (run.status || "Stored")))}</strong><br>${escapeHtml(runQuestionLabel(run))}</div>
    <div class="run-log-grid compact-grid">
      <div><strong>SPARQL result rows</strong><span>${escapeHtml(formatRunRows(validation))}</span></div>
      <div><strong>Local KG cache update</strong><span>${escapeHtml(formatRunKgSummary(kg))}</span></div>
      <div><strong>Endpoint</strong><span>${escapeHtml(run.endpoint || state.session?.dataset?.endpoint || "")}</span></div>
      <div><strong>Model</strong><span>${escapeHtml(run.model || "model not stored")}</span></div>
      <div><strong>LLM-as-Judge</strong><span>${escapeHtml(formatJudgeSummary(run.llm_judge || {}))}</span></div>
    </div>
    ${renderExpansionSummary(kg)}
    ${renderGenerationArtifacts(run, { compact: true, skipExpansion: true })}
    ${renderRegeneratePrompt(run)}
    <button id="open-latest-run-button" type="button">Open in Generated Question Log</button>`;
}

function isRejectedRun(run) {
  return Boolean(run && !run.accepted && (run.status === "rejected" || run.validation?.accepted === false));
}

function runQuestionLabel(run) {
  const question = String(run?.question || "").trim();
  if (question) return question;
  const category = run?.diagnostics?.failure_category || "";
  if (category === "Endpoint unavailable") {
    return "Endpoint unavailable before question generation";
  }
  if (category === "Endpoint triple fetch error") {
    return "No endpoint triples fetched, so no question was generated";
  }
  if (category === "OpenRouter error") {
    return "OpenRouter failed before a question was generated";
  }
  if (category === "OpenRouter parse error" || category === "Repair parse error") {
    return "Model response could not be parsed into a question";
  }
  if (category === "Missing SPARQL" || category === "Repair missing SPARQL") {
    return "Generated question was missing SPARQL";
  }
  if (run?.status === "rejected") {
    return "No accepted question generated";
  }
  return "Question text not stored";
}

function regenerateSelection(run) {
  const seeds = (run?.selected_seed_entities || []).map((seed) => seed.iri).filter(Boolean);
  const examples = (run?.selected_examples || []).map((example) => example.id).filter(Boolean);
  return { seeds, examples };
}

function canRegenerateRun(run) {
  const selection = regenerateSelection(run);
  return Boolean(
    state.session &&
    state.openrouterAvailable &&
    !state.liveRun?.running &&
    selection.seeds.length &&
    selection.examples.length
  );
}

function rejectedRunReason(run) {
  const diagnostics = run?.diagnostics || {};
  return diagnostics.failure_reason || run?.error || run?.validation?.message || "Validation did not accept this generated question.";
}

function renderRegeneratePrompt(run) {
  if (!isRejectedRun(run)) return "";
  const selection = regenerateSelection(run);
  const canRegenerate = canRegenerateRun(run);
  const disabled = canRegenerate ? "" : " disabled";
  const missingSelection = !selection.seeds.length || !selection.examples.length;
  const helper = missingSelection
    ? "This older run does not store enough seed/example metadata. Select seed entities and example questions, then generate again."
    : "Regenerate with the same selected seed entities and example questions. If this was an endpoint outage, choose a backup endpoint first.";
  return `<div class="regenerate-prompt">
    <div>
      <strong>Question rejected</strong>
      <span>${escapeHtml(rejectedRunReason(run))}</span>
      <small>${escapeHtml(helper)}</small>
    </div>
    <button type="button" data-regenerate-run${disabled}>Regenerate</button>
  </div>`;
}

function demoScriptSteps() {
  const nodeCount = state.session?.graph?.nodes?.length || 0;
  const seedCount = state.selectedSeeds.size;
  const exampleCount = state.selectedExamples.size;
  const run = state.latestGeneratedRun;
  const liveRun = state.liveRun || {};
  const validation = run?.validation || {};
  const kg = run?.kg_delta || {};
  const hasValidation = Boolean(
    run && (
      validation.accepted ||
      validation.status ||
      validation.row_count !== null && validation.row_count !== undefined ||
      (validation.bindings || []).length
    ),
  );
  const hasKgEvidence = Boolean(run && (
    kg.fresh_triples !== null && kg.fresh_triples !== undefined ||
    kg.new_triples !== null && kg.new_triples !== undefined ||
    run.question
  ));
  return [
    {
      key: "loaded",
      label: "KG loaded",
      detail: state.demoUndoneSteps.has("loaded") ? "KG step reset" : `${asCount(nodeCount)} graph nodes`,
      done: nodeCount > 0,
    },
    {
      key: "seeds",
      label: "Seed entities selected",
      detail: seedCount ? `${asCount(seedCount)} selected seed entities` : "Use Random seed entities",
      done: seedCount > 0,
    },
    {
      key: "examples",
      label: "Example questions selected",
      detail: exampleCount ? `${asCount(exampleCount)} selected example questions` : "Use Random example questions",
      done: exampleCount > 0,
    },
    {
      key: "validation",
      label: "Generate question and execute SPARQL",
      detail: liveRun.message || (run ? `${run.accepted ? "validation passed" : (run.status || "stored")} · ${formatRunRows(validation)}` : "Click Generate for a live run"),
      done: hasValidation,
    },
    {
      key: "evidence",
      label: "Append question and update local KG cache",
      detail: state.demoUndoneSteps.has("evidence") && hasKgEvidence ? "Evidence hidden; click next to restore" : (hasKgEvidence ? `Logged below · ${formatRunKgSummary(kg)}` : "New run appears in the bottom list"),
      done: hasKgEvidence,
    },
  ];
}

function handleDemoStepAction(key, action) {
  if (action === "undo") {
    undoDemoStep(key);
  } else if (action === "advance") {
    advanceDemoStep(key);
  }
}

function markStepAndDownstreamUndone(key) {
  const start = DEMO_STEP_ORDER.indexOf(key);
  if (start < 0) return;
  for (const step of DEMO_STEP_ORDER.slice(start)) {
    state.demoUndoneSteps.add(step);
    state.workflowOpenSteps.delete(step);
  }
}

function clearStepAndUpstreamDone(key) {
  const index = DEMO_STEP_ORDER.indexOf(key);
  if (index < 0) return;
  for (const step of DEMO_STEP_ORDER.slice(0, index + 1)) {
    state.demoUndoneSteps.delete(step);
  }
}

function undoDemoStep(key) {
  markStepAndDownstreamUndone(key);
  if (key === "loaded") {
    state.selectedSeeds = new Set();
    state.selectedExamples = new Set();
    state.selectedRun = null;
    state.latestGeneratedRun = null;
    state.lastNewIris = new Set();
    state.liveRun = null;
    state.expandedRunKey = null;
  } else if (key === "seeds") {
    state.selectedSeeds = new Set();
    state.selectedExamples = new Set();
    state.selectedRun = null;
    state.latestGeneratedRun = null;
    state.lastNewIris = new Set();
    state.liveRun = null;
    state.expandedRunKey = null;
  } else if (key === "examples") {
    state.selectedExamples = new Set();
    state.selectedRun = null;
    state.latestGeneratedRun = null;
    state.lastNewIris = new Set();
    state.liveRun = null;
    state.expandedRunKey = null;
  } else if (key === "validation") {
    state.selectedRun = null;
    state.latestGeneratedRun = null;
    state.lastNewIris = new Set();
    state.liveRun = null;
    state.expandedRunKey = null;
  } else if (key === "evidence") {
    state.lastNewIris = new Set();
  }
  renderWorkflowState();
  toast("Step undone");
}

function advanceDemoStep(key) {
  if (key === "loaded") {
    clearStepAndUpstreamDone("loaded");
    renderWorkflowState();
    return;
  }
  if (key === "seeds") {
    randomSelectSeeds();
    return;
  }
  if (key === "examples") {
    randomSelectExamples();
    return;
  }
  if (key === "validation") {
    focusGenerateAction();
    return;
  }
  if (key === "evidence") {
    state.demoUndoneSteps.delete("evidence");
    selectRun(state.latestGeneratedRun);
    openSelectedRunDetails();
  }
}

function focusGenerateAction() {
  const button = $("generate-run-button");
  if (!button) return;
  button.focus();
  button.classList.add("attention");
  setTimeout(() => button.classList.remove("attention"), 1200);
  toast(state.openrouterAvailable
    ? "Use Generate to run endpoint expansion, OpenRouter generation, and validation"
    : "Configure OPENROUTER_API_KEY before running live generation");
}

function captureScrollState() {
  const captureList = (id) => {
    const el = $(id);
    const details = el?.closest("details");
    if (!el || !details?.open) return null;
    return { top: el.scrollTop, left: el.scrollLeft };
  };
  return {
    pageTop: document.scrollingElement?.scrollTop ?? window.scrollY,
    controlTop: document.querySelector(".control-column")?.scrollTop ?? 0,
    seedList: captureList("seed-list"),
    exampleList: captureList("example-list"),
  };
}

function restoreScrollState(scrollState) {
  if (!scrollState) return;
  const restoreList = (id, value) => {
    if (!value) return;
    const el = $(id);
    if (!el) return;
    el.scrollTop = value.top;
    el.scrollLeft = value.left;
  };
  const apply = () => {
    const control = document.querySelector(".control-column");
    if (control) control.scrollTop = scrollState.controlTop;
    if (document.scrollingElement) {
      document.scrollingElement.scrollTop = scrollState.pageTop;
    }
    restoreList("seed-list", scrollState.seedList);
    restoreList("example-list", scrollState.exampleList);
  };
  apply();
  requestAnimationFrame(apply);
}

function renderWorkflowState() {
  const scrollState = captureScrollState();
  renderDemoScript();
  renderSeeds();
  renderExamples();
  renderRuns();
  renderRunControls();
  refreshGraphContext();
  markSelectedRun();
  restoreScrollState(scrollState);
}

function resetLiveWorkflow() {
  if (!state.session) return;
  state.demoUndoneSteps = new Set();
  state.workflowOpenSteps = new Set();
  state.selectionListOrder = { seeds: null, examples: null };
  state.selectedSeeds = new Set();
  state.selectedExamples = new Set();
  state.selectedSeedClass = "";
  state.selectedRun = null;
  state.latestGeneratedRun = null;
  state.lastNewIris = new Set();
  state.liveRun = null;
  state.expandedRunKey = null;
  renderAll();
  toast("Live workflow reset");
}

function openSelectedRunDetails() {
  const runs = state.session?.runs || [];
  const index = runs.indexOf(state.selectedRun);
  if (index < 0) return;
  const el = document.querySelector(`[data-run="${index}"]`);
  if (el) {
    el.open = true;
  }
}

function graphSeedClasses() {
  return state.session?.graph?.seed_classes || [];
}

function seedHasClass(seed, classIri = state.selectedSeedClass) {
  if (!classIri) return true;
  return (seed.classes || []).some((cls) => cls.iri === classIri);
}

function filteredSeedEntities() {
  return (state.session?.graph?.seed_entities || []).filter((seed) => seed.iri && seedHasClass(seed));
}

function seedIrisForSelectedClass() {
  if (!state.selectedSeedClass) return new Set();
  return new Set(filteredSeedEntities().map((seed) => seed.iri));
}

function selectedSeedClassLabel() {
  if (!state.selectedSeedClass) return "all RDF classes";
  const record = graphSeedClasses().find((cls) => cls.iri === state.selectedSeedClass);
  return record?.label || compactValueLabel(state.selectedSeedClass);
}

function seedClassBadges(seed) {
  const classes = (seed.classes || []).slice(0, 2);
  if (!classes.length) return "";
  return `<span class="seed-classes">${classes.map((cls) => escapeHtml(cls.label || compactValueLabel(cls.iri || ""))).join(" · ")}</span>`;
}

function renderSeedClassControls() {
  const classes = graphSeedClasses();
  if (!classes.length) {
    return `<div class="seed-class-panel">
      <span>No RDF classes or local entity categories were found in the displayed seed candidates; random selection uses all seed entities.</span>
    </div>`;
  }
  const chips = [
    `<button type="button" class="class-chip${state.selectedSeedClass ? "" : " active"}" data-seed-class="">All classes</button>`,
    ...classes.slice(0, 12).map((cls) => {
      const active = state.selectedSeedClass === cls.iri ? " active" : "";
      return `<button type="button" class="class-chip${active}" data-seed-class="${escapeAttr(cls.iri)}">
        ${escapeHtml(cls.label || compactValueLabel(cls.iri || ""))}
        <small>${asCount(cls.count)}</small>
      </button>`;
    }),
  ];
  return `<div class="seed-class-panel">
    <span>Random seed entities prefer concrete dataset entities. Choose a class chip to override that default.</span>
    <div class="class-chip-row">${chips.join("")}</div>
  </div>`;
}

function updateSeedClassChipStates() {
  for (const button of document.querySelectorAll("[data-seed-class]")) {
    const value = button.getAttribute("data-seed-class") || "";
    button.classList.toggle("active", value === state.selectedSeedClass);
  }
}

function selectionListSource(key) {
  if (key === "seeds") {
    return {
      items: state.session?.graph?.seed_entities || [],
      selected: state.selectedSeeds,
      getId: (seed) => seed.iri,
    };
  }
  return {
    items: state.session?.example_questions || [],
    selected: state.selectedExamples,
    getId: (example) => example.id,
  };
}

function selectedFirstOrder(key) {
  const { items, selected, getId } = selectionListSource(key);
  return items
    .map((item, originalIndex) => ({ id: getId(item), originalIndex }))
    .sort((left, right) => {
      const leftSelected = selected.has(left.id);
      const rightSelected = selected.has(right.id);
      if (leftSelected && !rightSelected) return -1;
      if (!leftSelected && rightSelected) return 1;
      return left.originalIndex - right.originalIndex;
    })
    .map((entry) => entry.id)
    .filter(Boolean);
}

function randomSeedCandidates() {
  return filteredSeedEntities();
}

function randomSeedPoolLabel() {
  return selectedSeedClassLabel();
}

function prioritizeSelectionList(key) {
  if (key !== "seeds" && key !== "examples") return;
  state.selectionListOrder[key] = selectedFirstOrder(key);
}

function orderedSelectionItems(key, items, getId) {
  const order = state.selectionListOrder[key];
  if (!order?.length) {
    return items.map((item, originalIndex) => ({ item, originalIndex }));
  }
  const indexById = new Map(order.map((id, index) => [id, index]));
  return items
    .map((item, originalIndex) => ({ item, originalIndex, id: getId(item) }))
    .sort((left, right) => {
      const leftRank = indexById.has(left.id) ? indexById.get(left.id) : order.length + left.originalIndex;
      const rightRank = indexById.has(right.id) ? indexById.get(right.id) : order.length + right.originalIndex;
      return leftRank - rightRank || left.originalIndex - right.originalIndex;
    });
}

function renderSeeds() {
  const allSeeds = state.session?.graph?.seed_entities || [];
  const seeds = filteredSeedEntities();
  const selectedCount = state.selectedSeeds.size;
  const countEl = $("seed-count");
  const listEl = $("seed-list");
  if (countEl) {
    const classText = state.selectedSeedClass ? ` · ${selectedSeedClassLabel()}` : "";
    countEl.textContent = `${asCount(selectedCount)} selected · ${asCount(seeds.length)} shown · ${asCount(allSeeds.length)} available${classText}`;
  }
  if (listEl) {
    listEl.innerHTML = orderedSelectionItems("seeds", seeds, (seed) => seed.iri).map(({ item: seed, originalIndex }) => {
      const active = state.selectedSeeds.has(seed.iri) ? " active" : "";
      return `<div class="seed-item${active}" role="button" tabindex="0" data-seed="${escapeAttr(seed.iri)}">
        <b>${escapeHtml(seed.label || `Seed ${originalIndex + 1}`)}</b>
        <small>${escapeHtml(seed.iri)}</small>
        ${seedClassBadges(seed)}
      </div>`;
    }).join("");
  }
  updateSeedClassChipStates();
  for (const button of document.querySelectorAll("[data-seed-class]")) {
    if (button.dataset.boundSeedClass === "1") continue;
    button.dataset.boundSeedClass = "1";
    button.addEventListener("click", () => {
      state.selectedSeedClass = button.getAttribute("data-seed-class") || "";
      updateSeedClassChipStates();
      renderSeeds();
      renderGraph();
    });
  }
  for (const item of document.querySelectorAll("[data-seed]")) {
    const toggleSeed = () => {
      const iri = item.getAttribute("data-seed");
      if (state.selectedSeeds.has(iri)) {
        state.selectedSeeds.delete(iri);
      } else {
        state.selectedSeeds.add(iri);
      }
      if (state.selectedSeeds.size) {
        clearStepAndUpstreamDone("seeds");
        state.workflowOpenSteps.add("seeds");
      } else {
        markStepAndDownstreamUndone("seeds");
        state.selectedExamples = new Set();
        state.selectedRun = null;
        state.latestGeneratedRun = null;
        state.lastNewIris = new Set();
        state.liveRun = null;
        state.expandedRunKey = null;
      }
      renderWorkflowState();
    };
    item.addEventListener("click", toggleSeed);
    item.addEventListener("keydown", (event) => {
      if (event.key !== "Enter" && event.key !== " ") return;
      event.preventDefault();
      toggleSeed();
    });
  }
  const randomButton = $("random-seeds-button");
  const clearButton = $("clear-seeds-button");
  const runSeedTotal = $("run-seed-total");
  if (randomButton) randomButton.disabled = seeds.length === 0;
  if (clearButton) clearButton.disabled = selectedCount === 0;
  if (runSeedTotal) runSeedTotal.textContent = asCount(selectedCount);
}

function renderExamples() {
  const examples = state.session?.example_questions || [];
  const selectedCount = state.selectedExamples.size;
  const countEl = $("example-count");
  const listEl = $("example-list");
  if (countEl) {
    countEl.textContent = `${asCount(selectedCount)} selected · ${asCount(examples.length)} available`;
  }
  if (listEl) {
    listEl.innerHTML = orderedSelectionItems("examples", examples, (example) => example.id).map(({ item: example, originalIndex }) => {
      const active = state.selectedExamples.has(example.id) ? " active" : "";
      const features = (example.features || []).slice(0, 4).join(", ");
      return `<div class="example-item${active}" role="button" tabindex="0" data-example="${escapeAttr(example.id)}">
        <b>${escapeHtml(example.question || `Example ${originalIndex + 1}`)}</b>
        <small>${escapeHtml(example.id)}${features ? ` · ${escapeHtml(features)}` : ""}</small>
      </div>`;
    }).join("");
  }
  for (const item of document.querySelectorAll("[data-example]")) {
    const toggleExample = () => {
      const id = item.getAttribute("data-example");
      if (state.selectedExamples.has(id)) {
        state.selectedExamples.delete(id);
      } else {
        state.selectedExamples.add(id);
      }
      if (state.selectedExamples.size) {
        clearStepAndUpstreamDone("examples");
        state.workflowOpenSteps.add("examples");
      } else {
        markStepAndDownstreamUndone("examples");
        state.selectedRun = null;
        state.latestGeneratedRun = null;
        state.lastNewIris = new Set();
        state.liveRun = null;
        state.expandedRunKey = null;
      }
      renderWorkflowState();
    };
    item.addEventListener("click", toggleExample);
    item.addEventListener("keydown", (event) => {
      if (event.key !== "Enter" && event.key !== " ") return;
      event.preventDefault();
      toggleExample();
    });
  }
  const randomButton = $("random-examples-button");
  const clearButton = $("clear-examples-button");
  const runExampleTotal = $("run-example-total");
  if (randomButton) randomButton.disabled = examples.length === 0;
  if (clearButton) clearButton.disabled = selectedCount === 0;
  if (runExampleTotal) runExampleTotal.textContent = asCount(selectedCount);
}

function renderRunControls() {
  const seedCount = state.liveRun?.seedCount ?? state.selectedSeeds.size;
  const exampleCount = state.liveRun?.exampleCount ?? state.selectedExamples.size;
  const selectedSeedCount = state.selectedSeeds.size;
  const selectedExampleCount = state.selectedExamples.size;
  const ready = Boolean(state.session && state.openrouterAvailable && selectedSeedCount && selectedExampleCount);
  const runSeedTotal = $("run-seed-total");
  const runExampleTotal = $("run-example-total");
  if (runSeedTotal) {
    runSeedTotal.textContent = asCount(seedCount);
  }
  if (runExampleTotal) {
    runExampleTotal.textContent = asCount(exampleCount);
  }
  const button = $("generate-run-button");
  if (button) {
    button.disabled = !ready || Boolean(state.liveRun?.running);
  }
  const statusEl = $("run-status");
  if (!statusEl) return;
  if (state.liveRun?.message) {
    statusEl.textContent = state.liveRun.message;
  } else if (!state.session) {
    statusEl.textContent = "Local KG and run assets are missing.";
  } else if (!state.openrouterAvailable) {
    statusEl.textContent = "Local data is loaded. Configure OPENROUTER_API_KEY for live generation.";
  } else if (!selectedSeedCount || !selectedExampleCount) {
    statusEl.textContent = "Select seed entities and example questions, then generate.";
  } else {
    statusEl.textContent = `Ready to generate with ${selectedSeedCount} selected seed entities and ${selectedExampleCount} selected example questions.`;
  }
}

function renderRuns() {
  const runs = state.session?.runs || [];
  $("run-count").textContent = `${asCount(runs.length)} runs`;
  renderRunQuality(runs);
  $("run-list").innerHTML = runs.map((run, index) => renderRunItem(run, index, runDomKey(run, index))).join("");
  for (const el of document.querySelectorAll("[data-run]")) {
    el.addEventListener("toggle", () => {
      const index = Number(el.getAttribute("data-run"));
      const run = runs[index];
      const key = runDomKey(run, index);
      if (el.open) {
        state.expandedRunKey = key;
        ensureRunLog(el, run);
        selectRun(run, { renderRuns: false });
        updateRunDisclosureVisuals();
        return;
      }
      if (state.expandedRunKey === key) {
        state.expandedRunKey = null;
        state.selectedRun = null;
        state.lastNewIris = new Set();
        updateRunDisclosureVisuals();
        refreshGraphContext();
        markSelectedRun();
      }
    });
  }
  attachAnswerValueHandlers($("run-list"));
  attachRunGraphHandlers($("run-list"));
}

function ensureRunLog(detailsEl, run) {
  if (detailsEl.querySelector(":scope > .run-log")) return;
  detailsEl.insertAdjacentHTML("beforeend", renderRunLog(run));
  attachAnswerValueHandlers(detailsEl);
  attachRunGraphHandlers(detailsEl);
}

function attachAnswerValueHandlers(container = document) {
  for (const button of container.querySelectorAll("[data-answer-value]")) {
    if (button.dataset.boundAnswerFocus === "1") continue;
    button.dataset.boundAnswerFocus = "1";
    button.addEventListener("click", () => {
      focusAnswerValue(button.getAttribute("data-answer-value") || "");
    });
  }
}

function attachRunGraphHandlers(container = document) {
  for (const button of container.querySelectorAll("[data-show-run-graph]")) {
    if (button.dataset.boundRunGraph === "1") continue;
    button.dataset.boundRunGraph = "1";
    button.addEventListener("click", () => {
      focusSelectedRunHighlights();
      document.querySelector(".graph-stage")?.scrollIntoView({ behavior: "smooth", block: "start" });
    });
  }
}

function updateRunDisclosureVisuals() {
  const runs = state.session?.runs || [];
  for (const el of document.querySelectorAll("[data-run]")) {
    const index = Number(el.getAttribute("data-run"));
    const run = runs[index];
    el.classList.toggle("selected", run === state.selectedRun);
    const toggle = el.querySelector(".run-toggle");
    if (toggle) {
      toggle.textContent = el.open ? "Collapse" : "Expand";
    }
  }
}

function renderRunQuality(runs) {
  if (!$("run-quality")) return;
  const accepted = runs.filter((run) => run.accepted).length;
  const rows = runs.reduce((total, run) => total + Number(run.validation?.row_count || 0), 0);
  const fetched = runs.reduce((total, run) => total + Number(run.kg_delta?.fresh_triples || 0), 0);
  const added = runs.reduce((total, run) => total + Number(run.kg_delta?.new_triples || 0), 0);
  const naturalScores = runs
    .map((run) => run.evaluation?.naturalness?.score)
    .filter((score) => score !== null && score !== undefined && Number.isFinite(Number(score)));
  const avgNatural = naturalScores.length
    ? Math.round(naturalScores.reduce((total, score) => total + Number(score), 0) / naturalScores.length)
    : null;
  const judgeScores = runs
    .map((run) => run.llm_judge?.overall_score)
    .filter((score) => score !== null && score !== undefined && Number.isFinite(Number(score)));
  const avgJudge = judgeScores.length
    ? (judgeScores.reduce((total, score) => total + Number(score), 0) / judgeScores.length).toFixed(1)
    : null;
  const classLabels = new Set();
  for (const run of runs) {
    for (const seed of run.selected_seed_entities || []) {
      for (const cls of seed.classes || []) {
        if (cls.label || cls.iri) classLabels.add(cls.label || cls.iri);
      }
    }
  }
  $("run-quality").innerHTML = [
    ["Validation passed", `${asCount(accepted)} / ${asCount(runs.length)}`],
    ["Avg local wording score", avgNatural === null ? "not scored" : `${avgNatural}/100`],
    ["Avg LLM judge score", avgJudge === null ? "not judged" : `${avgJudge}/5`],
    ["Seed classes covered", asCount(classLabels.size)],
    ["SPARQL result rows", asCount(rows)],
    ["Endpoint triples fetched", asCount(fetched)],
    ["New triples in local KG", asCount(added)],
  ].map(([label, value]) => `<div><strong>${escapeHtml(value)}</strong><span>${escapeHtml(label)}</span></div>`).join("");
}

function renderRunItem(run, index, key) {
  const isSelected = run === state.selectedRun;
  const selected = isSelected ? " selected" : "";
  const status = run.accepted ? "validation passed" : (run.status === "rejected" ? "validation failed" : (run.status || "stored"));
  const naturalness = run.evaluation?.naturalness;
  const judge = run.llm_judge || {};
  const quality = [
    naturalness ? `${naturalness.label} (${naturalness.score}/100 local)` : "",
    judge.status === "completed" ? `judge ${judge.overall_score || "n/a"}/5 ${judge.decision || ""}` : "",
  ].filter(Boolean).join(" · ");
  const isOpen = state.expandedRunKey === key;
  const open = isOpen ? " open" : "";
  return `<details class="run-item${selected}" data-run="${index}"${open}>
    <summary>
      <span>${escapeHtml(runQuestionLabel(run))}</span>
      <small>${escapeHtml(status)}${quality ? ` · ${escapeHtml(quality)}` : ""} · ${escapeHtml(formatRunRows(run.validation || {}))} · ${escapeHtml(formatRunKgSummary(run.kg_delta || {}))}</small>
      <em class="run-toggle">${isOpen ? "Collapse" : "Expand"}</em>
    </summary>
    ${isOpen ? renderRunLog(run) : ""}
  </details>`;
}

function runDomKey(run, index) {
  const id = run?.id || run?.output || run?.source_file || run?.question || "run";
  return `${index}:${id}`;
}

function formatRunRows(validation) {
  if (validation.row_count !== null && validation.row_count !== undefined) {
    return `${asCount(validation.row_count)} rows`;
  }
  const bindings = validation.bindings || [];
  if (bindings.length) {
    return `${asCount(bindings.length)} stored rows`;
  }
  return "rows not stored";
}

function formatRunKgSummary(kg) {
  const fetched = kg.fresh_triples;
  const added = kg.new_triples;
  if (fetched !== null && fetched !== undefined) {
    const addedText = added === null || added === undefined
      ? "new-to-local count unavailable"
      : `${asCount(added)} new to local KG`;
    return `${asCount(fetched)} endpoint triples fetched · ${addedText}`;
  }
  if (added !== null && added !== undefined) {
    return `${asCount(added)} new triples in local KG`;
  }
  return "local KG cache update unavailable";
}

function runNewLocalKgIris(run) {
  const kg = run?.kg_delta || {};
  const explicit = kg.added_node_iris || kg.new_node_iris;
  if (Array.isArray(explicit)) {
    return explicit.filter(Boolean);
  }
  return [];
}

function renderRunLog(run) {
  const seeds = run.selected_seed_entities || [];
  const examples = run.selected_examples || [];
  const anchor = run.context_anchor || {};
  const validation = run.validation || {};
  const kg = run.kg_delta || {};
  const prompt = run.prompt || {};
  const answerChips = resultBindingChips(validation);
  const diagnosisHtml = renderRunDiagnosis(run);
  const examplesHtml = examples.length
    ? examples.map((example) => {
        const role = example.role && example.role !== "few-shot example" ? `<em>${escapeHtml(example.role)}</em>` : "";
        return `<div><b>${escapeHtml(example.id)}</b><span>${escapeHtml(example.question || "")}</span>${role}</div>`;
      }).join("")
    : "<span class=\"muted-text\">No selected example questions were stored for this run.</span>";
  const anchorHtml = anchor.id
    ? `<h3>Legacy context anchor</h3><div class="example-log"><div><b>${escapeHtml(anchor.id)}</b><span>${escapeHtml(anchor.question || anchor.bindings_note || anchor.endpoint || "Context anchor from historical log")}</span></div></div>`
    : "";
  return `<div class="run-log">
    <div class="run-log-actions">
      <button type="button" data-show-run-graph>View matched KG subgraph</button>
      <span>Shows concrete KG triples matched from the local cache or stored endpoint results.</span>
    </div>
    <div class="run-log-grid">
      <div><strong>Endpoint</strong><span>${escapeHtml(run.endpoint || "")}</span></div>
      <div><strong>Model</strong><span>${escapeHtml(run.model || "legacy output")}</span></div>
      <div><strong>Local KG cache update</strong><span>${formatKgDelta(kg)}</span></div>
      <div><strong>LLM prompt input</strong><span>${escapeHtml(formatPromptMeta(prompt))}</span></div>
      <div><strong>LLM-as-Judge</strong><span>${escapeHtml(formatJudgeSummary(run.llm_judge || {}))}</span></div>
    </div>
    ${renderLlmJudge(run)}
    ${renderRunEvaluation(run)}
    ${diagnosisHtml}
    <h3>Selected seed entities</h3>
    <div class="chip-list">${seeds.length ? seeds.map((seed) => `<span class="chip">${escapeHtml(seed.label || seed.iri)}</span>`).join("") : "<span class=\"muted-text\">Legacy output: selected seed entities were not captured. New live Generate runs include them.</span>"}</div>
    <h3>Selected example questions</h3>
    <div class="example-log">${examplesHtml}</div>
    ${anchorHtml}
    ${renderGenerationArtifacts(run)}
    ${answerChips.length ? `<h3>SPARQL result values that can be highlighted in the KG</h3><div class="answer-chip-list">${answerChips.map((chip) => `<button type="button" class="answer-chip" data-answer-value="${escapeAttr(chip.value)}"><b>${escapeHtml(chip.key)}</b><span>${escapeHtml(chip.label)}</span></button>`).join("")}</div>` : ""}
    ${run.output ? `<h3>Output</h3><code class="path-line">${escapeHtml(run.output)}</code>` : ""}
    ${run.error ? `<h3>Reason</h3><div class="validation-result">${escapeHtml(run.error)}</div>` : ""}
    ${renderRegeneratePrompt(run)}
  </div>`;
}

function renderRunEvaluation(run) {
  const evaluation = run.evaluation || {};
  const naturalness = evaluation.naturalness || {};
  const novelty = evaluation.novelty || {};
  const grounding = evaluation.grounding || {};
  const sparqlShape = evaluation.sparql_shape || {};
  if (!Object.keys(evaluation).length) {
    return `<div class="run-evaluation muted-text">Quality metrics were not stored for this historical run.</div>`;
  }
  const naturalIssues = (naturalness.issues || []).length
    ? `<ul>${naturalness.issues.map((issue) => `<li>${escapeHtml(issue)}</li>`).join("")}</ul>`
    : "<span>No wording issues detected by local checks.</span>";
  return `<div class="run-evaluation">
    <h3>Local heuristic signals</h3>
    <div class="evaluation-grid">
      <div><strong>${escapeHtml(naturalness.score ?? "n/a")}${naturalness.score === undefined ? "" : "/100"}</strong><span>Wording heuristic</span><small>${escapeHtml(naturalness.label || "not scored")}</small></div>
      <div><strong>${escapeHtml(novelty.score ?? "n/a")}${novelty.score === undefined ? "" : "/100"}</strong><span>Example-distance heuristic</span><small>${escapeHtml(novelty.closest_example_id ? `closest: ${novelty.closest_example_id}` : "no close example stored")}</small></div>
      <div><strong>${escapeHtml(formatCoverage(grounding.coverage))}</strong><span>Fetched-context IRI coverage</span><small>${asCount(grounding.covered_iri_count)} of ${asCount(grounding.referenced_iri_count)} query IRIs</small></div>
      <div><strong>${escapeHtml(sparqlShape.complexity || "n/a")}</strong><span>SPARQL shape</span><small>${asCount(sparqlShape.triple_pattern_count)} triple patterns</small></div>
    </div>
    <div class="evaluation-notes"><b>Local checks only.</b> ${naturalIssues}</div>
  </div>`;
}

function formatJudgeSummary(judge) {
  if (!judge || !Object.keys(judge).length || judge.status === "not_run") return "not judged";
  if (judge.status !== "completed") return judge.message || "judge unavailable";
  const score = formatJudgeScore(judge.overall_score);
  return `${score} · ${judge.decision || "review"}`;
}

function formatJudgeScore(score) {
  return score === null || score === undefined ? "n/a" : `${score}/5`;
}

function renderLlmJudge(run) {
  const judge = run.llm_judge || {};
  if (!Object.keys(judge).length || judge.status === "not_run") return "";
  if (judge.status !== "completed") {
    return `<div class="run-judge">
      <h3>LLM-as-Judge evaluation</h3>
      <div class="validation-result muted-text">${escapeHtml(judge.message || "Judge result is unavailable for this run.")}</div>
    </div>`;
  }
  const scores = judge.scores || {};
  const scoreCell = (label, key) => `<div><strong>${escapeHtml(formatJudgeScore(scores[key]))}</strong><span>${escapeHtml(label)}</span></div>`;
  const concerns = (judge.concerns || []).length
    ? `<ul>${judge.concerns.map((item) => `<li>${escapeHtml(item)}</li>`).join("")}</ul>`
    : "<span>No judge concerns recorded.</span>";
  return `<div class="run-judge">
    <h3>LLM-as-Judge evaluation</h3>
    <div class="evaluation-grid judge-grid">
      <div><strong>${escapeHtml(formatJudgeScore(judge.overall_score))}</strong><span>Overall</span><small>${escapeHtml(judge.decision || "review")}</small></div>
      ${scoreCell("Natural wording", "naturalness")}
      ${scoreCell("Answerability", "answerability")}
      ${scoreCell("SPARQL alignment", "sparql_alignment")}
      ${scoreCell("Scientific usefulness", "scientific_usefulness")}
    </div>
    <div class="evaluation-notes"><b>${escapeHtml(judge.model || "judge model")}</b><span>${escapeHtml(judge.rationale || "No rationale stored.")}</span>${concerns}</div>
    ${judge.raw_response ? `<details class="nested-artifact"><summary>Raw judge response</summary><pre class="sparql-view artifact-pre">${escapeHtml(judge.raw_response)}</pre></details>` : ""}
  </div>`;
}

function formatCoverage(value) {
  if (value === null || value === undefined) return "n/a";
  return `${Math.round(Number(value) * 100)}%`;
}

function renderRunDiagnosis(run) {
  const diagnostics = run.diagnostics || {};
  const category = diagnostics.failure_category || "";
  const reason = diagnostics.failure_reason || "";
  if (!category && !reason) return "";
  return `<div class="run-diagnosis">
    <strong>${escapeHtml(category || "Run diagnosis")}</strong>
    <span>${escapeHtml(reason || "No further detail recorded.")}</span>
  </div>`;
}

function renderGenerationArtifacts(run, options = {}) {
  const kg = run.kg_delta || {};
  const prompt = run.prompt || {};
  const generation = run.generation || {};
  const validation = run.validation || {};
  const compactClass = options.compact ? " compact" : "";
  const sections = [];
  if (!options.skipExpansion) {
    sections.push(`<details class="artifact-details" open>
      <summary><b>Fetch triples from endpoint</b><span>${escapeHtml(formatRunKgSummary(kg))}</span></summary>
      ${renderExpansionSummary(kg)}
    </details>`);
  }
  sections.push(`<details class="artifact-details"${options.compact ? "" : " open"}>
    <summary><b>LLM prompt sent to OpenRouter</b><span>${escapeHtml(formatPromptMeta(prompt))}</span></summary>
    ${renderPromptArtifact(prompt)}
  </details>`);
  sections.push(`<details class="artifact-details"${options.compact ? "" : " open"}>
    <summary><b>Generated SPARQL</b><span>${escapeHtml(run.sparql ? "parsed from model response" : "not available")}</span></summary>
    ${renderModelResponseArtifact(generation)}
    <pre class="sparql-view artifact-pre">${escapeHtml(run.sparql || "No generated SPARQL was stored for this run.")}</pre>
  </details>`);
  sections.push(`<details class="artifact-details" open>
    <summary><b>Generated SPARQL result rows</b><span>${escapeHtml(formatRunRows(validation))}</span></summary>
    <div class="validation-result">${renderValidation(validation)}</div>
  </details>`);
  return `<div class="process-artifacts${compactClass}">${sections.join("")}</div>`;
}

function renderPromptArtifact(prompt) {
  if (prompt?.text) {
    return `<pre class="sparql-view artifact-pre prompt-pre">${escapeHtml(prompt.text)}</pre>`;
  }
  return `<div class="validation-result muted-text">Prompt text was not stored for this run. New live Generate runs now include it.</div>`;
}

function renderModelResponseArtifact(generation) {
  const attempts = generation?.attempts || [];
  if (attempts.length) {
    return `<div class="generation-attempts">
      ${attempts.map(renderGenerationAttempt).join("")}
    </div>`;
  }
  if (!generation?.raw_response) return "";
  return `<details class="nested-artifact">
    <summary>Raw OpenRouter response</summary>
    <pre class="sparql-view artifact-pre">${escapeHtml(generation.raw_response)}</pre>
  </details>`;
}

function renderGenerationAttempt(attempt) {
  const label = attempt.role === "repair" ? "Repair attempt" : "Initial attempt";
  const validation = attempt.validation || {};
  const accepted = attempt.accepted || validation.accepted;
  const status = accepted
    ? "validation passed"
    : (attempt.error || validation.message || "validation failed");
  return `<details class="nested-artifact generation-attempt" open>
    <summary>${escapeHtml(label)} · ${escapeHtml(status)}</summary>
    <div class="attempt-grid">
      <div><b>Question</b><span>${escapeHtml(attempt.question || "No parsed question")}</span></div>
      <div><b>Rows</b><span>${escapeHtml(formatRunRows(validation))}</span></div>
      <div><b>Parsed</b><span>${escapeHtml(attempt.parsed ? "yes" : "no")}</span></div>
    </div>
    ${attempt.sparql ? `<pre class="sparql-view artifact-pre">${escapeHtml(attempt.sparql)}</pre>` : ""}
    ${validation.message || attempt.error ? `<div class="validation-result">${escapeHtml(validation.message || attempt.error)}</div>` : ""}
    ${attempt.raw_response ? `<details class="nested-artifact"><summary>Raw OpenRouter response</summary><pre class="sparql-view artifact-pre">${escapeHtml(attempt.raw_response)}</pre></details>` : ""}
  </details>`;
}

function renderExpansionSummary(kg) {
  const expansion = kg.expansion || [];
  if (!expansion.length) {
    return "<div class=\"validation-result muted-text\">No endpoint triple-fetch records were stored for this run.</div>";
  }
  return `<div class="expansion-log">${expansion.map((record) => {
    const ok = record.error ? "failed" : "ok";
    const summary = record.error
      ? record.error
      : `${asCount(record.triples_returned)} triples returned · ${asCount(record.fresh_triples_added)} added to this run subgraph`;
    return `<div class="${ok}">
      <b>${escapeHtml(compactValueLabel(record.iri || ""))}</b>
      <span>${escapeHtml(expansionSourceLabel(record.source) || record.endpoint || "")}</span>
      <div class="expansion-detail">
        <small>${escapeHtml(summary)}</small>
        ${record.construct_query ? renderConstructQuery(record.construct_query) : ""}
      </div>
    </div>`;
  }).join("")}</div>`;
}

function expansionSourceLabel(source) {
  const value = String(source || "").trim();
  const labels = {
    selected_seed_entity: "Selected seed entity",
    selected_seed: "Selected seed entity",
    "selected seed": "Selected seed entity",
    one_hop_neighbor_of_selected_seed: "One-hop neighbor of selected seed entity",
    "neighbor from local KG": "One-hop neighbor of selected seed entity",
  };
  return labels[value] || value;
}

function renderConstructQuery(query) {
  return `<details class="nested-artifact">
    <summary>CONSTRUCT query</summary>
    <pre class="sparql-view artifact-pre">${escapeHtml(query)}</pre>
  </details>`;
}

function resultBindingChips(validation, maxChips = 12) {
  const chips = [];
  const seen = new Set();
  for (const row of validation.bindings || []) {
    for (const [key, value] of Object.entries(row)) {
      const text = bindingText(value);
      if (!text || seen.has(`${key}:${text}`)) continue;
      seen.add(`${key}:${text}`);
      chips.push({
        key,
        value: text,
        label: compactValueLabel(text),
      });
      if (chips.length >= maxChips) return chips;
    }
  }
  return chips;
}

function compactValueLabel(value) {
  if (value.startsWith("http://") || value.startsWith("https://")) {
    const trimmed = value.replace(/[/>#]+$/, "");
    return decodeURIComponent(trimmed.split(/[\/#]/).pop() || value);
  }
  return value.length > 80 ? `${value.slice(0, 77)}...` : value;
}

function formatKgDelta(kg) {
  if (kg.new_triples === null || kg.new_triples === undefined) {
    return "legacy metadata unavailable";
  }
  const before = kg.triples_before ?? "?";
  const after = kg.triples_after ?? "?";
  return `Local KG cache: ${before} -> ${after} triples; ${kg.fresh_triples || 0} fetched from endpoint, ${kg.new_triples} new to local KG`;
}

function formatPromptMeta(prompt) {
  if (prompt.subgraph_triples === null || prompt.subgraph_triples === undefined) {
    return "legacy metadata unavailable";
  }
  return `${asCount(prompt.subgraph_triples)} endpoint triples · ${asCount(prompt.example_count)} example questions · ${asCount(prompt.characters)} chars`;
}

function renderValidation(validation) {
  const accepted = validation.accepted ?? validation.status === "accepted";
  const status = accepted ? "Validation passed" : "Validation failed";
  const hasRowCount = validation.row_count !== null && validation.row_count !== undefined;
  const message = validation.message || (hasRowCount && Number(validation.row_count) === 0 ? "Generated SPARQL returned 0 result rows" : "");
  let html = `<strong>${status}</strong><div>${escapeHtml(message)}</div>`;
  html += renderBindingsTable(validation.bindings || []);
  return html;
}

function renderBindingsTable(bindings) {
  if (!bindings.length) {
    return "";
  }
  const keys = Object.keys(bindings[0]);
  let html = `<table class="binding-table"><thead><tr>${keys.map((key) => `<th>${escapeHtml(key)}</th>`).join("")}</tr></thead><tbody>`;
  html += bindings.map((row) => `<tr>${keys.map((key) => `<td>${escapeHtml(bindingText(row[key]))}</td>`).join("")}</tr>`).join("");
  html += "</tbody></table>";
  return html;
}

function selectRun(run, options = {}) {
  if (!run) return;
  const shouldRenderRuns = options.renderRuns !== false;
  clearStepAndUpstreamDone("evidence");
  state.selectedRun = run;
  const index = (state.session?.runs || []).indexOf(run);
  if (index >= 0) {
    state.expandedRunKey = runDomKey(run, index);
  }
  state.selectedSeeds = new Set((run.selected_seed_entities || []).map((seed) => seed.iri).filter(Boolean));
  state.selectedExamples = new Set((run.selected_examples || []).map((example) => example.id).filter(Boolean));
  state.selectedSeedClass = "";
  state.lastNewIris = new Set(runNewLocalKgIris(run));
  renderSeeds();
  renderExamples();
  renderRunControls();
  renderDemoScript();
  if (shouldRenderRuns) {
    renderRuns();
  } else {
    updateRunDisclosureVisuals();
    markSelectedRun();
  }
  renderGraph();
  focusSelectedRunHighlights();
  markSelectedRun();
}

function markSelectedRun() {
  const runs = state.session?.runs || [];
  for (const el of document.querySelectorAll("[data-run]")) {
    const run = runs[Number(el.getAttribute("data-run"))];
    el.classList.toggle("selected", run === state.selectedRun);
  }
}

function renderGraph() {
  const svg = $("graph-svg");
  document.body.classList.toggle("run-selected", Boolean(state.selectedRun));
  const allNodes = graphNodes();
  const labelCounts = graphNodeLabelCounts(allNodes);
  const width = svg.clientWidth || 720;
  const height = svg.clientHeight || 520;
  state.graphSize = { width, height };
  svg.setAttribute("viewBox", `0 0 ${width} ${height}`);
  const addedNodeCounts = syncNodePositions(allNodes, width, height);
  const visible = visibleGraphData();
  const nodes = visible.nodes;
  const edges = visible.edges;
  const highlights = graphHighlightSets();
  const nodeById = new Map(allNodes.map((node) => [node.id, node]));
  const edgeMarkup = edges.map((edge, index) => {
    const source = state.nodePositions.get(edge.source);
    const target = state.nodePositions.get(edge.target);
    if (!source || !target) return "";
    const sourceNode = nodeById.get(edge.source);
    const targetNode = nodeById.get(edge.target);
    const sourceFlags = nodeWorkflowFlags(sourceNode, highlights);
    const targetFlags = nodeWorkflowFlags(targetNode, highlights);
    const edgeClasses = ["edge"];
    if (edge.queryEdge) edgeClasses.push("query-edge");
    if (state.selectedRun && !edge.queryEdge) edgeClasses.push("run-context-dim");
    const isNewLocal = Boolean(!state.selectedRun && (sourceFlags.newLocal || targetFlags.newLocal));
    if (isNewLocal) edgeClasses.push("new-local");
    const edgeKey = graphEdgeKey(edge);
    const relationLabel = graphRelationLabel(edge);
    const labelClasses = ["edge-label"];
    if (edge.queryEdge) labelClasses.push("query-edge-label");
    if (state.selectedRun && !edge.queryEdge) labelClasses.push("run-context-dim");
    if (!state.selectedRun && edges.length <= 36) labelClasses.push("graph-label-visible");
    const markerId = edge.queryEdge
      ? "graph-arrow-query"
      : (isNewLocal ? "graph-arrow-new" : "graph-arrow-base");
    return `<path id="graph-edge-${index}" class="${edgeClasses.join(" ")}" data-source="${escapeAttr(edge.source)}" data-target="${escapeAttr(edge.target)}" data-edge-key="${escapeAttr(edgeKey)}" marker-end="url(#${markerId})"><title>${escapeHtml(relationLabel)} · ${escapeHtml(edge.predicate || edge.label || "")}</title></path>
      <text class="${labelClasses.join(" ")}" data-edge-label-key="${escapeAttr(edgeKey)}">${escapeHtml(relationLabel)}</text>`;
  }).join("");
  const nodeMarkup = nodes.map((node, index) => {
    const pos = state.nodePositions.get(node.id);
    if (!pos) return "";
    const radius = graphNodeRadius(node);
    const flags = nodeWorkflowFlags(node, highlights);
    const workflowClasses = nodeWorkflowClasses(flags);
    const fixed = state.fixedNodes.has(node.id) ? " fixed" : "";
    const major = index < 10 ? " major" : "";
    const visualType = nodeWorkflowShape(node, flags);
    return `<g class="node ${escapeAttr(node.kind)} ${visualType} ${workflowClasses}${fixed}${major}" data-node="${escapeAttr(node.id)}" data-radius="${radius}" transform="translate(${pos.x}, ${pos.y})">
      ${nodeShapeMarkup(visualType, radius)}
      <g class="node-role-markers" aria-hidden="true">${nodeRoleMarkerMarkup(flags, radius)}</g>
      <text x="${radius + 4}" y="4">${escapeHtml(graphDisplayLabel(node, labelCounts))}</text>
      <title>${escapeHtml(graphNodeTitle(node))}</title>
    </g>`;
  }).join("");
  svg.innerHTML = `<defs>
      <marker id="graph-arrow-base" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="6" markerHeight="6" orient="auto"><path d="M0,0 L8,4 L0,8 Z"></path></marker>
      <marker id="graph-arrow-query" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="6" markerHeight="6" orient="auto"><path d="M0,0 L8,4 L0,8 Z"></path></marker>
      <marker id="graph-arrow-new" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="6" markerHeight="6" orient="auto"><path d="M0,0 L8,4 L0,8 Z"></path></marker>
    </defs><g id="graph-viewport">${edgeMarkup}${nodeMarkup}</g>`;
  applyGraphTransform();
  for (const el of svg.querySelectorAll("[data-node]")) {
    el.addEventListener("pointerdown", (event) => startNodeDrag(event, el, nodes));
  }
  updateGraphStateClasses();
  updateGraphElements();
  renderGraphCaption();
  if (addedNodeCounts.base > 0) {
    startSimulation(0.32);
  }
}

function graphNodeRadius(node) {
  return Math.min(16, 7 + Math.sqrt(Number(node?.degree || 1)));
}

function graphNodeLabelCounts(nodes) {
  const counts = new Map();
  for (const node of nodes) {
    const label = String(node?.label || "").trim();
    if (label) counts.set(label, (counts.get(label) || 0) + 1);
  }
  return counts;
}

function safeDecodeURIComponent(value) {
  try {
    return decodeURIComponent(value);
  } catch (error) {
    return value;
  }
}

function graphNodeDisambiguator(node) {
  if (node?.kind === "literal") return "literal value";
  if (node?.kind === "blank") return "blank node";
  const iri = String(node?.iri || node?.id || "");
  const local = safeDecodeURIComponent(iri.split(/[\/#]/).filter(Boolean).pop() || iri);
  const sampleRecord = local.match(/^SAMPLE-.+-inRec(\d+)$/i);
  if (sampleRecord) return `sample ${sampleRecord[1]}`;
  const typedRecord = local.match(/^(RESULT|OBSERVATION|ORGANISM|SAMPLE)[-_](.+)$/i);
  if (typedRecord) {
    const value = typedRecord[2].length > 16
      ? `...${typedRecord[2].slice(-13)}`
      : typedRecord[2];
    return `${typedRecord[1].toLowerCase()} ${value}`;
  }
  return local.length > 21 ? `...${local.slice(-18)}` : local;
}

function truncateGraphLabel(label, maxLength = 42) {
  return label.length > maxLength ? `${label.slice(0, maxLength - 3)}...` : label;
}

function graphNodeTitle(node) {
  const parts = [String(node?.label || "")];
  if (node?.kind) parts.push(`RDF term: ${node.kind}`);
  if (node?.iri) parts.push(`IRI: ${node.iri}`);
  return parts.filter(Boolean).join("\n");
}

function graphRelationLabel(edge) {
  const label = String(edge?.label || "").trim();
  if (label && !/^ns\d+:/i.test(label)) return label;
  const predicate = String(edge?.predicate || label || "");
  const local = safeDecodeURIComponent(predicate.split(/[\/#]/).filter(Boolean).pop() || predicate);
  return local.replace(/^ns\d+:/i, "") || "relation";
}

function nodeShapeMarkup(type, radius) {
  if (type === "literal") {
    const width = radius * 2.45;
    const height = radius * 1.55;
    return `<rect class="node-shape" x="${-width / 2}" y="${-height / 2}" width="${width}" height="${height}" rx="4"></rect>`;
  }
  if (type === "blank") {
    return `<path class="node-shape" d="M0 ${-radius} L${radius} 0 L0 ${radius} L${-radius} 0 Z"></path>`;
  }
  if (type === "newLocal") {
    const points = [
      [radius * 0.9, 0],
      [radius * 0.45, radius * 0.78],
      [-radius * 0.45, radius * 0.78],
      [-radius * 0.9, 0],
      [-radius * 0.45, -radius * 0.78],
      [radius * 0.45, -radius * 0.78],
    ].map(([x, y]) => `${x},${y}`).join(" ");
    return `<polygon class="node-shape" points="${points}"></polygon>`;
  }
  return `<circle class="node-shape" r="${radius}"></circle>`;
}

function graphDisplayLabel(node, labelCounts = null) {
  const rawLabel = String(node?.label || node?.iri || node?.id || "").trim();
  const label = /^<https?:\/\//.test(rawLabel) || rawLabel === node?.iri
    ? graphNodeDisambiguator(node)
    : rawLabel;
  const counts = labelCounts || graphNodeLabelCounts(graphNodes());
  if ((counts.get(rawLabel) || 0) <= 1) return truncateGraphLabel(label);
  const identity = graphNodeDisambiguator(node);
  const suffix = identity ? ` · ${identity}` : "";
  const available = Math.max(9, 42 - suffix.length);
  const primary = label.length > available
    ? `${label.slice(0, Math.max(6, available - 3))}...`
    : label;
  return `${primary}${suffix}`;
}

function nodeRoleMarkerMarkup(flags, radius) {
  const markers = [];
  if (flags.answerEntity) {
    markers.push(`<circle class="role-ring answer-role" r="${radius + 6}"></circle>`);
  }
  if (state.selectedRun) return markers.join("");
  if (flags.seed) {
    markers.push(`<circle class="role-ring seed-role" r="${radius + 4}"></circle>`);
  }
  if (flags.newLocal) {
    markers.push(`<circle class="role-ring new-role" r="${radius + 7}"></circle>`);
  }
  return markers.join("");
}

function syncNodePositions(nodes, width, height) {
  const validIds = new Set(nodes.map((node) => node.id));
  for (const id of Array.from(state.nodePositions.keys())) {
    if (!validIds.has(id)) {
      state.nodePositions.delete(id);
      state.fixedNodes.delete(id);
    }
  }
  const centerX = width / 2;
  const centerY = height / 2;
  const radiusX = Math.max(130, width * 0.34);
  const radiusY = Math.max(110, height * 0.34);
  const baseNodes = nodes.filter((node) => !node.runOverlay);
  const overlayNodes = nodes.filter((node) => node.runOverlay);
  const baseOrder = new Map(baseNodes.map((node, index) => [node.id, index]));
  const overlayOrder = new Map(overlayNodes.map((node, index) => [node.id, index]));
  const added = { base: 0, overlays: 0 };
  nodes.forEach((node) => {
    if (state.nodePositions.has(node.id)) {
      return;
    }
    const isOverlay = Boolean(node.runOverlay);
    const sequenceIndex = isOverlay ? overlayOrder.get(node.id) : baseOrder.get(node.id);
    const sequenceLength = isOverlay ? overlayNodes.length : baseNodes.length;
    const angle = (sequenceIndex / Math.max(sequenceLength, 1)) * Math.PI * 2 - Math.PI / 2;
    const ring = isOverlay ? 0.74 : (sequenceIndex < 12 ? 0.58 : 1);
    state.nodePositions.set(node.id, {
      x: centerX + Math.cos(angle) * radiusX * ring,
      y: centerY + Math.sin(angle) * radiusY * ring,
      vx: 0,
      vy: 0,
    });
    if (isOverlay) {
      added.overlays += 1;
      state.fixedNodes.add(node.id);
    } else {
      added.base += 1;
    }
  });
  return added;
}

function startSimulation(alpha = 0.6) {
  if (state.graphPaused) return;
  state.alpha = Math.min(0.45, Math.max(state.alpha, alpha));
  if (state.simulationFrame) return;
  const step = () => {
    state.simulationFrame = null;
    if (state.graphPaused) return;
    tickSimulation();
    updateGraphElements();
    if (state.alpha > 0.04) {
      state.simulationFrame = requestAnimationFrame(step);
    }
  };
  state.simulationFrame = requestAnimationFrame(step);
}

function tickSimulation() {
  const { nodes, edges } = visibleGraphData();
  const alpha = state.alpha;
  const positions = state.nodePositions;
  const centerX = state.graphSize.width / 2;
  const centerY = state.graphSize.height / 2;
  for (const edge of edges) {
    const source = positions.get(edge.source);
    const target = positions.get(edge.target);
    if (!source || !target) continue;
    const dx = target.x - source.x;
    const dy = target.y - source.y;
    const distance = Math.max(1, Math.hypot(dx, dy));
    const desired = 72 + Math.min(70, distance * 0.04);
    const force = (distance - desired) * 0.012 * alpha;
    const fx = (dx / distance) * force;
    const fy = (dy / distance) * force;
    if (!state.fixedNodes.has(edge.source)) {
      source.vx = (source.vx || 0) + fx;
      source.vy = (source.vy || 0) + fy;
    }
    if (!state.fixedNodes.has(edge.target)) {
      target.vx = (target.vx || 0) - fx;
      target.vy = (target.vy || 0) - fy;
    }
  }
  for (let i = 0; i < nodes.length; i += 1) {
    const a = positions.get(nodes[i].id);
    if (!a) continue;
    for (let j = i + 1; j < nodes.length; j += 1) {
      const b = positions.get(nodes[j].id);
      if (!b) continue;
      let dx = b.x - a.x;
      let dy = b.y - a.y;
      let distanceSq = dx * dx + dy * dy;
      if (distanceSq < 0.01) {
        dx = 0.1;
        dy = 0.1;
        distanceSq = 0.02;
      }
      if (distanceSq > 18000) continue;
      const distance = Math.sqrt(distanceSq);
      const strength = 900 * alpha / distanceSq;
      const fx = (dx / distance) * strength;
      const fy = (dy / distance) * strength;
      if (!state.fixedNodes.has(nodes[i].id)) {
        a.vx = (a.vx || 0) - fx;
        a.vy = (a.vy || 0) - fy;
      }
      if (!state.fixedNodes.has(nodes[j].id)) {
        b.vx = (b.vx || 0) + fx;
        b.vy = (b.vy || 0) + fy;
      }
    }
  }
  for (const node of nodes) {
    const pos = positions.get(node.id);
    if (!pos) continue;
    if (state.fixedNodes.has(node.id)) {
      pos.vx = 0;
      pos.vy = 0;
      continue;
    }
    pos.vx = ((pos.vx || 0) + (centerX - pos.x) * 0.002 * alpha) * 0.84;
    pos.vy = ((pos.vy || 0) + (centerY - pos.y) * 0.002 * alpha) * 0.84;
    if (state.dragState?.type === "node" && state.dragState.id === node.id) {
      pos.vx = 0;
      pos.vy = 0;
      continue;
    }
    pos.x = Math.max(18, Math.min(state.graphSize.width - 18, pos.x + pos.vx));
    pos.y = Math.max(18, Math.min(state.graphSize.height - 18, pos.y + pos.vy));
  }
  state.alpha *= 0.92;
}

function graphEdgeGeometry(edge, nodeById) {
  const source = state.nodePositions.get(edge.source);
  const target = state.nodePositions.get(edge.target);
  if (!source || !target) return null;
  const sourceRadius = graphNodeRadius(nodeById.get(edge.source)) + 2;
  const targetRadius = graphNodeRadius(nodeById.get(edge.target)) + 4;
  const offset = Number(edge.parallelOffset || 0);

  if (edge.source === edge.target) {
    const loopDirection = offset < 0 ? -1 : 1;
    const loopRadius = (28 + Math.abs(offset)) * loopDirection;
    const loopSize = Math.abs(loopRadius);
    const startX = source.x;
    const startY = source.y - sourceRadius;
    return {
      d: `M ${startX} ${startY} C ${source.x + loopRadius} ${source.y - loopSize * 1.8}, ${source.x + loopRadius * 1.8} ${source.y + loopSize * 0.3}, ${source.x + targetRadius * loopDirection * 0.7} ${source.y + targetRadius * 0.7}`,
      labelX: source.x + loopRadius * 1.25,
      labelY: source.y - loopSize * 0.72,
      normalX: loopDirection,
      normalY: 0,
      tangentX: 0,
      tangentY: 1,
    };
  }

  const dx = target.x - source.x;
  const dy = target.y - source.y;
  const distance = Math.max(1, Math.hypot(dx, dy));
  const unitX = dx / distance;
  const unitY = dy / distance;
  const startX = source.x + unitX * sourceRadius;
  const startY = source.y + unitY * sourceRadius;
  const endX = target.x - unitX * targetRadius;
  const endY = target.y - unitY * targetRadius;
  const canonicalForward = String(edge.source) <= String(edge.target);
  const canonicalX = canonicalForward ? unitX : -unitX;
  const canonicalY = canonicalForward ? unitY : -unitY;
  const normalX = -canonicalY;
  const normalY = canonicalX;
  const controlX = (startX + endX) / 2 + normalX * offset;
  const controlY = (startY + endY) / 2 + normalY * offset;
  const labelT = 0.24;
  const inverseT = 1 - labelT;
  const labelNudge = offset === 0 ? 7 : Math.sign(offset) * 5;
  return {
    d: `M ${startX} ${startY} Q ${controlX} ${controlY} ${endX} ${endY}`,
    labelX: inverseT * inverseT * startX + 2 * inverseT * labelT * controlX
      + labelT * labelT * endX + normalX * labelNudge,
    labelY: inverseT * inverseT * startY + 2 * inverseT * labelT * controlY
      + labelT * labelT * endY + normalY * labelNudge - 2,
    normalX,
    normalY,
    tangentX: unitX,
    tangentY: unitY,
  };
}

function positionGraphEdgeLabels(svg, edgeByKey, geometryByKey) {
  const placed = [...(state.nodeLabelBoxes || [])];
  for (const labelEl of svg.querySelectorAll("[data-edge-label-key]")) {
    const key = labelEl.getAttribute("data-edge-label-key") || "";
    const edge = edgeByKey.get(key);
    if (!edge) continue;
    const geometry = geometryByKey.get(key);
    if (!geometry) continue;
    const visible = labelEl.classList.contains("query-edge-label")
      || labelEl.classList.contains("graph-label-visible")
      || labelEl.classList.contains("active-edge-label");
    const width = Math.max(42, String(labelEl.textContent || "").length * 5.3 + 10);
    const height = 13;
    const offsets = visible ? [
      [0, 0],
      [geometry.normalX * 13, geometry.normalY * 13],
      [-geometry.normalX * 13, -geometry.normalY * 13],
      [geometry.tangentX * 14, geometry.tangentY * 14],
      [-geometry.tangentX * 14, -geometry.tangentY * 14],
      [geometry.normalX * 25, geometry.normalY * 25],
      [-geometry.normalX * 25, -geometry.normalY * 25],
      [geometry.tangentX * 28, geometry.tangentY * 28],
      [-geometry.tangentX * 28, -geometry.tangentY * 28],
      [geometry.normalX * 19 + geometry.tangentX * 17, geometry.normalY * 19 + geometry.tangentY * 17],
      [-geometry.normalX * 19 - geometry.tangentX * 17, -geometry.normalY * 19 - geometry.tangentY * 17],
    ] : [[0, 0]];
    let chosen = offsets[0];
    for (const candidate of offsets) {
      const box = {
        x: geometry.labelX + candidate[0] - width / 2,
        y: geometry.labelY + candidate[1] - height / 2,
        width,
        height,
      };
      chosen = candidate;
      if (!visible || !placed.some((other) => boxesOverlap(box, other))) {
        if (visible) placed.push(box);
        break;
      }
    }
    labelEl.setAttribute("x", geometry.labelX + chosen[0]);
    labelEl.setAttribute("y", geometry.labelY + chosen[1]);
  }
}

function updateGraphElements() {
  const svg = $("graph-svg");
  for (const nodeEl of svg.querySelectorAll("[data-node]")) {
    const pos = state.nodePositions.get(nodeEl.getAttribute("data-node"));
    if (pos) nodeEl.setAttribute("transform", `translate(${pos.x}, ${pos.y})`);
  }
  const nodeById = new Map(graphNodes().map((node) => [node.id, node]));
  const edgeByKey = new Map(graphEdges().map((edge) => [graphEdgeKey(edge), edge]));
  const geometryByKey = new Map();
  for (const edgeEl of svg.querySelectorAll("[data-source][data-target]")) {
    const key = edgeEl.getAttribute("data-edge-key") || "";
    const edge = edgeByKey.get(key);
    if (!edge) continue;
    const geometry = graphEdgeGeometry(edge, nodeById);
    if (!geometry) continue;
    geometryByKey.set(key, geometry);
    edgeEl.setAttribute("d", geometry.d);
  }
  updateGraphLabels();
  positionGraphEdgeLabels(svg, edgeByKey, geometryByKey);
}

function updateGraphStateClasses() {
  const svg = $("graph-svg");
  const nodeById = new Map(graphNodes().map((node) => [node.id, node]));
  const highlights = graphHighlightSets();
  const hasSearch = Boolean(state.graphSearch.trim());
  for (const el of svg.querySelectorAll("[data-node]")) {
    const id = el.getAttribute("data-node");
    const node = nodeById.get(id);
    const flags = nodeWorkflowFlags(node, highlights);
    el.classList.toggle("local-kg", flags.localKg);
    el.classList.toggle("run-overlay", flags.runOverlay);
    el.classList.toggle("selected", flags.clicked);
    el.classList.toggle("class-filter-match", flags.classSeed);
    el.classList.toggle("seeded", flags.seed);
    el.classList.toggle("new-local", flags.newLocal);
    el.classList.toggle("sparql-entity", flags.sparqlEntity);
    el.classList.toggle("answer-entity", flags.answerEntity);
    el.classList.toggle("run-context-dim", flags.runContextDim);
    el.classList.toggle("search-match", flags.search);
    el.classList.toggle("search-dim", hasSearch && !flags.search);
    el.classList.toggle("fixed", state.fixedNodes.has(id));
    const markerGroup = el.querySelector(".node-role-markers");
    if (markerGroup) {
      const radius = Number(el.getAttribute("data-radius") || 8);
      markerGroup.innerHTML = nodeRoleMarkerMarkup(flags, radius);
    }
  }
  const edgeByKey = new Map(graphEdges().map((edge) => [graphEdgeKey(edge), edge]));
  for (const edgeEl of svg.querySelectorAll("[data-source][data-target]")) {
    const edge = edgeByKey.get(edgeEl.getAttribute("data-edge-key") || "");
    const queryEdge = Boolean(edge?.queryEdge);
    const sourceNode = nodeById.get(edgeEl.getAttribute("data-source"));
    const targetNode = nodeById.get(edgeEl.getAttribute("data-target"));
    edgeEl.classList.toggle("query-edge", queryEdge);
    edgeEl.classList.toggle("run-context-dim", Boolean(state.selectedRun && !queryEdge));
    const newLocal = Boolean(!state.selectedRun && (
      state.lastNewIris.has(sourceNode?.iri) || state.lastNewIris.has(targetNode?.iri)
    ));
    edgeEl.classList.toggle("new-local", newLocal);
    edgeEl.setAttribute(
      "marker-end",
      `url(#${queryEdge ? "graph-arrow-query" : (newLocal ? "graph-arrow-new" : "graph-arrow-base")})`,
    );
  }
  for (const labelEl of svg.querySelectorAll("[data-edge-label-key]")) {
    const edge = edgeByKey.get(labelEl.getAttribute("data-edge-label-key") || "");
    const queryEdge = Boolean(edge?.queryEdge);
    const selectedIncident = Boolean(
      !state.selectedRun && state.selectedNode?.id
      && (edge?.source === state.selectedNode.id || edge?.target === state.selectedNode.id),
    );
    labelEl.classList.toggle("query-edge-label", queryEdge);
    labelEl.classList.toggle("run-context-dim", Boolean(state.selectedRun && !queryEdge));
    labelEl.classList.toggle("active-edge-label", selectedIncident);
  }
  updateGraphLabels();
}

function updateGraphLabels() {
  const svg = $("graph-svg");
  const nodes = graphNodes();
  if (!svg || !nodes.length) {
    state.nodeLabelBoxes = [];
    return;
  }
  const nodeById = new Map(nodes.map((node) => [node.id, node]));
  const labelCounts = graphNodeLabelCounts(nodes);
  const candidates = [];
  for (const el of svg.querySelectorAll("[data-node]")) {
    el.classList.remove("show-label");
    const id = el.getAttribute("data-node");
    const node = nodeById.get(id);
    const pos = state.nodePositions.get(id);
    if (!node || !pos) continue;
    let priority = 0;
    if (el.classList.contains("selected")) priority = 100;
    else if (el.classList.contains("search-match")) priority = 92;
    else if (el.classList.contains("answer-entity")) priority = 88;
    else if (el.classList.contains("sparql-entity")) priority = 86;
    else if (el.classList.contains("seeded")) priority = 84;
    else if (el.classList.contains("new-local")) priority = 82;
    else if (el.classList.contains("class-filter-match")) priority = 76;
    else if (el.classList.contains("fixed")) priority = 62;
    else if (el.classList.contains("major")) priority = 46;
    else if (Number(node.degree || 0) >= 4) priority = 34;
    if (!priority) continue;
    const radius = Math.min(16, 7 + Math.sqrt(Number(node.degree || 1)));
    const label = graphDisplayLabel(node, labelCounts);
    const width = Math.min(245, Math.max(52, label.length * 5.7 + 12));
    const height = 16;
    let x = pos.x + radius + 5;
    let y = pos.y - 9;
    if (x + width > state.graphSize.width - 6) {
      x = pos.x - radius - width - 5;
    }
    if (y < 6) {
      y = pos.y + radius + 5;
    }
    candidates.push({
      el,
      textEl: el.querySelector("text"),
      pos,
      priority,
      degree: Number(node.degree || 0),
      box: { x, y, width, height },
    });
  }
  candidates.sort((a, b) => b.priority - a.priority || b.degree - a.degree);
  const placed = [];
  const maxLabels = Math.min(28, Math.max(8, Math.floor(state.graphSize.width / 42)));
  for (const candidate of candidates) {
    if (placed.length >= maxLabels && candidate.priority < 80) continue;
    const overlaps = placed.some((box) => boxesOverlap(candidate.box, box));
    if (!overlaps || candidate.priority >= 95) {
      candidate.el.classList.add("show-label");
      if (candidate.textEl) {
        candidate.textEl.setAttribute("x", candidate.box.x - candidate.pos.x);
        candidate.textEl.setAttribute("y", candidate.box.y - candidate.pos.y + 11);
      }
      placed.push(candidate.box);
    }
  }
  state.nodeLabelBoxes = placed;
}

function boxesOverlap(a, b) {
  const margin = 5;
  return !(
    a.x + a.width + margin < b.x ||
    b.x + b.width + margin < a.x ||
    a.y + a.height + margin < b.y ||
    b.y + b.height + margin < a.y
  );
}

function refreshGraphContext() {
  document.body.classList.toggle("run-selected", Boolean(state.selectedRun));
  renderGraphSearch();
  if (state.neighborhoodOnly || graphDomNeedsSync()) {
    renderGraph();
  } else {
    updateGraphStateClasses();
    renderGraphCaption();
  }
}

function graphDomNeedsSync() {
  const svg = $("graph-svg");
  if (!svg) return false;
  const expectedNodes = new Set(graphNodes().map((node) => node.id));
  const renderedNodes = Array.from(svg.querySelectorAll("[data-node]"), (el) => el.getAttribute("data-node"));
  if (renderedNodes.length !== expectedNodes.size || renderedNodes.some((id) => !expectedNodes.has(id))) {
    return true;
  }
  const expectedEdges = new Set(graphEdges().map(graphEdgeKey));
  const renderedEdges = Array.from(
    svg.querySelectorAll("[data-edge-key]"),
    (el) => el.getAttribute("data-edge-key"),
  );
  return renderedEdges.length !== expectedEdges.size || renderedEdges.some((key) => !expectedEdges.has(key));
}

function applyGraphTransform() {
  const viewport = $("graph-svg").querySelector("#graph-viewport");
  if (!viewport) return;
  const { x, y, scale } = state.graphView;
  viewport.setAttribute("transform", `translate(${x}, ${y}) scale(${scale})`);
}

function focusSelectedRunHighlights() {
  if (!state.selectedRun) return false;
  const highlights = graphHighlightSets();
  const positions = [];
  for (const node of graphNodes()) {
    const flags = nodeWorkflowFlags(node, highlights);
    if (!(flags.sparqlEntity || flags.answerEntity)) continue;
    const pos = state.nodePositions.get(node.id);
    if (pos) positions.push(pos);
  }
  if (!positions.length) return false;

  stopSimulation();
  const minX = Math.min(...positions.map((pos) => pos.x));
  const maxX = Math.max(...positions.map((pos) => pos.x));
  const minY = Math.min(...positions.map((pos) => pos.y));
  const maxY = Math.max(...positions.map((pos) => pos.y));
  const padding = 64;
  const spanX = Math.max(54, maxX - minX + 48);
  const spanY = Math.max(54, maxY - minY + 48);
  const availableWidth = Math.max(120, state.graphSize.width - padding * 2);
  const availableHeight = Math.max(120, state.graphSize.height - padding * 2);
  const scale = Math.min(1.65, Math.max(0.55, Math.min(availableWidth / spanX, availableHeight / spanY)));
  const centerX = (minX + maxX) / 2;
  const centerY = (minY + maxY) / 2;
  state.graphView = {
    scale,
    x: state.graphSize.width / 2 - centerX * scale,
    y: state.graphSize.height / 2 - centerY * scale,
  };
  applyGraphTransform();
  return true;
}

function markSelectedNode() {
  updateGraphStateClasses();
}

function svgPoint(svg, event) {
  const point = svg.createSVGPoint();
  point.x = event.clientX;
  point.y = event.clientY;
  const ctm = svg.getScreenCTM();
  if (!ctm) {
    return { x: 0, y: 0 };
  }
  return point.matrixTransform(ctm.inverse());
}

function graphPoint(svg, event) {
  const point = svgPoint(svg, event);
  return {
    x: (point.x - state.graphView.x) / state.graphView.scale,
    y: (point.y - state.graphView.y) / state.graphView.scale,
  };
}

function eventPointerId(event) {
  return event.pointerId ?? "mouse";
}

function startNodeDrag(event, el, nodes) {
  if (state.dragState) return;
  event.preventDefault();
  event.stopPropagation();
  const svg = $("graph-svg");
  const id = el.getAttribute("data-node");
  stopSimulation();
  state.selectedNode = nodes.find((node) => node.id === id) || null;
  const pointer = graphPoint(svg, event);
  const existing = state.nodePositions.get(id) || { x: pointer.x, y: pointer.y, vx: 0, vy: 0 };
  state.dragState = {
    type: "node",
    id,
    pointerId: eventPointerId(event),
    clientX: event.clientX,
    clientY: event.clientY,
    offsetX: pointer.x - existing.x,
    offsetY: pointer.y - existing.y,
    moved: false,
  };
  if (event.pointerId !== undefined && svg.setPointerCapture) {
    svg.setPointerCapture(event.pointerId);
  }
  markSelectedNode();
  el.classList.add("dragging");
  renderNodeDetails();
}

function handleGraphPointerDown(event) {
  if (state.dragState) return;
  const svg = $("graph-svg");
  if (event.target.closest?.(".node")) return;
  event.preventDefault();
  if (event.pointerId !== undefined && svg.setPointerCapture) {
    svg.setPointerCapture(event.pointerId);
  }
  state.dragState = {
    type: "pan",
    pointerId: eventPointerId(event),
    clientX: event.clientX,
    clientY: event.clientY,
    startX: state.graphView.x,
    startY: state.graphView.y,
  };
}

function handleGraphPointerMove(event) {
  const drag = state.dragState;
  if (!drag || drag.pointerId !== eventPointerId(event)) return;
  const svg = $("graph-svg");
  event.preventDefault();
  if (drag.type === "node") {
    const clientDistance = Math.hypot(event.clientX - drag.clientX, event.clientY - drag.clientY);
    if (!drag.moved && clientDistance < DRAG_THRESHOLD_PX) {
      return;
    }
    drag.moved = true;
    const pos = graphPoint(svg, event);
    const existing = state.nodePositions.get(drag.id) || { vx: 0, vy: 0 };
    state.nodePositions.set(drag.id, {
      ...existing,
      x: pos.x - drag.offsetX,
      y: pos.y - drag.offsetY,
      vx: 0,
      vy: 0,
    });
    updateGraphElements();
    return;
  }
  if (drag.type === "pan") {
    const rect = svg.getBoundingClientRect();
    const dx = (event.clientX - drag.clientX) * (state.graphSize.width / Math.max(rect.width, 1));
    const dy = (event.clientY - drag.clientY) * (state.graphSize.height / Math.max(rect.height, 1));
    state.graphView.x = drag.startX + dx;
    state.graphView.y = drag.startY + dy;
    applyGraphTransform();
  }
}

function handleGraphPointerUp(event) {
  const drag = state.dragState;
  if (!drag || drag.pointerId !== eventPointerId(event)) return;
  const svg = $("graph-svg");
  for (const el of svg.querySelectorAll(".node.dragging")) {
    el.classList.remove("dragging");
  }
  if (event.pointerId !== undefined && svg.hasPointerCapture(event.pointerId)) {
    svg.releasePointerCapture(event.pointerId);
  }
  if (drag.type === "node" && drag.moved) {
    state.fixedNodes.add(drag.id);
  }
  state.dragState = null;
  if (state.neighborhoodOnly) {
    refreshGraphContext();
  } else {
    updateGraphStateClasses();
    updateGraphElements();
  }
}

function handleGraphWheel(event) {
  if (event.ctrlKey || event.metaKey) {
    event.preventDefault();
  }
}

function renderNodeDetails() {
  const node = state.selectedNode;
  if (!node) {
    $("node-details").innerHTML = "<dt>Status</dt><dd>No node selected</dd>";
    return;
  }
  const roles = nodeWorkflowRoleLabels(node);
  $("node-details").innerHTML = `
    <dt>Label</dt><dd>${escapeHtml(node.label)}</dd>
    <dt>Highlight role</dt><dd>${escapeHtml(roles.join(", "))}</dd>
    <dt>Kind</dt><dd>${escapeHtml(node.kind)}</dd>
    <dt>Degree</dt><dd>${escapeHtml(String(node.degree || 0))}</dd>
    <dt>IRI</dt><dd>${escapeHtml(node.iri || "")}</dd>`;
}

function nodeWorkflowRoleLabels(node) {
  const flags = nodeWorkflowFlags(node);
  const labels = [];
  if (flags.clicked) labels.push("Clicked entity");
  if (flags.search) labels.push("Search match");
  if (flags.seed) labels.push("Seed entity");
  if (flags.newLocal) labels.push("Newly added entity");
  if (flags.sparqlEntity) labels.push("Entity in generated SPARQL query");
  if (flags.answerEntity) labels.push("Answer in generated SPARQL query");
  if (!labels.length) labels.push("Entity in local KG");
  return labels;
}

function renderTriples() {
  const triples = state.session?.graph?.triples || [];
  $("triple-count").textContent = `${asCount(triples.length)} shown`;
  $("triple-table").innerHTML = triples.slice(0, 60).map((triple) => (
    `<div class="triple-row">
      <span>${escapeHtml(triple.subject)}</span>
      <span>${escapeHtml(triple.predicate)}</span>
      <span>${escapeHtml(triple.object)}</span>
    </div>`
  )).join("");
}

async function submitJob(path, payload, onUpdate = null) {
  const data = await fetchJson(path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  const job = data.job;
  if (onUpdate) onUpdate(job);
  toast(`${job.kind} job started`);
  return pollJob(job.id, onUpdate);
}

async function pollJob(jobId, onUpdate = null) {
  for (;;) {
    const data = await fetchJson(`/api/jobs/${jobId}`);
    const job = data.job;
    if (onUpdate) onUpdate(job);
    if (job.status === "succeeded") return job.result;
    if (job.status === "failed") throw new Error(job.error || "Job failed");
    await new Promise((resolve) => setTimeout(resolve, 900));
  }
}

function randomSelectSeeds() {
  const seeds = randomSeedCandidates();
  if (!seeds.length) return;
  clearStepAndUpstreamDone("seeds");
  state.workflowOpenSteps.add("seeds");
  state.selectionListOrder.seeds = null;
  const shuffled = shuffle(seeds);
  state.selectedSeeds = new Set(shuffled.slice(0, RANDOM_SEED_COUNT).map((seed) => seed.iri));
  renderWorkflowState();
  toast(`Selected ${state.selectedSeeds.size} random seed entities from ${randomSeedPoolLabel()}`);
}

function clearSeeds() {
  markStepAndDownstreamUndone("seeds");
  state.selectedSeeds = new Set();
  state.selectedExamples = new Set();
  state.selectionListOrder.seeds = null;
  state.selectionListOrder.examples = null;
  state.selectedRun = null;
  state.latestGeneratedRun = null;
  state.lastNewIris = new Set();
  state.expandedRunKey = null;
  renderWorkflowState();
}

function randomSelectExamples() {
  const examples = state.session?.example_questions || [];
  if (!examples.length) return;
  clearStepAndUpstreamDone("examples");
  state.workflowOpenSteps.add("examples");
  state.selectionListOrder.examples = null;
  const shuffled = shuffle(examples);
  state.selectedExamples = new Set(shuffled.slice(0, RANDOM_EXAMPLE_COUNT).map((example) => example.id));
  renderWorkflowState();
  toast(`Selected ${state.selectedExamples.size} random example questions`);
}

function clearExamples() {
  markStepAndDownstreamUndone("examples");
  state.selectedExamples = new Set();
  state.selectionListOrder.examples = null;
  state.selectedRun = null;
  state.latestGeneratedRun = null;
  state.lastNewIris = new Set();
  state.expandedRunKey = null;
  renderWorkflowState();
}

function shuffle(items) {
  const out = [...items];
  for (let i = out.length - 1; i > 0; i -= 1) {
    const j = Math.floor(Math.random() * (i + 1));
    [out[i], out[j]] = [out[j], out[i]];
  }
  return out;
}

function setLiveRunState(updates) {
  const previous = state.liveRun || {};
  state.liveRun = {
    ...previous,
    ...updates,
    startedAt: previous.startedAt || updates.startedAt || Date.now(),
  };
  renderDemoScript();
  renderRunControls();
}

function updateLiveRunFromJob(job) {
  const status = job.status || "queued";
  let message = "Submitting live generation job...";
  if (status === "queued") {
    message = "Queued live generation job...";
  } else if (status === "running") {
    message = `${job.message || "Fetching endpoint triples, calling OpenRouter, and executing generated SPARQL"}...`;
  } else if (status === "succeeded") {
    const run = job.result?.run || {};
    const category = run.diagnostics?.failure_category || "";
    message = run.accepted
      ? "Generated SPARQL returned rows; updating local run log..."
      : (category === "Endpoint unavailable"
          ? `Endpoint unavailable: ${run.error || run.validation?.message || "see run log"}`
          : `Generated SPARQL validation failed: ${run.error || run.validation?.message || "see run log"}`);
  } else if (status === "failed") {
    message = job.error || "Live generation failed.";
  }
  const resultStatus = job.result?.run?.status || "";
  const failureCategory = job.result?.run?.diagnostics?.failure_category || "";
  setLiveRunState({
    jobId: job.id,
    status,
    phase: job.phase || status,
    events: job.events || [],
    resultStatus,
    failureCategory,
    running: status === "queued" || status === "running",
    message,
  });
}

async function generateRun() {
  if (!state.selectedSeeds.size || !state.selectedExamples.size) {
    toast("Select seed entities and example questions first");
    return;
  }
  const button = $("generate-run-button");
  if (button) button.disabled = true;
  state.selectedRun = null;
  state.latestGeneratedRun = null;
  state.lastNewIris = new Set();
  state.expandedRunKey = null;
  state.workflowOpenSteps.add("validation");
  setLiveRunState({
    status: "queued",
    running: true,
    startedAt: Date.now(),
    seedCount: state.selectedSeeds.size,
    exampleCount: state.selectedExamples.size,
    message: "Submitting live generation job...",
  });
  setModePill("Live running", "pill warn");
  try {
    const result = await submitJob("/api/jobs/generate-run", {
      dataset: state.dataset,
      scope: state.scope,
      endpoint: state.session?.dataset?.endpoint,
      seed_entities: Array.from(state.selectedSeeds),
      example_ids: Array.from(state.selectedExamples),
      persist: true,
      endpoint_health_timeout: 3,
      expansion_timeout: 6,
      max_expansion_candidates: 4,
    }, updateLiveRunFromJob);
    if (result.graph) {
      state.session.graph = result.graph;
    }
    const run = result.run;
    state.session.runs = [run, ...(state.session.runs || [])];
    state.selectedRun = run;
    state.latestGeneratedRun = run;
    state.expandedRunKey = null;
    state.selectedSeeds = new Set((run.selected_seed_entities || []).map((seed) => seed.iri).filter(Boolean));
    state.selectedExamples = new Set((run.selected_examples || []).map((example) => example.id).filter(Boolean));
    state.lastNewIris = new Set(runNewLocalKgIris(run));
    state.liveRun = null;
    clearStepAndUpstreamDone("evidence");
    state.workflowOpenSteps.delete("validation");
    state.workflowOpenSteps.delete("evidence");
    renderAll();
    setModePill(run.accepted ? "Validation passed" : "Validation failed", run.accepted ? "pill" : "pill warn");
    toast(run.accepted ? "Generated SPARQL returned result rows" : `Generated SPARQL validation failed: ${run.error || run.validation?.message || "see log"}`);
  } catch (error) {
    setLiveRunState({
      status: "failed",
      running: false,
      message: error.message,
    });
    setModePill("Live error", "pill warn");
    toast(error.message);
  } finally {
    renderRunControls();
  }
}

async function regenerateRejectedRun(run = null) {
  const sourceRun = run || state.selectedRun || state.latestGeneratedRun;
  if (!isRejectedRun(sourceRun)) {
    toast("Open a rejected generated question before regenerating.");
    return;
  }
  if (state.liveRun?.running) {
    toast("A generation run is already active.");
    return;
  }
  if (!state.openrouterAvailable) {
    toast("Configure OPENROUTER_API_KEY before regenerating.");
    return;
  }
  const selection = regenerateSelection(sourceRun);
  if (!selection.seeds.length || !selection.examples.length) {
    toast("This rejected run does not store seed/example selections. Select them manually, then generate again.");
    return;
  }
  state.selectedSeeds = new Set(selection.seeds);
  state.selectedExamples = new Set(selection.examples);
  state.workflowOpenSteps.add("validation");
  clearStepAndUpstreamDone("validation");
  renderWorkflowState();
  await generateRun();
}

function toggleGraphPause() {
  state.graphPaused = !state.graphPaused;
  $("pause-graph-button").textContent = state.graphPaused ? "Resume" : "Pause";
  if (!state.graphPaused) {
    startSimulation(0.28);
  }
}

function fitGraph() {
  state.graphView = { x: 0, y: 0, scale: 1 };
  applyGraphTransform();
  startSimulation(0.22);
}

function zoomGraph(factor) {
  const oldScale = state.graphView.scale;
  const nextScale = Math.min(MAX_GRAPH_SCALE, Math.max(MIN_GRAPH_SCALE, oldScale * factor));
  if (nextScale === oldScale) return;
  const point = {
    x: state.graphSize.width / 2,
    y: state.graphSize.height / 2,
  };
  const graphX = (point.x - state.graphView.x) / oldScale;
  const graphY = (point.y - state.graphView.y) / oldScale;
  state.graphView.scale = nextScale;
  state.graphView.x = point.x - graphX * nextScale;
  state.graphView.y = point.y - graphY * nextScale;
  applyGraphTransform();
}

function focusNode(nodeId) {
  const pos = state.nodePositions.get(nodeId);
  const node = graphNodes().find((item) => item.id === nodeId);
  if (!pos || !node) return false;
  state.selectedNode = node;
  const scale = Math.max(1.15, Math.min(1.8, state.graphView.scale || 1));
  state.graphView = {
    scale,
    x: state.graphSize.width / 2 - pos.x * scale,
    y: state.graphSize.height / 2 - pos.y * scale,
  };
  applyGraphTransform();
  renderNodeDetails();
  refreshGraphContext();
  return true;
}

function focusFirstSearchMatch() {
  const matches = graphSearchMatches();
  const first = graphNodes().find((node) => matches.has(node.id));
  if (!first) {
    toast("No matching graph node");
    return;
  }
  focusNode(first.id);
}

function updateGraphSearch(query, focus = false) {
  state.graphSearch = query.trim();
  renderGraphSearch();
  if (state.neighborhoodOnly) {
    renderGraph();
  } else {
    updateGraphStateClasses();
  }
  if (focus && state.graphSearch) {
    focusFirstSearchMatch();
  }
}

function clearGraphSearch() {
  updateGraphSearch("");
}

function setNeighborhoodFilter(enabled) {
  state.neighborhoodOnly = enabled;
  if (enabled && !activeNeighborhoodAnchors().size) {
    toast("Select seeds, a node, a run result, or a search match to filter a neighborhood");
  }
  renderGraphSearch();
  renderGraph();
}

function setNeighborhoodDepth(value) {
  const depth = Number(value);
  state.neighborhoodDepth = depth === 2 ? 2 : 1;
  renderGraphSearch();
  if (state.neighborhoodOnly) {
    renderGraph();
  }
}

function focusAnswerValue(value) {
  if (!value) return;
  const candidates = [value];
  if (value.startsWith("http://") || value.startsWith("https://")) {
    candidates.push(compactValueLabel(value));
  }
  for (const candidate of candidates) {
    updateGraphSearch(candidate);
    if (graphSearchMatches().size > 0) {
      focusFirstSearchMatch();
      return;
    }
  }
  state.selectedNode = null;
  renderNodeDetails();
  refreshGraphContext();
  toast("No matching graph node");
}

function bindingText(value) {
  if (value && typeof value === "object" && "value" in value) {
    return value.value;
  }
  return String(value ?? "");
}

function escapeHtml(value) {
  return String(value ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#039;");
}

function escapeAttr(value) {
  return escapeHtml(value);
}

function bindEvents() {
  $("dataset-select").addEventListener("change", async (event) => {
    state.dataset = event.target.value;
    populateScopeSelector();
    await loadSession();
  });
  $("scope-select").addEventListener("change", async (event) => {
    state.scope = event.target.value;
    renderArtifactStatus();
    await loadSession();
  });
  document.addEventListener("click", (event) => {
    const button = event.target.closest("[data-regenerate-run]");
    if (!button) return;
    event.preventDefault();
    regenerateRejectedRun();
  });
  $("reload-button").addEventListener("click", loadSession);
  $("demo-reset-button").addEventListener("click", resetLiveWorkflow);
  $("zoom-out-button").addEventListener("click", () => zoomGraph(0.84));
  $("zoom-in-button").addEventListener("click", () => zoomGraph(1.18));
  $("fit-graph-button").addEventListener("click", fitGraph);
  $("pause-graph-button").addEventListener("click", toggleGraphPause);
  $("node-search-input").addEventListener("input", (event) => {
    updateGraphSearch(event.target.value);
  });
  $("node-search-input").addEventListener("keydown", (event) => {
    if (event.key === "Enter") {
      event.preventDefault();
      focusFirstSearchMatch();
    }
  });
  $("focus-search-button").addEventListener("click", focusFirstSearchMatch);
  $("clear-search-button").addEventListener("click", clearGraphSearch);
  $("neighborhood-toggle").addEventListener("change", (event) => {
    setNeighborhoodFilter(event.target.checked);
  });
  $("neighborhood-depth").addEventListener("change", (event) => {
    setNeighborhoodDepth(event.target.value);
  });
  $("graph-svg").addEventListener("pointerdown", handleGraphPointerDown);
  $("graph-svg").addEventListener("pointermove", handleGraphPointerMove);
  $("graph-svg").addEventListener("pointerup", handleGraphPointerUp);
  $("graph-svg").addEventListener("pointercancel", handleGraphPointerUp);
  $("graph-svg").addEventListener("wheel", handleGraphWheel, { passive: false });
  window.addEventListener("resize", () => {
    if (state.session) renderGraph();
  });
}

async function start() {
  bindEvents();
  try {
    await loadDatasets();
    await loadSession();
  } catch (error) {
    toast(error.message);
  }
}

start();
