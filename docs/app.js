/**
 * Microscopic Blood Cell Counter & Anomaly Detector — Web Demo Controller
 * Drives the client-side Web Worker CV pipeline, interactive canvas viewport,
 * 7-stage filmstrip, sortable cell inspector, histograms, and CSV/PNG exports.
 */

'use strict';

const SAMPLES = [
  {
    id: 'real-normal',
    label: 'Normal Peripheral Smear (Real Microscopy · ~500 cells)',
    paths: [
      'samples/normal-peripheral-smear.jpg',
      '../samples/3666-Normal peripheral blood smear - 1..JPG'
    ]
  },
  {
    id: 'clean-giemsa',
    label: 'Giemsa Blood Smear (Clean · 41 cells)',
    paths: [
      'samples/sample1_giemsa_blood_smear.jpg',
      '../samples/Clean/sample1_giemsa_blood_smear.jpg'
    ]
  },
  {
    id: 'clean-overlap',
    label: 'Overlapping RBCs / Rouleaux (44 cells)',
    paths: [
      'samples/sample2_overlapping_rbcs.jpg',
      '../samples/Clean/sample2_overlapping_rbcs.jpg'
    ]
  },
  {
    id: 'clean-poikilo',
    label: 'Poikilocytosis Anomalies (39 cells)',
    paths: [
      'samples/sample3_poikilocytosis_anomalies.jpg',
      '../samples/Clean/sample3_poikilocytosis_anomalies.jpg'
    ]
  },
  {
    id: 'clean-wbc',
    label: 'Leukocyte Neutrophils (36 cells)',
    paths: [
      'samples/sample4_leukocyte_neutrophils.jpg',
      '../samples/Clean/sample4_leukocyte_neutrophils.jpg'
    ]
  },
  {
    id: 'bundled-demo',
    label: 'Bundled Demo Smear (data/sample.jpg · 40 cells)',
    paths: [
      'samples/sample.jpg',
      '../data/sample.jpg'
    ]
  }
];

const STAGE_META = [
  { key: '1_original', num: '01', name: 'Acquisition', sub: 'Source smear', desc: 'Original RGB peripheral blood smear prior to color-space decomposition and illumination normalization.' },
  { key: '2_enhanced', num: '02', name: 'CLAHE Contrast', sub: 'Green absorption', desc: 'Illumination-compensated green channel enhanced via Contrast Limited Adaptive Histogram Equalization (8x8 tiles).' },
  { key: '3_binary', num: '03', name: 'Binarization', sub: 'Otsu / Adaptive', desc: 'Foreground cellular mask separating stained bodies from slide glass, plus azurophilic platelet stain recovery.' },
  { key: '4_morph', num: '04', name: 'Morphological', sub: 'Cleaned mask', desc: 'Border-padded flood-fill bridges biconcave RBC central pallor; 3x3 opening removes dust and excludes cropped border cells.' },
  { key: '5_distance', num: '05', name: 'Distance Relief', sub: 'Euclidean L2', desc: 'Exact Euclidean distance transform highlights cell centroids as high-relief peaks and touching necks as saddle valleys.' },
  { key: '6_watershed', num: '06', name: 'Watershed', sub: 'Basin markers', desc: 'Multi-scale peak NMS seeds flood via marker-controlled watershed, erecting white dam lines between touching RBCs.' },
  { key: '7_overlay', num: '07', name: 'Classification', sub: 'Labeled overlay', desc: 'Final rule-based morphology classification with contours, bounding boxes, and anomaly tags.' }
];

const CLASS_STYLE = {
  'Normal RBC': { stroke: '#22c55e', badge: 'normal', short: 'Normal RBC' },
  'Abnormal / Irregular RBC': { stroke: '#ef4444', badge: 'abnormal', short: 'Abnormal RBC' },
  'WBC': { stroke: '#3b82f6', badge: 'wbc', short: 'WBC' },
  'Platelet': { stroke: '#f97316', badge: 'platelet', short: 'Platelet' }
};

const state = {
  worker: null,
  jobSeq: 0,
  activeJobId: 0,
  sourceImage: null,
  sourceName: '',
  width: 0,
  height: 0,
  sourceCanvas: document.createElement('canvas'),
  records: [],
  summary: null,
  stageImageData: {},
  activeStage: '7_overlay',
  selectedCellId: null,
  filterClass: 'ALL',
  searchQuery: '',
  sortCol: 'id',
  sortAsc: true,
  zoom: 'fit',
  showLabels: true,
  showContours: true,
  visibleClasses: {
    'Normal RBC': true,
    'Abnormal / Irregular RBC': true,
    'WBC': true,
    'Platelet': true
  }
};

// DOM references
const els = {};

function $(id) { return document.getElementById(id); }

function init() {
  els.sampleSelect = $('sampleSelect');
  els.fileInput = $('fileInput');
  els.clipSlider = $('clipSlider');
  els.clipVal = $('clipVal');
  els.peakSlider = $('peakSlider');
  els.peakVal = $('peakVal');
  els.threshSelect = $('threshSelect');
  els.rerunBtn = $('rerunBtn');
  els.resetBtn = $('resetBtn');
  els.runStatus = $('runStatus');
  els.runStatusText = $('runStatusText');
  els.exportCellsBtn = $('exportCellsBtn');
  els.exportSummaryBtn = $('exportSummaryBtn');
  els.exportPngBtn = $('exportPngBtn');

  els.kpiTotal = $('kpiTotal');
  els.kpiTotalSub = $('kpiTotalSub');
  els.kpiNormal = $('kpiNormal');
  els.kpiNormalPct = $('kpiNormalPct');
  els.kpiAbnormal = $('kpiAbnormal');
  els.kpiAbnormalPct = $('kpiAbnormalPct');
  els.kpiWbc = $('kpiWbc');
  els.kpiWbcPct = $('kpiWbcPct');
  els.kpiPlatelet = $('kpiPlatelet');
  els.kpiPlateletPct = $('kpiPlateletPct');

  els.canvasFrame = $('canvasFrame');
  els.mainCanvas = $('mainCanvas');
  els.stageBannerTitle = $('stageBannerTitle');
  els.stageBannerDesc = $('stageBannerDesc');
  els.viewTabs = document.querySelectorAll('.seg-tab[data-view]');
  els.zoomSelect = $('zoomSelect');
  els.toggleLabels = $('toggleLabels');
  els.toggleContours = $('toggleContours');
  els.classCheckboxes = document.querySelectorAll('input[data-class-toggle]');

  els.filterPills = document.querySelectorAll('.pill[data-filter]');
  els.searchInput = $('searchInput');
  els.cellTableBody = $('cellTableBody');
  els.tableCount = $('tableCount');
  els.detailCard = $('detailCard');
  els.stageCardsWrap = $('stageCards');

  els.histArea = $('histArea');
  els.histCirc = $('histCirc');
  els.histAspect = $('histAspect');

  populateSampleDropdown();
  buildStageFilmstrip();
  setupWorker();
  bindEvents();

  // Load default sample immediately
  loadSampleById(SAMPLES[0].id);
}

function populateSampleDropdown() {
  els.sampleSelect.innerHTML = '';
  for (const s of SAMPLES) {
    const opt = document.createElement('option');
    opt.value = s.id;
    opt.textContent = s.label;
    els.sampleSelect.appendChild(opt);
  }
}

function buildStageFilmstrip() {
  els.stageCardsWrap.innerHTML = '';
  for (const st of STAGE_META) {
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = 'stage-card' + (st.key === state.activeStage ? ' active' : '');
    btn.dataset.stage = st.key;
    btn.innerHTML = `
      <canvas id="thumb_${st.key}" width="160" height="120"></canvas>
      <span class="st-num">${st.num}</span>
      <span class="st-name">${st.name}</span>
      <span class="st-sub">${st.sub}</span>
    `;
    btn.addEventListener('click', () => setActiveStage(st.key));
    els.stageCardsWrap.appendChild(btn);
  }
}

function setupWorker() {
  state.worker = new Worker('cv-worker.js');
  state.worker.onmessage = (e) => {
    const msg = e.data;
    if (msg.id !== state.activeJobId) return; // stale result
    if (!msg.ok) {
      setStatus(`Analysis error: ${msg.error}`, false);
      return;
    }

    state.records = msg.records;
    state.summary = msg.summary;
    state.stageImageData = {};

    const { width, height } = msg;
    for (const [key, buf] of Object.entries(msg.stageBuffers || {})) {
      state.stageImageData[key] = new ImageData(new Uint8ClampedArray(buf), width, height);
    }

    // Clear selection if cell no longer exists
    if (state.selectedCellId !== null && !state.records.some((r) => r.id === state.selectedCellId)) {
      state.selectedCellId = null;
    }

    updateKPIs();
    renderStageThumbnails();
    renderMainViewport();
    renderTable();
    renderDetailCard();
    renderHistograms();

    const s = state.summary;
    setStatus(
      `Done in ${s.elapsed_ms} ms · ${s.total_cells} cells (${width}×${height}${s.border_objects_removed ? `, ${s.border_objects_removed} border excl.` : ''})`,
      false
    );
  };
  state.worker.onerror = (err) => {
    setStatus(`Worker error: ${err.message || 'failed to execute pipeline'}`, false);
  };
}

function bindEvents() {
  els.sampleSelect.addEventListener('change', () => {
    loadSampleById(els.sampleSelect.value);
  });

  els.fileInput.addEventListener('change', (e) => {
    const file = e.target.files && e.target.files[0];
    if (file) loadImageFile(file);
    e.target.value = '';
  });

  // Drag & drop on canvas frame
  ['dragenter', 'dragover'].forEach((ev) => {
    els.canvasFrame.addEventListener(ev, (e) => {
      e.preventDefault();
      els.canvasFrame.classList.add('dragover');
    });
  });
  ['dragleave', 'drop'].forEach((ev) => {
    els.canvasFrame.addEventListener(ev, (e) => {
      e.preventDefault();
      els.canvasFrame.classList.remove('dragover');
    });
  });
  els.canvasFrame.addEventListener('drop', (e) => {
    const file = e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0];
    if (file && file.type.startsWith('image/')) loadImageFile(file);
  });

  // Parameter sliders
  let debounceTimer = null;
  const triggerDebounced = () => {
    clearTimeout(debounceTimer);
    debounceTimer = setTimeout(() => runCurrentPipeline(), 160);
  };

  els.clipSlider.addEventListener('input', () => {
    els.clipVal.textContent = Number(els.clipSlider.value).toFixed(2);
    triggerDebounced();
  });
  els.peakSlider.addEventListener('input', () => {
    els.peakVal.textContent = Number(els.peakSlider.value).toFixed(2);
    triggerDebounced();
  });
  els.threshSelect.addEventListener('change', () => runCurrentPipeline());
  els.rerunBtn.addEventListener('click', () => runCurrentPipeline());
  els.resetBtn.addEventListener('click', () => {
    els.clipSlider.value = '2.0';
    els.clipVal.textContent = '2.00';
    els.peakSlider.value = '0.52';
    els.peakVal.textContent = '0.52';
    els.threshSelect.value = 'otsu';
    runCurrentPipeline();
  });

  // Viewport tabs
  els.viewTabs.forEach((btn) => {
    btn.addEventListener('click', () => {
      setActiveStage(btn.dataset.view);
    });
  });

  els.zoomSelect.addEventListener('change', () => {
    state.zoom = els.zoomSelect.value;
    applyZoom();
  });

  els.toggleLabels.addEventListener('change', () => {
    state.showLabels = els.toggleLabels.checked;
    renderMainViewport();
  });
  els.toggleContours.addEventListener('change', () => {
    state.showContours = els.toggleContours.checked;
    renderMainViewport();
  });
  els.classCheckboxes.forEach((cb) => {
    cb.addEventListener('change', () => {
      state.visibleClasses[cb.dataset.classToggle] = cb.checked;
      renderMainViewport();
    });
  });

  // Click cell on canvas
  els.mainCanvas.addEventListener('click', handleCanvasClick);

  // Inspector filters & search
  els.filterPills.forEach((pill) => {
    pill.addEventListener('click', () => {
      els.filterPills.forEach((p) => p.classList.remove('active'));
      pill.classList.add('active');
      state.filterClass = pill.dataset.filter;
      renderTable();
    });
  });

  els.searchInput.addEventListener('input', () => {
    state.searchQuery = els.searchInput.value.trim().toLowerCase();
    renderTable();
  });

  // Sortable table headers
  document.querySelectorAll('.cell-table th[data-sort]').forEach((th) => {
    th.addEventListener('click', () => {
      const col = th.dataset.sort;
      if (state.sortCol === col) state.sortAsc = !state.sortAsc;
      else {
        state.sortCol = col;
        state.sortAsc = col === 'id' || col === 'class';
      }
      renderTable();
    });
  });

  // Exports
  els.exportCellsBtn.addEventListener('click', exportCellsCSV);
  els.exportSummaryBtn.addEventListener('click', exportSummaryCSV);
  els.exportPngBtn.addEventListener('click', exportOverlayPNG);

  // Copy buttons for local CLI commands
  document.querySelectorAll('.copy-btn').forEach((btn) => {
    btn.addEventListener('click', async () => {
      const pre = btn.parentElement.querySelector('pre');
      if (!pre) return;
      try {
        await navigator.clipboard.writeText(pre.innerText);
        const orig = btn.textContent;
        btn.textContent = 'Copied';
        setTimeout(() => { btn.textContent = orig; }, 1400);
      } catch (_) {}
    });
  });
}

function setStatus(text, running) {
  els.runStatusText.textContent = text;
  els.runStatus.classList.toggle('running', Boolean(running));
}

function loadSampleById(sampleId) {
  const sample = SAMPLES.find((s) => s.id === sampleId);
  if (!sample) return;
  setStatus(`Loading ${sample.label}...`, true);
  loadImageWithFallback(sample.paths, 0, sample.label);
}

function loadImageWithFallback(paths, idx, label) {
  if (idx >= paths.length) {
    setStatus('Could not load sample image. Upload a local smear image to analyze.', false);
    return;
  }
  const img = new Image();
  img.crossOrigin = 'anonymous';
  img.onload = () => ingestLoadedImage(img, label);
  img.onerror = () => loadImageWithFallback(paths, idx + 1, label);
  img.src = paths[idx];
}

function loadImageFile(file) {
  setStatus(`Reading ${file.name}...`, true);
  const url = URL.createObjectURL(file);
  const img = new Image();
  img.onload = () => {
    URL.revokeObjectURL(url);
    ingestLoadedImage(img, file.name);
  };
  img.onerror = () => {
    URL.revokeObjectURL(url);
    setStatus(`Unable to decode image: ${file.name}`, false);
  };
  img.src = url;
}

function ingestLoadedImage(img, name) {
  // Cap maximum dimension to 1200px so huge smartphone microscope photos stay snappy in-browser
  const MAX_DIM = 1200;
  let w = img.naturalWidth || img.width;
  let h = img.naturalHeight || img.height;
  if (w > MAX_DIM || h > MAX_DIM) {
    const scale = MAX_DIM / Math.max(w, h);
    w = Math.round(w * scale);
    h = Math.round(h * scale);
  }

  state.sourceImage = img;
  state.sourceName = name;
  state.width = w;
  state.height = h;
  state.selectedCellId = null;

  state.sourceCanvas.width = w;
  state.sourceCanvas.height = h;
  const sctx = state.sourceCanvas.getContext('2d', { willReadFrequently: true });
  sctx.drawImage(img, 0, 0, w, h);

  runCurrentPipeline();
}

function runCurrentPipeline() {
  if (!state.width || !state.height) return;
  const sctx = state.sourceCanvas.getContext('2d', { willReadFrequently: true });
  const imgData = sctx.getImageData(0, 0, state.width, state.height);

  const jobId = ++state.jobSeq;
  state.activeJobId = jobId;
  setStatus('Running 7-stage CV pipeline...', true);

  const copyBuf = imgData.data.buffer.slice(0);
  state.worker.postMessage(
    {
      id: jobId,
      rgbaBuffer: copyBuf,
      width: state.width,
      height: state.height,
      options: {
        clipLimit: parseFloat(els.clipSlider.value),
        tileGridSize: 8,
        blurKernel: 5,
        thresholdMethod: els.threshSelect.value,
        distThreshRatio: parseFloat(els.peakSlider.value),
        minCellArea: 10,
        includeStageBuffers: true
      }
    },
    [copyBuf]
  );
}

function setActiveStage(stageKey) {
  state.activeStage = stageKey;
  els.viewTabs.forEach((btn) => {
    btn.classList.toggle('active', btn.dataset.view === stageKey);
  });
  document.querySelectorAll('.stage-card').forEach((card) => {
    card.classList.toggle('active', card.dataset.stage === stageKey);
  });
  const meta = STAGE_META.find((s) => s.key === stageKey);
  if (meta) {
    els.stageBannerTitle.textContent = `Stage ${meta.num} · ${meta.name}`;
    els.stageBannerDesc.textContent = meta.desc;
  }
  renderMainViewport();
}

function applyZoom() {
  if (!state.width) return;
  const c = els.mainCanvas;
  if (state.zoom === 'fit') {
    c.classList.remove('zoomed');
    c.style.width = '';
    c.style.height = '';
  } else {
    const factor = parseFloat(state.zoom);
    c.classList.add('zoomed');
    c.style.width = `${Math.round(state.width * factor)}px`;
    c.style.height = `${Math.round(state.height * factor)}px`;
  }
}

function renderMainViewport() {
  if (!state.width || !state.height) return;
  const c = els.mainCanvas;
  c.width = state.width;
  c.height = state.height;
  const ctx = c.getContext('2d');

  if (state.activeStage === '1_original') {
    ctx.drawImage(state.sourceCanvas, 0, 0);
  } else if (state.activeStage === '7_overlay') {
    ctx.drawImage(state.sourceCanvas, 0, 0);
    drawDetectionOverlay(ctx, state.records, {
      showLabels: state.showLabels,
      showContours: state.showContours,
      visibleClasses: state.visibleClasses,
      selectedCellId: state.selectedCellId
    });
  } else if (state.stageImageData[state.activeStage]) {
    ctx.putImageData(state.stageImageData[state.activeStage], 0, 0);
  } else {
    ctx.drawImage(state.sourceCanvas, 0, 0);
  }

  applyZoom();
}

function drawDetectionOverlay(ctx, records, opts) {
  ctx.save();
  ctx.lineJoin = 'round';
  ctx.lineCap = 'round';

  const dense = records.length > 150;

  for (let i = 0; i < records.length; i++) {
    const cell = records[i];
    if (opts.visibleClasses && !opts.visibleClasses[cell.class]) continue;

    const style = CLASS_STYLE[cell.class] || { stroke: '#22c55e' };
    const isSelected = cell.id === opts.selectedCellId;
    ctx.strokeStyle = isSelected ? '#facc15' : style.stroke;

    // Contour
    if (opts.showContours && cell.contour && cell.contour.length > 2) {
      ctx.beginPath();
      ctx.moveTo(cell.contour[0][0], cell.contour[0][1]);
      for (let k = 1; k < cell.contour.length; k++) {
        ctx.lineTo(cell.contour[k][0], cell.contour[k][1]);
      }
      ctx.closePath();
      ctx.lineWidth = isSelected ? 3 : (cell.class === 'Platelet' ? 1.3 : 1.8);
      ctx.stroke();
      if (isSelected) {
        ctx.fillStyle = 'rgba(250, 204, 21, 0.22)';
        ctx.fill();
      }
    }

    // Bounding boxes for WBC, Abnormal RBC, Platelet, or selected cell
    if (
      isSelected ||
      cell.class === 'WBC' ||
      cell.class === 'Abnormal / Irregular RBC' ||
      cell.class === 'Platelet'
    ) {
      ctx.lineWidth = isSelected ? 2.5 : (cell.class === 'Platelet' ? 1.2 : 1.8);
      ctx.strokeRect(cell.x, cell.y, cell.width, cell.height);
    }

    // Labels
    if (opts.showLabels || isSelected) {
      let tag = '';
      if (cell.class === 'WBC') tag = `WBC #${cell.id}`;
      else if (cell.class === 'Abnormal / Irregular RBC') tag = `Abn #${cell.id}`;
      else if (cell.class === 'Platelet') tag = dense && !isSelected ? '' : `Plt #${cell.id}`;
      else tag = dense && !isSelected ? '' : `#${cell.id}`;

      if (tag) {
        ctx.font = isSelected ? '700 12px "DM Mono", monospace' : '600 10px "DM Mono", monospace';
        const tx = cell.x;
        const ty = Math.max(12, cell.y - 4);
        ctx.lineWidth = 2.6;
        ctx.strokeStyle = 'rgba(255, 255, 255, 0.88)';
        ctx.strokeText(tag, tx, ty);
        ctx.fillStyle = isSelected ? '#92400e' : style.stroke;
        ctx.fillText(tag, tx, ty);
      }
    }
  }

  // Highlight reticle on selected cell
  if (opts.selectedCellId !== null) {
    const sel = records.find((r) => r.id === opts.selectedCellId);
    if (sel) {
      ctx.strokeStyle = '#facc15';
      ctx.lineWidth = 2;
      ctx.setLineDash([4, 3]);
      ctx.strokeRect(sel.x - 5, sel.y - 5, sel.width + 10, sel.height + 10);
      ctx.setLineDash([]);
    }
  }

  ctx.restore();
}

function renderStageThumbnails() {
  if (!state.width || !state.height) return;
  const tmpCanvas = document.createElement('canvas');
  tmpCanvas.width = state.width;
  tmpCanvas.height = state.height;
  const tmpCtx = tmpCanvas.getContext('2d');

  for (const st of STAGE_META) {
    const thumb = $(`thumb_${st.key}`);
    if (!thumb) continue;
    const tctx = thumb.getContext('2d');
    tctx.clearRect(0, 0, thumb.width, thumb.height);

    if (st.key === '1_original') {
      tctx.drawImage(state.sourceCanvas, 0, 0, thumb.width, thumb.height);
    } else if (st.key === '7_overlay') {
      tmpCtx.drawImage(state.sourceCanvas, 0, 0);
      drawDetectionOverlay(tmpCtx, state.records, {
        showLabels: false,
        showContours: true,
        visibleClasses: { 'Normal RBC': true, 'Abnormal / Irregular RBC': true, 'WBC': true, 'Platelet': true },
        selectedCellId: null
      });
      tctx.drawImage(tmpCanvas, 0, 0, thumb.width, thumb.height);
    } else if (state.stageImageData[st.key]) {
      tmpCtx.putImageData(state.stageImageData[st.key], 0, 0);
      tctx.drawImage(tmpCanvas, 0, 0, thumb.width, thumb.height);
    }
  }
}

function handleCanvasClick(e) {
  if (!state.records.length) return;
  const rect = els.mainCanvas.getBoundingClientRect();
  const x = ((e.clientX - rect.left) / rect.width) * state.width;
  const y = ((e.clientY - rect.top) / rect.height) * state.height;

  // Find closest cell whose bounding box contains (x, y)
  let best = null;
  let bestDist = Infinity;
  for (const cell of state.records) {
    if (
      x >= cell.x - 4 && x <= cell.x + cell.width + 4 &&
      y >= cell.y - 4 && y <= cell.y + cell.height + 4
    ) {
      const d = Math.hypot(x - cell.cx, y - cell.cy);
      if (d < bestDist) {
        bestDist = d;
        best = cell;
      }
    }
  }

  if (best) {
    selectCell(best.id, true);
  }
}

function selectCell(cellId, scrollRow) {
  state.selectedCellId = cellId;
  if (state.activeStage !== '7_overlay') {
    setActiveStage('7_overlay');
  } else {
    renderMainViewport();
  }
  renderDetailCard();

  // Highlight table row
  const rows = els.cellTableBody.querySelectorAll('tr');
  rows.forEach((tr) => {
    const match = Number(tr.dataset.cellId) === cellId;
    tr.classList.toggle('selected', match);
    if (match && scrollRow) {
      tr.scrollIntoView({ block: 'nearest', behavior: 'smooth' });
    }
  });
}

function updateKPIs() {
  const s = state.summary;
  if (!s) return;
  els.kpiTotal.textContent = s.total_cells;
  els.kpiTotalSub.textContent = `${s.elapsed_ms} ms`;
  els.kpiNormal.textContent = s.normal_rbc_count;
  els.kpiNormalPct.textContent = `(${s.normal_rbc_pct}%)`;
  els.kpiAbnormal.textContent = s.abnormal_rbc_count;
  els.kpiAbnormalPct.textContent = `(${s.abnormal_rbc_pct}%)`;
  els.kpiWbc.textContent = s.wbc_count;
  els.kpiWbcPct.textContent = `(${s.wbc_pct}%)`;
  els.kpiPlatelet.textContent = s.platelet_count;
  els.kpiPlateletPct.textContent = `(${s.platelet_pct}%)`;
}

function getFilteredSortedRecords() {
  let list = state.records.slice();
  if (state.filterClass !== 'ALL') {
    list = list.filter((r) => r.class === state.filterClass);
  }
  if (state.searchQuery) {
    const q = state.searchQuery;
    list = list.filter(
      (r) =>
        String(r.id).includes(q) ||
        r.class.toLowerCase().includes(q) ||
        (r.anomaly_reason && r.anomaly_reason.toLowerCase().includes(q))
    );
  }
  const col = state.sortCol;
  const dir = state.sortAsc ? 1 : -1;
  list.sort((a, b) => {
    const va = a[col];
    const vb = b[col];
    if (typeof va === 'number' && typeof vb === 'number') return (va - vb) * dir;
    return String(va || '').localeCompare(String(vb || '')) * dir;
  });
  return list;
}

function renderTable() {
  const rows = getFilteredSortedRecords();
  els.tableCount.textContent = `${rows.length} of ${state.records.length} cells`;

  if (rows.length === 0) {
    els.cellTableBody.innerHTML = '<tr><td colspan="8" style="text-align:center;color:var(--muted);padding:18px;">No cells match the active filter.</td></tr>';
    return;
  }

  const frag = document.createDocumentFragment();
  for (const r of rows) {
    const tr = document.createElement('tr');
    tr.dataset.cellId = r.id;
    if (r.id === state.selectedCellId) tr.classList.add('selected');
    const st = CLASS_STYLE[r.class] || { badge: 'normal', short: r.class };
    tr.innerHTML = `
      <td>#${r.id}</td>
      <td><span class="badge ${st.badge}">${st.short}</span></td>
      <td>${r.anomaly ? '<strong style="color:var(--crimson)">YES</strong>' : 'No'}</td>
      <td class="reason-cell" title="${r.anomaly_reason || ''}">${r.anomaly_reason || '—'}</td>
      <td>${r.area.toFixed(1)}</td>
      <td>${r.circularity.toFixed(3)}</td>
      <td>${r.aspect_ratio.toFixed(2)}</td>
      <td>${r.solidity.toFixed(3)}</td>
    `;
    tr.addEventListener('click', () => selectCell(r.id, false));
    frag.appendChild(tr);
  }
  els.cellTableBody.innerHTML = '';
  els.cellTableBody.appendChild(frag);
}

function renderDetailCard() {
  const cell = state.records.find((r) => r.id === state.selectedCellId);
  if (!cell) {
    els.detailCard.className = 'detail-card empty';
    els.detailCard.innerHTML = 'Click any cell on the detection overlay or select a row above to inspect its crop and morphology features.';
    return;
  }

  els.detailCard.className = 'detail-card';
  const st = CLASS_STYLE[cell.class] || { badge: 'normal', short: cell.class };
  els.detailCard.innerHTML = `
    <canvas id="cropCanvas" width="76" height="76"></canvas>
    <div class="detail-grid">
      <div><span>Cell ID</span><strong>#${cell.id} · ${st.short}</strong></div>
      <div><span>Area / Eq. Ø</span><strong>${cell.area} px² / ${cell.eq_diameter} px</strong></div>
      <div><span>Circularity</span><strong>${cell.circularity}</strong></div>
      <div><span>Aspect / Solidity</span><strong>${cell.aspect_ratio} / ${cell.solidity}</strong></div>
      <div><span>Mean HSV</span><strong>${cell.mean_h}, ${cell.mean_s}, ${cell.mean_v}</strong></div>
      <div><span>Chromatin / Min I</span><strong>${cell.chromatin_count} px / ${cell.min_intensity}</strong></div>
      ${cell.anomaly_reason ? `<div class="detail-reason">Anomaly: ${cell.anomaly_reason}</div>` : ''}
    </div>
  `;

  const cropCanvas = $('cropCanvas');
  if (cropCanvas && state.sourceCanvas.width > 0) {
    const pad = 10;
    const sx = Math.max(0, cell.x - pad);
    const sy = Math.max(0, cell.y - pad);
    const sw = Math.min(state.width - sx, cell.width + pad * 2);
    const sh = Math.min(state.height - sy, cell.height + pad * 2);
    const ctx = cropCanvas.getContext('2d');
    ctx.clearRect(0, 0, 76, 76);
    ctx.drawImage(state.sourceCanvas, sx, sy, sw, sh, 0, 0, 76, 76);
  }
}

// ---------------------------------------------------------------------------
// 3-Panel Morphology Distribution Histograms (Area, Circularity, Aspect Ratio)
// ---------------------------------------------------------------------------

function drawHistogram(canvas, values, opts) {
  const dpr = window.devicePixelRatio || 1;
  const rect = canvas.getBoundingClientRect();
  const cw = Math.max(240, Math.round(rect.width || 300));
  const ch = 145;
  canvas.width = cw * dpr;
  canvas.height = ch * dpr;
  const ctx = canvas.getContext('2d');
  ctx.scale(dpr, dpr);

  ctx.clearRect(0, 0, cw, ch);
  if (!values.length) {
    ctx.fillStyle = '#55675e';
    ctx.font = '12px Manrope, sans-serif';
    ctx.fillText('No cell data', cw / 2 - 32, ch / 2);
    return;
  }

  const padL = 30, padR = 10, padT = 14, padB = 24;
  const plotW = cw - padL - padR;
  const plotH = ch - padT - padB;

  let minV = opts.min !== undefined ? opts.min : Math.min(...values);
  let maxV = opts.max !== undefined ? opts.max : Math.max(...values);
  if (maxV <= minV) maxV = minV + 1;

  const bins = opts.bins || 18;
  const counts = new Int32Array(bins);
  for (const v of values) {
    const clamped = Math.max(minV, Math.min(maxV, v));
    const idx = Math.min(bins - 1, Math.floor(((clamped - minV) / (maxV - minV)) * bins));
    counts[idx]++;
  }
  const maxC = Math.max(1, ...counts);

  // Gridlines
  ctx.strokeStyle = '#dde4dc';
  ctx.lineWidth = 1;
  for (let g = 0; g <= 3; g++) {
    const y = padT + plotH - (g / 3) * plotH;
    ctx.beginPath();
    ctx.moveTo(padL, y);
    ctx.lineTo(cw - padR, y);
    ctx.stroke();
  }

  // Bars
  const barW = plotW / bins;
  ctx.fillStyle = opts.fill;
  ctx.strokeStyle = opts.stroke;
  ctx.lineWidth = 1;
  for (let i = 0; i < bins; i++) {
    const bh = (counts[i] / maxC) * plotH;
    const x = padL + i * barW + 1;
    const y = padT + plotH - bh;
    ctx.fillRect(x, y, Math.max(1, barW - 2), bh);
    if (counts[i] > 0) ctx.strokeRect(x, y, Math.max(1, barW - 2), bh);
  }

  // Cutoff line if provided
  if (opts.cutoff !== undefined && opts.cutoff >= minV && opts.cutoff <= maxV) {
    const cx = padL + ((opts.cutoff - minV) / (maxV - minV)) * plotW;
    ctx.save();
    ctx.strokeStyle = '#dc2626';
    ctx.lineWidth = 1.5;
    ctx.setLineDash([4, 3]);
    ctx.beginPath();
    ctx.moveTo(cx, padT);
    ctx.lineTo(cx, padT + plotH);
    ctx.stroke();
    ctx.fillStyle = '#b91c1c';
    ctx.font = '600 9.5px "DM Mono", monospace';
    ctx.fillText(opts.cutoffLabel || String(opts.cutoff), Math.min(cw - 56, cx + 4), padT + 10);
    ctx.restore();
  }

  // Axis labels
  ctx.fillStyle = '#55675e';
  ctx.font = '500 9.5px "DM Mono", monospace';
  ctx.fillText(String(maxC), 4, padT + 7);
  ctx.fillText('0', 14, padT + plotH);
  ctx.fillText(opts.fmt ? opts.fmt(minV) : String(Math.round(minV)), padL, ch - 6);
  const midLabel = opts.fmt ? opts.fmt((minV + maxV) / 2) : String(Math.round((minV + maxV) / 2));
  ctx.fillText(midLabel, padL + plotW / 2 - 12, ch - 6);
  const maxLabel = opts.fmt ? opts.fmt(maxV) : String(Math.round(maxV));
  ctx.fillText(maxLabel, cw - padR - maxLabel.length * 6, ch - 6);
}

function renderHistograms() {
  const areas = state.records.map((r) => r.area);
  const circs = state.records.map((r) => r.circularity);
  const aspects = state.records.map((r) => Math.min(3.5, r.aspect_ratio));

  drawHistogram(els.histArea, areas, {
    fill: 'rgba(59, 130, 246, 0.72)',
    stroke: '#1d4ed8',
    bins: 18,
    min: 0
  });
  drawHistogram(els.histCirc, circs, {
    fill: 'rgba(16, 185, 129, 0.72)',
    stroke: '#047857',
    bins: 18,
    min: 0,
    max: 1.0,
    cutoff: 0.52,
    cutoffLabel: 'Cutoff 0.52',
    fmt: (v) => v.toFixed(1)
  });
  drawHistogram(els.histAspect, aspects, {
    fill: 'rgba(245, 158, 11, 0.72)',
    stroke: '#b45309',
    bins: 18,
    min: 1.0,
    max: Math.max(2.6, ...aspects),
    cutoff: 1.95,
    cutoffLabel: 'Cutoff 1.95',
    fmt: (v) => v.toFixed(1)
  });
}

// ---------------------------------------------------------------------------
// Exports: cell_results.csv, summary.csv, overlay.png
// ---------------------------------------------------------------------------

function downloadText(filename, text, mime) {
  const blob = new Blob([text], { type: mime });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  URL.revokeObjectURL(url);
}

function csvEscape(v) {
  const s = v === null || v === undefined ? '' : String(v);
  return /[",\n]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s;
}

function exportCellsCSV() {
  if (!state.records.length) return;
  const cols = [
    'id', 'x', 'y', 'width', 'height', 'cx', 'cy', 'area', 'perimeter',
    'circularity', 'aspect_ratio', 'solidity', 'extent', 'eq_diameter',
    'mean_r', 'mean_g', 'mean_b', 'mean_h', 'mean_s', 'mean_v',
    'lab_a', 'lab_b', 'min_intensity', 'chromatin_count',
    'class', 'anomaly', 'anomaly_reason'
  ];
  const lines = [cols.join(',')];
  for (const r of state.records) {
    lines.push(cols.map((c) => csvEscape(r[c])).join(','));
  }
  downloadText('cell_results.csv', lines.join('\n'), 'text/csv;charset=utf-8');
}

function exportSummaryCSV() {
  if (!state.summary) return;
  const s = state.summary;
  const rows = [
    ['cell_type', 'count', 'percentage'],
    ['Normal RBC', s.normal_rbc_count, s.normal_rbc_pct],
    ['Abnormal / Irregular RBC', s.abnormal_rbc_count, s.abnormal_rbc_pct],
    ['WBC', s.wbc_count, s.wbc_pct],
    ['Platelet', s.platelet_count, s.platelet_pct],
    ['Unknown', s.unknown_count, s.unknown_pct],
    ['Total Cells', s.total_cells, 100.0]
  ];
  downloadText('summary.csv', rows.map((r) => r.map(csvEscape).join(',')).join('\n'), 'text/csv;charset=utf-8');
}

function exportOverlayPNG() {
  if (!state.width || !state.height) return;
  const out = document.createElement('canvas');
  out.width = state.width;
  out.height = state.height;
  const ctx = out.getContext('2d');
  ctx.drawImage(state.sourceCanvas, 0, 0);
  drawDetectionOverlay(ctx, state.records, {
    showLabels: state.showLabels,
    showContours: state.showContours,
    visibleClasses: state.visibleClasses,
    selectedCellId: null
  });
  const a = document.createElement('a');
  a.href = out.toDataURL('image/png');
  a.download = 'blood_cell_overlay.png';
  document.body.appendChild(a);
  a.click();
  a.remove();
}

window.addEventListener('DOMContentLoaded', init);
window.addEventListener('resize', () => {
  if (state.records.length) renderHistograms();
});
