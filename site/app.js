(() => {
  "use strict";

  const PAGE_SIZE = 50;
  const encoder = new TextEncoder();

  const state = {
    all: [],
    byId: new Map(),
    childrenById: new Map(),
    filtered: [],
    page: 1,
    selectedId: null,
  };

  const els = {
    q: document.getElementById("q"),
    cat: document.getElementById("f-cat"),
    era: document.getElementById("f-era"),
    lvl: document.getElementById("f-lvl"),
    sort: document.getElementById("f-sort"),
    reset: document.getElementById("btn-reset"),
    count: document.getElementById("result-count"),
    prev: document.getElementById("btn-prev"),
    next: document.getElementById("btn-next"),
    pageInfo: document.getElementById("page-info"),
    tbody: document.getElementById("table-body"),
    detailEmpty: document.getElementById("detail-empty"),
    detailContent: document.getElementById("detail-content"),
    dId: document.getElementById("d-id"),
    dCatDisc: document.getElementById("d-cat-disc"),
    dEraYear: document.getElementById("d-era-year"),
    dLvl: document.getElementById("d-lvl"),
    dConcept: document.getElementById("d-concept"),
    dQuestion: document.getElementById("d-question"),
    dAnswer: document.getElementById("d-answer"),
    dBytesLabel: document.getElementById("d-bytes-label"),
    dBytesFill: document.getElementById("d-bytes-fill"),
    dAuthor: document.getElementById("d-author"),
    dSource: document.getElementById("d-source"),
    dTags: document.getElementById("d-tags"),
    dPrereqCount: document.getElementById("d-prereq-count"),
    dPrereqs: document.getElementById("d-prereqs"),
    dUnlockCount: document.getElementById("d-unlock-count"),
    dUnlocks: document.getElementById("d-unlocks"),
    dDns: document.getElementById("d-dns"),
    btnCopyDig: document.getElementById("btn-copy-dig"),
    mTotal: document.getElementById("m-total"),
    mCats: document.getElementById("m-cats"),
    mEdges: document.getElementById("m-edges"),
    mMaxBytes: document.getElementById("m-maxbytes"),
    mVersion: document.getElementById("m-version"),
    lbSection: document.getElementById("leaderboard-section"),
    lbLink: document.getElementById("leaderboard-link"),
    lbBody: document.getElementById("lb-body"),
  };

  async function fetchFirstOk(paths) {
    for (const p of paths) {
      try {
        const res = await fetch(p);
        if (res.ok) return res;
      } catch (_) {
        // try next path
      }
    }
    throw new Error("Unable to load data from: " + paths.join(", "));
  }

  function utf8Bytes(str) {
    return encoder.encode(str || "").length;
  }

  function populateSelect(selectEl, values) {
    for (const v of values) {
      const opt = document.createElement("option");
      opt.value = v;
      opt.textContent = v;
      selectEl.appendChild(opt);
    }
  }

  function applyFilters() {
    const query = els.q.value.trim().toLowerCase();
    const cat = els.cat.value;
    const era = els.era.value;
    const lvl = els.lvl.value ? Number(els.lvl.value) : null;
    const sortMode = els.sort.value;

    const out = state.all.filter((r) => {
      if (cat && r.category !== cat) return false;
      if (era && r.era !== era) return false;
      if (lvl !== null && r.level !== lvl) return false;
      if (query && !r._search.includes(query)) return false;
      return true;
    });

    out.sort((a, b) => {
      if (sortMode === "year_desc") return (b.year - a.year) || a.id.localeCompare(b.id);
      if (sortMode === "bytes_desc") return (b._bytes - a._bytes) || a.id.localeCompare(b.id);
      if (sortMode === "prereqs_desc") return (b.prerequisites.length - a.prerequisites.length) || a.id.localeCompare(b.id);
      if (sortMode === "id_asc") return a.id.localeCompare(b.id);
      return (a.year - b.year) || a.id.localeCompare(b.id);
    });

    state.filtered = out;
    state.page = 1;
    renderTable();
  }

  function renderTable() {
    const total = state.filtered.length;
    const totalPages = Math.max(1, Math.ceil(total / PAGE_SIZE));
    if (state.page > totalPages) state.page = totalPages;

    const start = (state.page - 1) * PAGE_SIZE;
    const slice = state.filtered.slice(start, start + PAGE_SIZE);

    els.count.textContent = `${total} / ${state.all.length} concepts`;
    els.pageInfo.textContent = `${state.page} / ${totalPages}`;
    els.prev.disabled = state.page <= 1;
    els.next.disabled = state.page >= totalPages;

    const frag = document.createDocumentFragment();
    for (const r of slice) {
      const tr = document.createElement("tr");
      tr.dataset.id = r.id;
      tr.tabIndex = 0;
      if (r.id === state.selectedId) {
        tr.setAttribute("aria-selected", "true");
      }

      const th = document.createElement("th");
      th.scope = "row";
      th.textContent = r.id;

      const tdYear = document.createElement("td");
      tdYear.className = "col-mono";
      tdYear.textContent = r.year_display;

      const tdConcept = document.createElement("td");
      tdConcept.textContent = r.concept;

      const tdCat = document.createElement("td");
      tdCat.className = "col-mono";
      tdCat.textContent = r.category;

      const tdLvl = document.createElement("td");
      tdLvl.className = "col-mono";
      tdLvl.textContent = `L${r.level}`;

      const tdBytes = document.createElement("td");
      tdBytes.className = "col-mono";
      tdBytes.textContent = `${r._bytes}B`;

      tr.append(th, tdYear, tdConcept, tdCat, tdLvl, tdBytes);
      tr.addEventListener("click", () => selectRecord(r.id));
      tr.addEventListener("keydown", (ev) => {
        if (ev.key === "Enter" || ev.key === " ") {
          ev.preventDefault();
          selectRecord(r.id);
        }
      });
      frag.appendChild(tr);
    }

    els.tbody.replaceChildren(frag);
  }

  function renderChipList(container, ids) {
    container.replaceChildren();
    if (!ids || ids.length === 0) {
      const span = document.createElement("span");
      span.className = "chip-muted";
      span.textContent = "None";
      container.appendChild(span);
      return;
    }
    const frag = document.createDocumentFragment();
    for (const id of ids) {
      const target = state.byId.get(id);
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "chip";
      btn.textContent = target ? `${id} · ${target.concept}` : id;
      btn.addEventListener("click", () => selectRecord(id, true));
      frag.appendChild(btn);
    }
    container.appendChild(frag);
  }

  function buildDnsPreview(r) {
    const origin = "qa.small-worlds.example";
    const meta = `id=${r.id};y=${r.year};era=${r.era};cat=${r.category};disc=${r.discipline};lvl=${r.level}`;
    const lines = [
      `${r.slug} IN TXT "${r.answer}"`,
      `_q.${r.slug} IN TXT "${r.question}"`,
      `_meta.${r.slug} IN TXT "${meta}"`,
    ];
    if (r.prerequisites.length > 0) {
      const prereqSlugs = r.prerequisites
        .map((pid) => (state.byId.get(pid) ? state.byId.get(pid).slug : pid))
        .join(",");
      lines.push(`_prereq.${r.slug} IN TXT "${prereqSlugs}"`);
    }
    lines.push(`${r.id.toLowerCase()} IN CNAME ${r.slug}`);
    lines.push("");
    lines.push(`# Local CoreDNS query (make dns-serve)`);
    lines.push(`dig +short TXT ${r.slug}.${origin} @127.0.0.1 -p 1053`);
    return lines.join("\n");
  }

  function selectRecord(id, updateHash = false) {
    const r = state.byId.get(id);
    if (!r) return;
    state.selectedId = id;
    if (updateHash) {
      history.replaceState(null, "", `#${encodeURIComponent(id)}`);
    }

    els.detailEmpty.hidden = true;
    els.detailContent.hidden = false;

    els.dId.textContent = r.id;
    els.dCatDisc.textContent = `${r.category}/${r.discipline}`;
    els.dEraYear.textContent = `${r.era} (${r.year_display})`;
    els.dLvl.textContent = `L${r.level}`;
    els.dConcept.textContent = r.concept;
    els.dQuestion.textContent = r.question;
    els.dAnswer.textContent = r.answer;

    const overhead = r._bytes - r.answer.length;
    const headroom = 255 - r._bytes;
    els.dBytesLabel.textContent = `${r._bytes} / 255 B (UTF-8 +${overhead} B, headroom ${headroom} B)`;
    els.dBytesFill.style.width = `${Math.min(100, (r._bytes / 255) * 100).toFixed(1)}%`;

    els.dAuthor.textContent = r.author || "None";
    els.dSource.textContent = r.source_work || "None";
    els.dTags.textContent = (r.tags || []).join(", ") || "None";

    const unlocks = state.childrenById.get(r.id) || [];
    els.dPrereqCount.textContent = String(r.prerequisites.length);
    els.dUnlockCount.textContent = String(unlocks.length);
    renderChipList(els.dPrereqs, r.prerequisites);
    renderChipList(els.dUnlocks, unlocks);

    els.dDns.textContent = buildDnsPreview(r);

    for (const tr of els.tbody.querySelectorAll("tr")) {
      if (tr.dataset.id === id) {
        tr.setAttribute("aria-selected", "true");
      } else {
        tr.removeAttribute("aria-selected");
      }
    }
  }

  function renderLeaderboard(history) {
    const benchmarks = history && history.model_benchmarks ? history.model_benchmarks : {};
    const entries = Object.entries(benchmarks);
    if (entries.length === 0) return;

    els.lbSection.hidden = false;
    els.lbLink.hidden = false;
    const frag = document.createDocumentFragment();
    const pct = (v) => (typeof v === "number" ? `${(v * 100).toFixed(1)}%` : "-");
    const num = (v) => (typeof v === "number" ? v.toFixed(3) : "-");

    for (const [modelName, info] of entries) {
      const res = info.results || {};
      const tr = document.createElement("tr");
      const cells = [
        modelName,
        info.dataset_version || "-",
        pct(res.dag_prerequisite_mcq && res.dag_prerequisite_mcq.accuracy),
        pct(res.temporal_ordering && res.temporal_ordering.exact_match),
        pct(res.multihop_chain && res.multihop_chain.concept_hit_rate),
        pct(res.atomic_qa_255b && res.atomic_qa_255b.dns_255b_compliance),
        num(res.atomic_qa_255b && res.atomic_qa_255b.rouge_l),
      ];
      cells.forEach((val, idx) => {
        const cell = document.createElement(idx === 0 ? "th" : "td");
        if (idx === 0) cell.scope = "row";
        else cell.className = "col-mono";
        cell.textContent = val;
        tr.appendChild(cell);
      });
      frag.appendChild(tr);
    }
    els.lbBody.replaceChildren(frag);
  }

  async function init() {
    try {
      const [dataRes, metaRes] = await Promise.all([
        fetchFirstOk(["./data/full/all_definitions.jsonl", "../data/full/all_definitions.jsonl"]),
        fetchFirstOk(["./metadata.json", "../metadata.json"]),
      ]);

      const rawText = await dataRes.text();
      const meta = await metaRes.json();

      const records = rawText
        .split("\n")
        .filter((line) => line.trim().length > 0)
        .map((line) => {
          const r = JSON.parse(line);
          r._bytes = utf8Bytes(r.answer);
          r._search = [
            r.id,
            r.slug,
            r.concept,
            r.question,
            r.answer,
            r.author || "",
            r.source_work || "",
            r.discipline,
            ...(r.tags || []),
          ]
            .join(" ")
            .toLowerCase();
          return r;
        });

      state.all = records;
      let maxBytes = 0;
      const cats = new Set();
      const eras = [];
      const eraSet = new Set();

      for (const r of records) {
        state.byId.set(r.id, r);
        cats.add(r.category);
        if (!eraSet.has(r.era)) {
          eraSet.add(r.era);
          eras.push(r.era);
        }
        if (r._bytes > maxBytes) maxBytes = r._bytes;
        for (const pid of r.prerequisites || []) {
          if (!state.childrenById.has(pid)) state.childrenById.set(pid, []);
          state.childrenById.get(pid).push(r.id);
        }
      }

      els.mTotal.textContent = String(records.length);
      els.mCats.textContent = String(cats.size);
      els.mEdges.textContent = String((meta.graph && meta.graph.total_prerequisite_links) || 0);
      els.mMaxBytes.textContent = `${maxBytes} / 255 B`;
      els.mVersion.textContent = `v${meta.version || "1.0.0"}`;

      populateSelect(els.cat, Array.from(cats).sort());
      populateSelect(els.era, eras);

      applyFilters();

      const hashId = decodeURIComponent((location.hash || "").replace(/^#/, ""));
      if (hashId && state.byId.has(hashId)) {
        selectRecord(hashId);
      } else if (records.length > 0) {
        selectRecord(records[0].id);
      }

      try {
        const histRes = await fetchFirstOk(["./data/metrics_history.json", "../data/metrics_history.json"]);
        renderLeaderboard(await histRes.json());
      } catch (_) {
        // optional
      }
    } catch (err) {
      els.count.textContent = `Error loading dataset: ${err.message}`;
    }
  }

  let searchTimer = null;
  els.q.addEventListener("input", () => {
    clearTimeout(searchTimer);
    searchTimer = setTimeout(applyFilters, 120);
  });
  els.cat.addEventListener("change", applyFilters);
  els.era.addEventListener("change", applyFilters);
  els.lvl.addEventListener("change", applyFilters);
  els.sort.addEventListener("change", applyFilters);
  els.reset.addEventListener("click", () => {
    els.q.value = "";
    els.cat.value = "";
    els.era.value = "";
    els.lvl.value = "";
    els.sort.value = "year_asc";
    applyFilters();
  });

  els.prev.addEventListener("click", () => {
    if (state.page > 1) {
      state.page -= 1;
      renderTable();
    }
  });
  els.next.addEventListener("click", () => {
    const totalPages = Math.max(1, Math.ceil(state.filtered.length / PAGE_SIZE));
    if (state.page < totalPages) {
      state.page += 1;
      renderTable();
    }
  });

  els.btnCopyDig.addEventListener("click", async () => {
    const r = state.byId.get(state.selectedId);
    if (!r) return;
    const cmd = `dig +short TXT ${r.slug}.qa.small-worlds.example @127.0.0.1 -p 1053`;
    try {
      await navigator.clipboard.writeText(cmd);
      els.btnCopyDig.textContent = "Copied";
      setTimeout(() => {
        els.btnCopyDig.textContent = "Copy dig";
      }, 1500);
    } catch (_) {
      els.btnCopyDig.textContent = "Copy failed";
    }
  });

  init();
})();
