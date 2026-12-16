(function () {
  const QUANT_BPP = {
    fp16: { label: "FP16 / BF16 (16-bit)", bytes: 2.0 },
    fp8: { label: "FP8 / INT8 (8-bit)", bytes: 1.0 },
    q6_k: { label: "GGUF Q6_K (~6.6-bit)", bytes: 0.82 },
    q5_k_m: { label: "GGUF Q5_K_M (~5.7-bit)", bytes: 0.71 },
    q4_k_m: { label: "GGUF Q4_K_M / AWQ (4-bit)", bytes: 0.56 },
    q3_k_m: { label: "GGUF Q3_K_M (~3.9-bit)", bytes: 0.49 },
    q2_k: { label: "GGUF Q2_K (~2.7-bit)", bytes: 0.34 }
  };

  const KV_BYTES = {
    fp16: { label: "FP16 (Default)", bytes: 2.0 },
    fp8: { label: "FP8 / Q8_0 (50% smaller)", bytes: 1.0 },
    q4: { label: "Q4_0 (75% smaller)", bytes: 0.5 }
  };

  function calcVram(model, quantKey, ctx, batch, kvKey) {
    const q = QUANT_BPP[quantKey] || QUANT_BPP.q4_k_m;
    const kv = KV_BYTES[kvKey] || KV_BYTES.fp16;

    // 1. Model weights in GB (decimal GB -> GiB factor ~0.931, using 1e9/1024^3)
    const weightsGb = (model.params_b * 1e9 * q.bytes) / (1024 ** 3);

    // 2. KV cache: 2 (K & V) * layers * kv_heads * head_dim * ctx * batch * kv_bytes
    const kvBytes = 2 * model.layers * model.kv_heads * model.head_dim * ctx * batch * kv.bytes;
    const kvGb = kvBytes / (1024 ** 3);

    // 3. CUDA context + activation scratchpad overhead
    const overheadGb = Math.max(0.6, weightsGb * 0.06 + 0.35 * batch);

    const totalGb = weightsGb + kvGb + overheadGb;

    // Active weight bytes read per generated token (accounts for MoE sparsity!)
    const activeBytesGb = (model.active_params_b * 1e9 * q.bytes) / (1024 ** 3);

    return {
      weightsGb,
      kvGb,
      overheadGb,
      totalGb,
      activeBytesGb
    };
  }

  function estimateTokPerSec(gpu, activeBytesGb, numGpus) {
    // Memory-bandwidth bound approximation at batch=1 (~70% effective bandwidth utilization)
    const effBw = gpu.bandwidth_gbs * numGpus * 0.70;
    const raw = effBw / Math.max(activeBytesGb, 0.2);
    return Math.min(raw, 450);
  }

  function initCalculator() {
    const root = document.getElementById("vram-calc-app");
    if (!root || !window.VRAM_DATA) return;

    const { models, gpus, defaultModelSlug, defaultGpuSlug, affiliateUrl, basePath = "" } = window.VRAM_DATA;
    const modelSel = document.getElementById("sel-model");
    const quantSel = document.getElementById("sel-quant");
    const ctxSel = document.getElementById("sel-ctx");
    const batchSel = document.getElementById("sel-batch");
    const kvSel = document.getElementById("sel-kv");

    // Populate model selector if empty
    if (modelSel && modelSel.options.length === 0) {
      models.forEach((m) => {
        const opt = document.createElement("option");
        opt.value = m.slug;
        opt.textContent = `${m.name} (${m.params_b}B${m.moe ? ", MoE" : ""})`;
        modelSel.appendChild(opt);
      });
    }

    // Apply URL params or page defaults
    const params = new URLSearchParams(window.location.search);
    if (modelSel) modelSel.value = params.get("model") || defaultModelSlug || models[0].slug;
    if (quantSel && params.get("quant")) quantSel.value = params.get("quant");
    if (ctxSel && params.get("ctx")) ctxSel.value = params.get("ctx");
    if (batchSel && params.get("batch")) batchSel.value = params.get("batch");
    if (kvSel && params.get("kv")) kvSel.value = params.get("kv");

    function render() {
      const m = models.find((x) => x.slug === modelSel.value) || models[0];
      const qKey = quantSel.value;
      const ctx = parseInt(ctxSel.value, 10) || 8192;
      const batch = parseInt(batchSel.value, 10) || 1;
      const kvKey = kvSel.value;

      const r = calcVram(m, qKey, ctx, batch, kvKey);

      document.getElementById("out-total").textContent = `${r.totalGb.toFixed(2)} GB`;
      document.getElementById("out-weights").textContent = `${r.weightsGb.toFixed(2)} GB`;
      document.getElementById("out-kv").textContent = `${r.kvGb.toFixed(2)} GB`;
      document.getElementById("out-overhead").textContent = `${r.overheadGb.toFixed(2)} GB`;

      const pW = (r.weightsGb / r.totalGb) * 100;
      const pKv = (r.kvGb / r.totalGb) * 100;
      const pOh = 100 - pW - pKv;
      document.getElementById("bar-w").style.width = `${pW.toFixed(1)}%`;
      document.getElementById("bar-kv").style.width = `${pKv.toFixed(1)}%`;
      document.getElementById("bar-oh").style.width = `${pOh.toFixed(1)}%`;

      // Update GPU compatibility table
      const tbody = document.getElementById("gpu-fit-body");
      const hoursPerDayEl = document.getElementById("inp-hours");
      const hoursPerDay = hoursPerDayEl ? Math.max(0.5, parseFloat(hoursPerDayEl.value) || 2) : 2;
      if (tbody) {
        tbody.innerHTML = "";
        gpus.forEach((g) => {
          const cardsNeeded = Math.ceil(r.totalGb / g.vram_gb);
          const fitsSingle = r.totalGb <= g.vram_gb;
          const tight = fitsSingle && r.totalGb > g.vram_gb * 0.9;
          const estTps = estimateTokPerSec(g, r.activeBytesGb, cardsNeeded);
          const hourlyCost = g.cloud_hourly_usd ? g.cloud_hourly_usd * cardsNeeded : null;
          const hourly = hourlyCost ? `$${hourlyCost.toFixed(2)}/hr` : "Local Only";

          let breakeven = "—";
          if (hourlyCost && g.buy_price_usd) {
            const totalBuy = g.buy_price_usd * cardsNeeded;
            const days = totalBuy / (hourlyCost * hoursPerDay);
            const months = days / 30;
            breakeven = months >= 12 ? `${(months / 12).toFixed(1)} yrs` : `${months.toFixed(1)} mo`;
          } else if (hourlyCost) {
            const moCost = hourlyCost * hoursPerDay * 30;
            breakeven = `$${moCost.toFixed(0)}/mo cloud`;
          } else if (g.buy_price_usd) {
            breakeven = `$${(g.buy_price_usd * cardsNeeded).toLocaleString()} buy`;
          }

          let badge = `<span class="badge ok">Fits 1x</span>`;
          if (tight) badge = `<span class="badge warn">Tight 1x</span>`;
          else if (!fitsSingle) badge = `<span class="badge bad">Needs ${cardsNeeded}x</span>`;

          const highlight = defaultGpuSlug && g.slug === defaultGpuSlug ? ' style="background:rgba(79,140,255,0.12)"' : "";
          const cta = g.cloud_hourly_usd && affiliateUrl
            ? `<a href="${affiliateUrl}" target="_blank" rel="noopener sponsored">Rent &rarr;</a>`
            : `<a href="${basePath}/gpus/${g.slug}/">Details</a>`;

          const tr = document.createElement("tr");
          tr.innerHTML = `
            <td${highlight}><a href="${basePath}/gpus/${g.slug}/"><strong>${g.name}</strong></a></td>
            <td${highlight}>${g.vram_gb} GB</td>
            <td${highlight}>${badge}</td>
            <td${highlight}>~${estTps.toFixed(0)} tok/s</td>
            <td${highlight}>${hourly}</td>
            <td${highlight}>${breakeven}</td>
            <td${highlight}>${cta}</td>
          `;
          tbody.appendChild(tr);
        });
      }

      // Update share button state
      const shareBtn = document.getElementById("btn-share");
      if (shareBtn) {
        shareBtn.onclick = () => {
          const url = new URL(window.location.href);
          url.searchParams.set("model", m.slug);
          url.searchParams.set("quant", qKey);
          url.searchParams.set("ctx", String(ctx));
          url.searchParams.set("batch", String(batch));
          url.searchParams.set("kv", kvKey);
          navigator.clipboard.writeText(url.toString()).then(() => {
            shareBtn.textContent = "Link Copied!";
            setTimeout(() => (shareBtn.textContent = "Copy Share Link"), 1800);
          });
        };
      }
    }

    const hoursEl = document.getElementById("inp-hours");
    [modelSel, quantSel, ctxSel, batchSel, kvSel, hoursEl].forEach((el) => {
      if (el) el.addEventListener("change", render);
      if (el && el.tagName === "INPUT") el.addEventListener("input", render);
    });
    render();
  }

  function initDirectoryFilter() {
    const inp = document.getElementById("dir-search");
    if (!inp) return;
    inp.addEventListener("input", () => {
      const q = inp.value.trim().toLowerCase();
      document.querySelectorAll(".tile").forEach((tile) => {
        const text = tile.textContent.toLowerCase();
        tile.style.display = !q || text.includes(q) ? "" : "none";
      });
    });
  }

  function initFeedbackDialog() {
    const btn = document.getElementById("btn-feedback");
    const dlg = document.getElementById("feedback-dialog");
    const form = document.getElementById("feedback-form");
    if (!btn || !dlg || !form) return;

    btn.addEventListener("click", () => dlg.showModal());
    const closeBtn = document.getElementById("feedback-close");
    if (closeBtn) closeBtn.addEventListener("click", () => dlg.close());

    form.addEventListener("submit", (e) => {
      e.preventDefault();
      const title = encodeURIComponent(document.getElementById("fb-title").value.trim() || "Model Request / Bug");
      const body = encodeURIComponent(
        (document.getElementById("fb-body").value.trim() || "") +
        `\n\nPage: ${window.location.href}`
      );
      const repo = (window.VRAM_DATA && window.VRAM_DATA.githubRepo) || "OdeenChang/vram-calc-pseo";
      window.open(`https://github.com/${repo}/issues/new?title=${title}&body=${body}`, "_blank", "noopener");
      dlg.close();
    });
  }

  document.addEventListener("DOMContentLoaded", () => {
    initCalculator();
    initDirectoryFilter();
    initFeedbackDialog();
  });
})();
