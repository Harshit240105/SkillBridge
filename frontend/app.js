const POLL_INTERVAL_MS = 2000;
const GAUGE_CIRCUMFERENCE = 2 * Math.PI * 52; // 326.7256

const form = document.getElementById("analyze-form");
const usernameInput = document.getElementById("github-username");
const jdTextarea = document.getElementById("job-description");
const forceRefreshCheckbox = document.getElementById("force-refresh");
const analyzeBtn = document.getElementById("analyze-btn");
const sampleJdBtn = document.getElementById("sample-jd-btn");

const errorBanner = document.getElementById("error-banner");
const errorMessage = document.getElementById("error-message");

const loadingSection = document.getElementById("loading-section");
const statusText = document.getElementById("status-text");
const jobIdLabel = document.getElementById("job-id-label");
const elapsedLabel = document.getElementById("elapsed-label");

const resultsSection = document.getElementById("results-section");
const gaugeProgress = document.getElementById("gauge-progress");
const readinessScoreValue = document.getElementById("readiness-score-value");
const resultUsername = document.getElementById("result-username");
const verifiedCountEl = document.getElementById("verified-count");
const partialCountEl = document.getElementById("partial-count");
const missingCountEl = document.getElementById("missing-count");

const filterButtons = document.querySelectorAll("#filter-buttons .filter-pill");
const filterCountAll = document.getElementById("filter-count-all");
const filterCountVerified = document.getElementById("filter-count-verified");
const filterCountPartial = document.getElementById("filter-count-partial");
const filterCountMissing = document.getElementById("filter-count-missing");
const visibleCountLabel = document.getElementById("visible-count-label");
const skillsGrid = document.getElementById("skills-grid");
const exportBtn = document.getElementById("export-btn");

let currentReport = null;
let activeFilter = "ALL";
let pollTimeoutId = null;
let elapsedIntervalId = null;
let scanStartTime = 0;

const SAMPLE_JD = `Senior Backend Engineer (Python / FastAPI)
Requirements:
- Strong production experience with Python 3.11+ and FastAPI for building async REST APIs.
- Experience with Pydantic v2 schema validation and SQLite or PostgreSQL persistence.
- Hands-on experience building RAG pipelines with vector databases (e.g. ChromaDB, Pinecone) and LLM APIs.
- Familiarity with Docker containerization and GitHub Actions CI/CD workflows.
- Understanding of clean modular architecture, unit testing with pytest, and REST API error handling.`;

const STATUS_MESSAGES = [
  "Fetching top 6 recent public repositories from GitHub...",
  "Parsing source files with Tree-sitter AST & extracting manifests...",
  "Extracting atomic competencies from Job Description...",
  "Indexing code chunks and running RAG + LLM-as-a-Judge evaluation...",
];

function escapeHtml(text) {
  return String(text ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function stopPolling() {
  if (pollTimeoutId !== null) {
    clearTimeout(pollTimeoutId);
    pollTimeoutId = null;
  }
  if (elapsedIntervalId !== null) {
    clearInterval(elapsedIntervalId);
    elapsedIntervalId = null;
  }
}

function setLoadingState(isLoading, jobId = null) {
  analyzeBtn.disabled = isLoading;
  if (isLoading) {
    errorBanner.classList.add("hidden");
    resultsSection.classList.add("hidden");
    loadingSection.classList.remove("hidden");
    jobIdLabel.textContent = jobId ? `Job: ${jobId.slice(0, 8)}...` : "Job: starting...";
    scanStartTime = Date.now();
    elapsedLabel.textContent = "0s elapsed";
    statusText.textContent = STATUS_MESSAGES[0];

    elapsedIntervalId = setInterval(() => {
      const secs = Math.floor((Date.now() - scanStartTime) / 1000);
      elapsedLabel.textContent = `${secs}s elapsed`;
      const msgIdx = Math.min(Math.floor(secs / 4), STATUS_MESSAGES.length - 1);
      statusText.textContent = STATUS_MESSAGES[msgIdx];
    }, 1000);
  } else {
    loadingSection.classList.add("hidden");
    stopPolling();
  }
}

function showError(msg) {
  setLoadingState(false);
  errorMessage.textContent = msg;
  errorBanner.classList.remove("hidden");
}

function formatCategoryBadge(category, priorityWeight) {
  const styles = {
    must_have: {
      label: "Must Have",
      cls: "border-indigo-500/40 bg-indigo-500/15 text-indigo-200",
    },
    architecture_pattern: {
      label: "Architecture",
      cls: "border-cyan-500/40 bg-cyan-500/15 text-cyan-200",
    },
    nice_to_have: {
      label: "Nice to Have",
      cls: "border-slate-600/60 bg-slate-800/80 text-slate-300",
    },
  };
  const cfg = styles[category] || {
    label: category,
    cls: "border-slate-600/60 bg-slate-800/80 text-slate-300",
  };
  return `<span class="inline-flex items-center gap-1.5 rounded-md border px-2 py-0.5 text-[11px] font-medium ${cfg.cls}">
    ${escapeHtml(cfg.label)} <span class="font-mono opacity-80">${Number(priorityWeight).toFixed(1)}x</span>
  </span>`;
}

function formatStatusBadge(status, score) {
  const styles = {
    Verified: "border-emerald-500/40 bg-emerald-500/15 text-emerald-300",
    Partial: "border-amber-500/40 bg-amber-500/15 text-amber-300",
    Missing: "border-rose-500/40 bg-rose-500/15 text-rose-300",
  };
  const cls = styles[status] || styles.Missing;
  return `<span class="inline-flex items-center gap-1.5 rounded-full border px-2.5 py-0.5 text-xs font-semibold ${cls}">
    ${escapeHtml(status)} <span class="font-mono opacity-85">(${Number(score).toFixed(1)})</span>
  </span>`;
}

function extractLineCitation(url) {
  if (!url) return "";
  const match = url.match(/#(L\d+(?:-L\d+)?)$/);
  return match ? ` (${match[1]})` : "";
}

function updateGauge(score) {
  const clamped = Math.max(0, Math.min(100, Number(score) || 0));
  const offset = GAUGE_CIRCUMFERENCE * (1 - clamped / 100);
  gaugeProgress.style.strokeDasharray = `${GAUGE_CIRCUMFERENCE}`;
  gaugeProgress.style.strokeDashoffset = `${offset}`;

  gaugeProgress.classList.remove("text-emerald-400", "text-amber-400", "text-rose-400", "text-indigo-400");
  if (clamped >= 75) {
    gaugeProgress.classList.add("text-emerald-400");
  } else if (clamped >= 45) {
    gaugeProgress.classList.add("text-amber-400");
  } else {
    gaugeProgress.classList.add("text-rose-400");
  }

  readinessScoreValue.textContent = `${clamped.toFixed(1)}%`;
}

function renderSkillCards() {
  if (!currentReport) return;

  const items = currentReport.results || [];
  const filtered =
    activeFilter === "ALL"
      ? items
      : items.filter((item) => item.status === activeFilter);

  visibleCountLabel.textContent = `Showing ${filtered.length} of ${items.length} skills`;

  if (filtered.length === 0) {
    skillsGrid.innerHTML = `
      <div class="rounded-2xl border border-slate-800 bg-slate-900/60 p-8 text-center text-sm text-slate-400">
        No skills match the <span class="font-semibold text-slate-200">${escapeHtml(activeFilter)}</span> filter.
      </div>
    `;
    return;
  }

  skillsGrid.innerHTML = filtered
    .map((item) => {
      const citation = extractLineCitation(item.evidence_url);
      const hasSnippet = Boolean(item.code_snippet && item.code_snippet.trim());
      const hasUrl = Boolean(item.evidence_url && item.evidence_url.trim());
      const hasTask = Boolean(item.remediation_task && item.remediation_task.trim());

      return `
        <article class="rounded-2xl border border-slate-800/90 bg-slate-900/75 p-5 shadow-lg transition hover:border-slate-700">
          <div class="flex flex-col gap-3 sm:flex-row sm:items-start sm:justify-between">
            <div class="space-y-1.5">
              <div class="flex flex-wrap items-center gap-2">
                <h3 class="text-base font-semibold text-white">${escapeHtml(item.skill)}</h3>
                ${formatCategoryBadge(item.category, item.priority_weight)}
              </div>
              <p class="text-sm leading-relaxed text-slate-300">${escapeHtml(item.explanation)}</p>
            </div>

            <div class="flex shrink-0 flex-wrap items-center gap-2 sm:flex-col sm:items-end">
              ${formatStatusBadge(item.status, item.score)}
              ${
                hasUrl
                  ? `<a
                      href="${escapeHtml(item.evidence_url)}"
                      target="_blank"
                      rel="noopener noreferrer"
                      class="inline-flex items-center gap-1.5 rounded-lg border border-indigo-500/30 bg-indigo-500/10 px-2.5 py-1 text-xs font-medium text-indigo-300 transition hover:border-indigo-400/60 hover:bg-indigo-500/20 hover:text-indigo-200"
                    >
                      <svg class="h-3.5 w-3.5" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
                        <path stroke-linecap="round" stroke-linejoin="round" d="M14 3h7v7m0-7L10 14M5 5H3v16h16v-2" />
                      </svg>
                      <span>View on GitHub${escapeHtml(citation)}</span>
                    </a>`
                  : ""
              }
            </div>
          </div>

          ${
            hasSnippet
              ? `<details class="code-snippet-box mt-4 rounded-xl border border-slate-800 bg-slate-950/60 p-3">
                  <summary class="flex cursor-pointer items-center gap-2 text-xs font-medium text-slate-300 select-none hover:text-white">
                    <svg class="chevron-icon h-3.5 w-3.5 text-slate-400" viewBox="0 0 20 20" fill="currentColor">
                      <path fill-rule="evenodd" d="M7.293 14.707a1 1 0 010-1.414L10.586 10 7.293 6.707a1 1 0 011.414-1.414l4 4a1 1 0 010 1.414l-4 4a1 1 0 01-1.414 0z" clip-rule="evenodd" />
                    </svg>
                    <span>Expand Evidence Code Snippet</span>
                  </summary>
                  <div class="mt-3">
                    <pre><code>${escapeHtml(item.code_snippet)}</code></pre>
                  </div>
                </details>`
              : ""
          }

          ${
            hasTask
              ? `<div class="mt-4 rounded-xl border border-amber-500/30 bg-amber-500/10 p-3.5">
                  <div class="flex items-start gap-2.5">
                    <svg class="mt-0.5 h-4 w-4 shrink-0 text-amber-400" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
                      <path stroke-linecap="round" stroke-linejoin="round" d="M13 10V3L4 14h7v7l9-11h-7z" />
                    </svg>
                    <div>
                      <p class="text-xs font-semibold uppercase tracking-wider text-amber-300">Recommended Repo Task</p>
                      <p class="mt-1 text-sm text-amber-100/90">${escapeHtml(item.remediation_task)}</p>
                    </div>
                  </div>
                </div>`
              : ""
          }
        </article>
      `;
    })
    .join("");

  if (window.hljs) {
    skillsGrid.querySelectorAll("pre code").forEach((block) => {
      window.hljs.highlightElement(block);
    });
  }
}

function renderDashboard(report) {
  currentReport = report;
  setLoadingState(false);
  errorBanner.classList.add("hidden");
  resultsSection.classList.remove("hidden");

  resultUsername.textContent = `@${report.github_username}`;
  verifiedCountEl.textContent = String(report.verified_count ?? 0);
  partialCountEl.textContent = String(report.partial_count ?? 0);
  missingCountEl.textContent = String(report.missing_count ?? 0);

  const total = (report.results || []).length;
  filterCountAll.textContent = String(total);
  filterCountVerified.textContent = String(report.verified_count ?? 0);
  filterCountPartial.textContent = String(report.partial_count ?? 0);
  filterCountMissing.textContent = String(report.missing_count ?? 0);

  // Reset gauge briefly before animating to target score
  gaugeProgress.style.strokeDashoffset = `${GAUGE_CIRCUMFERENCE}`;
  requestAnimationFrame(() => updateGauge(report.readiness_score));

  renderSkillCards();
}

async function pollJobStatus(jobId) {
  try {
    const res = await fetch(`/api/status/${encodeURIComponent(jobId)}`);
    if (!res.ok) {
      const errBody = await res.json().catch(() => ({}));
      throw new Error(errBody.detail || `Status check failed (${res.status})`);
    }

    const data = await res.json();
    if (data.status === "completed") {
      renderDashboard(data);
      return;
    }
    if (data.status === "failed") {
      showError(data.error || "Analysis failed during background processing.");
      return;
    }

    pollTimeoutId = setTimeout(() => pollJobStatus(jobId), POLL_INTERVAL_MS);
  } catch (err) {
    showError(err.message || "Lost connection while polling job status.");
  }
}

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  stopPolling();

  const github_username = usernameInput.value.trim();
  const job_description = jdTextarea.value.trim();
  const force_refresh = forceRefreshCheckbox.checked;

  if (!github_username || !job_description) {
    showError("Please enter both a GitHub username and a job description.");
    return;
  }

  setLoadingState(true);

  try {
    const res = await fetch("/api/analyze", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        github_username,
        job_description,
        force_refresh,
      }),
    });

    if (!res.ok) {
      const errBody = await res.json().catch(() => ({}));
      throw new Error(errBody.detail || `Request failed (${res.status})`);
    }

    const data = await res.json();
    if (data.status === "completed") {
      renderDashboard(data);
      return;
    }
    if (data.status === "failed") {
      showError(data.error || "Analysis job failed.");
      return;
    }

    jobIdLabel.textContent = `Job: ${data.job_id.slice(0, 8)}...`;
    pollTimeoutId = setTimeout(() => pollJobStatus(data.job_id), POLL_INTERVAL_MS);
  } catch (err) {
    showError(err.message || "Failed to start readiness analysis.");
  }
});

filterButtons.forEach((btn) => {
  btn.addEventListener("click", () => {
    activeFilter = btn.dataset.filter || "ALL";
    filterButtons.forEach((el) => el.classList.remove("active-pill"));
    btn.classList.add("active-pill");
    renderSkillCards();
  });
});

exportBtn.addEventListener("click", () => {
  if (!currentReport) return;
  const blob = new Blob([JSON.stringify(currentReport, null, 2)], {
    type: "application/json",
  });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = `skillbridge-${currentReport.github_username}-report.json`;
  document.body.appendChild(link);
  link.click();
  document.body.removeChild(link);
  URL.revokeObjectURL(url);
});

sampleJdBtn.addEventListener("click", () => {
  jdTextarea.value = SAMPLE_JD;
  jdTextarea.focus();
});
