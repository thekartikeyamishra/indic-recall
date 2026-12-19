const $ = (id) => document.getElementById(id);
const samples = ["chhatravritti ke liye aavedan", "பயிர் காப்பீடு", "ration card mobile number", "EX/AGRI/2026/017"];
let key = "";

async function call(method, path, body) {
  const headers = { "Content-Type": "application/json" };
  if (key) headers.Authorization = "Bearer " + key;
  const reply = await fetch(path, { method, headers, body: body && JSON.stringify(body) });
  if (reply.status === 401) {
    const given = prompt("API key for this server");
    if (given) { key = given.trim(); return call(method, path, body); }
  }
  const data = await reply.json().catch(() => ({}));
  if (!reply.ok) throw new Error(typeof data.detail === "string" ? data.detail : "Request failed (" + reply.status + ")");
  return data;
}

function say(text, warn) { $("status").textContent = text; $("status").className = warn ? "warn" : ""; }
function el(tag, cls, text) { const n = document.createElement(tag); if (cls) n.className = cls; if (text !== undefined) n.textContent = text; return n; }

// Text is only ever inserted as text nodes, so documents cannot inject markup.
function highlighted(text, words) {
  const box = el("p", "body");
  const usable = words.filter((w) => w.length > 1).map((w) => w.replace(/[.*+?^${}()|[\]\\]/g, "\\$&"));
  if (!usable.length) { box.textContent = text; return box; }
  const finder = new RegExp("(?<![\\p{L}\\p{M}\\p{N}])(" + usable.join("|") + ")(?![\\p{L}\\p{M}\\p{N}])", "giu");
  text.split(finder).forEach((part, i) => box.append(i % 2 ? el("mark", "", part) : part));
  return box;
}

function shortModel(name) { return name ? name.split("|")[0].split("/").pop() : "none, keyword search only"; }

async function refresh() {
  try {
    const s = await call("GET", "/v1/stats");
    $("stats").textContent = s.documents + " documents, " + s.passages + " passages. Model: " + shortModel(s.embedder)
      + (s.embedder && s.passages_without_vectors ? ". " + s.passages_without_vectors + " passages still need backfill" : "");
  } catch (e) { $("stats").textContent = e.message; }
}

let latest = 0;
async function search() {
  const turn = ++latest;
  say("Searching…");
  try {
    const r = await call("POST", "/v1/search", { query: $("q").value });
    if (turn !== latest) return;
    $("hits").replaceChildren(...r.hits.map((h) => {
      const li = el("li");
      li.append(el("h2", "", h.title || h.doc_id), highlighted(h.text, h.matched));
      const why = el("div", "why");
      if (h.similarity !== null) why.append(el("span", "", "Meaning " + h.similarity.toFixed(2)));
      why.append(el("span", "", "Words " + Math.round(h.coverage * 100) + "%"));
      if (h.matched.length) why.append(el("span", "", "Matched: " + h.matched.join(", ")));
      const link = h.metadata.url;
      if (link && /^https:\/\//.test(link)) {
        const a = el("a", "", "Official site");
        a.href = link; a.rel = "noopener noreferrer"; a.target = "_blank";
        const line = el("p", "dim");
        line.append(a);
        if (h.metadata.note) line.append(" · " + h.metadata.note);
        li.append(line);
      } else why.append(el("span", "", h.doc_id + " · " + h.start + "–" + h.end));
      li.append(why);
      return li;
    }));
    const found = r.hits.length ? r.hits.length + (r.hits.length === 1 ? " result in " : " results in ") + r.took_ms + " ms" : "Nothing relevant found. Try other words.";
    say(r.degraded ? found + ". Keyword matches only: " + r.reason : found, r.degraded);
  } catch (e) { if (turn === latest) { $("hits").replaceChildren(); say(e.message, true); } }
}

document.querySelector("form.find").addEventListener("submit", (e) => { e.preventDefault(); search(); });
function offer(list) {
  $("try").replaceChildren(...list.map((text) => {
    const b = el("button", "", text);
    b.type = "button";
    b.onclick = () => { $("q").value = text; search(); };
    return b;
  }));
}

async function start() {
  let site = {};
  try { site = await call("GET", "/v1/site"); } catch { /* the defaults below still work */ }
  if (site.title) { $("title").textContent = site.title; document.title = site.title; }
  if (site.placeholder) $("q").placeholder = site.placeholder;
  if (site.notice) { $("notice").textContent = site.notice; $("notice").hidden = false; }
  $("adder").hidden = !site.can_add;
  offer(site.examples || samples);
  const asked = new URLSearchParams(location.hash.slice(1)).get("q");
  if (asked) { $("q").value = asked.slice(0, 300); search(); }
  refresh();
}

$("add").addEventListener("submit", async (e) => {
  e.preventDefault();
  const form = e.target;
  try {
    const r = await call("POST", "/v1/documents", { documents: [Object.fromEntries(new FormData(form))] });
    say(r.added ? "Added in " + r.chunks + " passages." : "Already up to date.");
    form.reset();
    refresh();
  } catch (err) { say(err.message, true); }
});
start();
