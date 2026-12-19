/**
 * Turn TheBharatAI's scheme data into a file that Indic Recall can index.
 *
 *   node scripts/export_schemes.js C:\path\to\thebharataime
 *
 * Amounts, eligibility rules and dated answers are left out on purpose: they change, and a search
 * result that states an old amount is worse than one that links to the official site. The short
 * descriptions come from deploy/bharatai/overrides.json.
 */
"use strict";
const fs = require("fs");
const path = require("path");
const vm = require("vm");

const repo = process.argv[2];
if (!repo || !fs.existsSync(path.join(repo, "data", "schemes-i18n.js"))) {
  console.error("usage: node scripts/export_schemes.js <path to the thebharataime repo>");
  process.exit(1);
}
const here = path.join(__dirname, "..", "deploy", "bharatai");
const LANGS = ["en", "hi", "mr", "te", "ta"];
const LABELS = {
  hi: ["आवेदन कैसे करें", "ज़रूरी दस्तावेज़"],
  mr: ["अर्ज कसा करावा", "आवश्यक कागदपत्रे"],
  te: ["ఎలా దరఖాస్తు చేయాలి", "అవసరమైన పత్రాలు"],
  ta: ["எப்படி விண்ணப்பிப்பது", "தேவையான ஆவணங்கள்"],
  en: ["How to apply", "Documents needed"],
};

/** Read an array literal such as `var SCHEMES = [ ... ];` out of a source file. */
function arrayFrom(file, name) {
  const text = fs.readFileSync(path.join(repo, file), "utf8");
  const found = new RegExp(`(?:var|const|let)\\s+${name}\\s*=\\s*\\[`).exec(text);
  const end = found ? text.indexOf("\n];", found.index) : -1;
  if (end < 0) throw new Error(`${name} not found in ${file}`);
  const start = text.indexOf("[", found.index);
  return vm.runInNewContext(`(${text.slice(start, end)}\n])`, {}, { timeout: 1000 });
}

const { exclude, summaries } = JSON.parse(fs.readFileSync(path.join(here, "overrides.json"), "utf8"));
const base = arrayFrom("index.html", "SCHEMES");
const names = Object.fromEntries(arrayFrom("api/search-schemes.js", "SCHEMES_SEARCH").map((s) => [s.id, s]));
const { SCHEMES_I18N: full } = require(path.resolve(repo, "data", "schemes-i18n.js"));

const out = [];
for (const scheme of base) {
  const { id } = scheme;
  if (scheme.status === "closed" || exclude[id]) {
    console.log(`skipped ${id}: ${exclude[id] || "closed"}`);
    continue;
  }
  if (!summaries[id]) {
    console.log(`skipped ${id}: add a short description to overrides.json first`);
    continue;
  }
  const known = names[id] || {};
  const url = /^https:\/\//.test(scheme.applyUrl) ? scheme.applyUrl : "";
  for (const lang of LANGS) {
    const detail = full[id] && full[id][lang];
    const summary = summaries[id][lang];
    if (!summary && !detail) continue;
    const lines = [summary];
    if (detail) lines.push(`${LABELS[lang][0]}: ${detail.howToApply}`, `${LABELS[lang][1]}: ${detail.docsRequired}`);
    else if (lang === "en") lines.push(`${LABELS.en[1]}: ${scheme.docs.join(", ")}`);
    // Names in every language, so that a word typed in any script finds the scheme.
    const words = lang === "en" ? LANGS.flatMap((l) => (known[l] ? [known[l].name, ...known[l].tags] : [])) : [];
    if (words.length) lines.push(`Also known as: ${[...new Set(words.filter((w) => !/\d{2,}|lakh/.test(w)))].join(", ")}`);
    out.push({
      id: `${id}/${lang}`,
      title: (known[lang] || detail || scheme).name,
      text: lines.filter(Boolean).join("\n"),
      metadata: { scheme: id, language: lang, category: scheme.cat, url, note: "Confirm the details there before you apply" },
    });
  }
}
fs.writeFileSync(path.join(here, "schemes.jsonl"), out.map((d) => JSON.stringify(d) + "\n").join(""));
console.log(`wrote ${out.length} documents for ${new Set(out.map((d) => d.metadata.scheme)).size} schemes`);
