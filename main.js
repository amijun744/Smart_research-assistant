import { pipeline, env } from "@huggingface/transformers";
import * as pdfjsLib from "pdfjs-dist";
import pdfWorker from "pdfjs-dist/build/pdf.worker.min.mjs?url";
import mammoth from "mammoth";
import "./style.css";

pdfjsLib.GlobalWorkerOptions.workerSrc = pdfWorker;
// Models are fetched from Hugging Face on first use and cached by the browser.
env.allowLocalModels = false;
env.useBrowserCache = true;

const $ = (id) => document.getElementById(id);
const els = {
  fileInput: $("fileInput"), dropzone: $("dropzone"), fileInfo: $("fileInfo"),
  fileName: $("fileName"), fileSize: $("fileSize"), sourceText: $("sourceText"),
  wordCount: $("wordCount"), analyzeButton: $("analyzeButton"),
  summaryLength: $("summaryLength"), includeKeyPoints: $("includeKeyPoints"),
  includeKeywords: $("includeKeywords"), emptyState: $("emptyState"),
  loadingState: $("loadingState"), loadingTitle: $("loadingTitle"),
  loadingMessage: $("loadingMessage"), progressBar: $("progressBar"),
  resultsContent: $("resultsContent"), summaryResult: $("summaryResult"),
  keyPointsBlock: $("keyPointsBlock"), keyPointsResult: $("keyPointsResult"),
  keywordsBlock: $("keywordsBlock"), keywordsResult: $("keywordsResult"),
  downloadButton: $("downloadButton"), modelStatus: $("modelStatus"),
  questionInput: $("questionInput"), askButton: $("askButton"),
  answerBox: $("answerBox"), qaStatus: $("qaStatus")
};

let currentFileName = "";
let activeText = "";
let latestResults = null;
let summarizer = null;
let questionAnswerer = null;
let busy = false;

const SUMMARY_MODEL = "Xenova/distilbart-cnn-6-6";
const QA_MODEL = "Xenova/distilbert-base-cased-distilled-squad";

function wordCount(text) {
  return text.trim() ? text.trim().split(/\s+/).length : 0;
}
function updateInputState() {
  const text = els.sourceText.value.trim();
  els.wordCount.textContent = `${wordCount(els.sourceText.value).toLocaleString()} words`;
  els.analyzeButton.disabled = !text || busy;
  els.questionInput.disabled = !text || busy;
  els.askButton.disabled = !text || busy;
}
function formatBytes(bytes) {
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}
function setProgress(percent, title, message) {
  els.progressBar.style.width = `${percent}%`;
  if (title) els.loadingTitle.textContent = title;
  if (message) els.loadingMessage.textContent = message;
}
function showLoading(title, message) {
  els.emptyState.classList.add("hidden");
  els.resultsContent.classList.add("hidden");
  els.loadingState.classList.remove("hidden");
  setProgress(8, title, message);
}
function hideLoading() {
  els.loadingState.classList.add("hidden");
}
function cleanText(text) {
  return text.replace(/\u0000/g, " ").replace(/[ \t]+/g, " ").replace(/\n{3,}/g, "\n\n").trim();
}
async function extractText(file) {
  const ext = file.name.split(".").pop().toLowerCase();
  if (ext === "txt") return cleanText(await file.text());

  if (ext === "pdf") {
    const data = new Uint8Array(await file.arrayBuffer());
    const pdf = await pdfjsLib.getDocument({ data }).promise;
    let pages = [];
    for (let i = 1; i <= pdf.numPages; i++) {
      const page = await pdf.getPage(i);
      const content = await page.getTextContent();
      pages.push(content.items.map(item => item.str).join(" "));
    }
    return cleanText(pages.join("\n\n"));
  }

  if (ext === "docx") {
    const arrayBuffer = await file.arrayBuffer();
    const result = await mammoth.extractRawText({ arrayBuffer });
    return cleanText(result.value);
  }
  throw new Error("Unsupported file type. Please use PDF, DOCX or TXT.");
}

function splitIntoChunks(text, maxWords = 420, overlap = 45) {
  const words = text.split(/\s+/);
  if (words.length <= maxWords) return [text];
  const chunks = [];
  let start = 0;
  while (start < words.length) {
    const end = Math.min(start + maxWords, words.length);
    chunks.push(words.slice(start, end).join(" "));
    if (end === words.length) break;
    start = end - overlap;
  }
  return chunks;
}

async function getSummarizer() {
  if (!summarizer) {
    els.modelStatus.textContent = "Downloading the summarization model. This may take a few minutes the first time.";
    summarizer = await pipeline("summarization", SUMMARY_MODEL, {
      dtype: "q8",
      device: "wasm",
      progress_callback: (p) => {
        if (p.status === "progress" && p.total) {
          const percent = Math.round((p.loaded / p.total) * 100);
          els.modelStatus.textContent = `Downloading AI model: ${percent}%`;
          setProgress(Math.max(8, percent), "Downloading AI model…", `${percent}% downloaded. Keep this tab open.`);
        } else if (p.status === "done") {
          els.modelStatus.textContent = "Summarization model ready in this browser.";
        }
      }
    });
  }
  return summarizer;
}

async function summarizeText(text) {
  const model = await getSummarizer();
  const chunks = splitIntoChunks(text);
  const length = els.summaryLength.value;
  const settings = {
    short: { max_new_tokens: 65, min_new_tokens: 20 },
    medium: { max_new_tokens: 110, min_new_tokens: 35 },
    long: { max_new_tokens: 160, min_new_tokens: 55 }
  }[length];

  const summaries = [];
  for (let i = 0; i < chunks.length; i++) {
    setProgress(15 + Math.round((i / chunks.length) * 75),
      `Summarizing section ${i + 1} of ${chunks.length}…`,
      chunks.length > 1 ? "Long documents are processed in smaller sections." : "The model is analyzing your text.");
    const output = await model(chunks[i], {
      ...settings,
      do_sample: false,
      truncation: true
    });
    summaries.push(output?.[0]?.summary_text?.trim() || "");
  }

  let combined = summaries.filter(Boolean).join("\n\n");
  if (summaries.length > 1 && wordCount(combined) > 500) {
    setProgress(92, "Refining the final summary…", "Combining section summaries.");
    const finalOutput = await model(combined.slice(0, 12000), {
      max_new_tokens: settings.max_new_tokens,
      min_new_tokens: settings.min_new_tokens,
      do_sample: false,
      truncation: true
    });
    combined = finalOutput?.[0]?.summary_text?.trim() || combined;
  }
  return combined;
}

function splitSentences(text) {
  return (text.match(/[^.!?]+[.!?]+|[^.!?]+$/g) || [])
    .map(s => s.trim()).filter(s => s.length > 35);
}
function extractKeyPoints(text, limit = 6) {
  const sentences = splitSentences(text);
  const stop = new Set(("the a an and or but if then is are was were be been being to of in on for with as by at from this that these those it its we they their our you your can could should would may might will has have had not no do does did about into over after before than also such").split(" "));
  const terms = text.toLowerCase().match(/[a-z][a-z'-]{3,}/g) || [];
  const freq = {};
  for (const term of terms) if (!stop.has(term)) freq[term] = (freq[term] || 0) + 1;
  const ranked = sentences.map((sentence, index) => {
    const words = sentence.toLowerCase().match(/[a-z][a-z'-]{3,}/g) || [];
    const score = words.reduce((sum, w) => sum + (freq[w] || 0), 0) / Math.sqrt(Math.max(words.length, 1));
    return { sentence, index, score };
  });
  return ranked.sort((a,b) => b.score - a.score).slice(0, limit).sort((a,b) => a.index - b.index).map(x => x.sentence);
}
function extractKeywords(text, limit = 12) {
  const stop = new Set(("the a an and or but if then is are was were be been being to of in on for with as by at from this that these those it its we they their our you your can could should would may might will has have had not no do does did about into over after before than also such what when where which who how why").split(" "));
  const counts = new Map();
  for (const word of text.toLowerCase().match(/[a-z][a-z'-]{3,}/g) || []) {
    if (!stop.has(word)) counts.set(word, (counts.get(word) || 0) + 1);
  }
  return [...counts.entries()].sort((a,b) => b[1] - a[1]).slice(0, limit).map(([word]) => word);
}

function renderResults(results) {
  els.summaryResult.textContent = results.summary;
  els.keyPointsBlock.classList.toggle("hidden", !results.keyPoints.length);
  els.keyPointsResult.innerHTML = "";
  for (const point of results.keyPoints) {
    const li = document.createElement("li");
    li.textContent = point;
    els.keyPointsResult.appendChild(li);
  }
  els.keywordsBlock.classList.toggle("hidden", !results.keywords.length);
  els.keywordsResult.innerHTML = "";
  for (const keyword of results.keywords) {
    const span = document.createElement("span");
    span.className = "keyword";
    span.textContent = keyword;
    els.keywordsResult.appendChild(span);
  }
  els.emptyState.classList.add("hidden");
  els.resultsContent.classList.remove("hidden");
  els.downloadButton.disabled = false;
  els.questionInput.disabled = false;
  els.askButton.disabled = false;
  els.modelStatus.textContent = "Analysis complete. Your document was processed in this browser.";
}

function saveHistory(name, results) {
  try {
    const history = JSON.parse(localStorage.getItem("researchai-history") || "[]");
    history.unshift({ name, date: new Date().toLocaleString(), summary: results.summary.slice(0, 240) });
    localStorage.setItem("researchai-history", JSON.stringify(history.slice(0, 20)));
  } catch { /* Storage may be disabled or full. */ }
}
async function analyze() {
  if (busy) return;
  const text = cleanText(els.sourceText.value);
  if (!text) return;
  if (text.length < 80) {
    alert("Please add a little more text. The document should contain at least a few sentences.");
    return;
  }
  busy = true;
  updateInputState();
  showLoading("Preparing your analysis…", "The AI model may need to download the first time.");
  try {
    const summary = await summarizeText(text);
    setProgress(98, "Preparing your results…", "Extracting key points and keywords.");
    const keyPoints = els.includeKeyPoints.checked ? extractKeyPoints(text) : [];
    const keywords = els.includeKeywords.checked ? extractKeywords(text) : [];
    latestResults = { summary, keyPoints, keywords, sourceName: currentFileName || "Pasted text", date: new Date().toLocaleString() };
    renderResults(latestResults);
    saveHistory(latestResults.sourceName, latestResults);
  } catch (error) {
    console.error(error);
    hideLoading();
    els.emptyState.classList.remove("hidden");
    alert(`Analysis failed: ${error.message || error}\n\nCheck your internet connection for the first model download, then try again.`);
  } finally {
    busy = false;
    updateInputState();
  }
}

async function askQuestion() {
  const question = els.questionInput.value.trim();
  const context = cleanText(els.sourceText.value);
  if (!question || !context || busy) return;
  busy = true;
  updateInputState();
  els.answerBox.classList.remove("hidden");
  els.answerBox.textContent = "Loading the question-answering model…";
  try {
    if (!questionAnswerer) {
      els.qaStatus.textContent = "Downloading the question-answering model for first use.";
      questionAnswerer = await pipeline("question-answering", QA_MODEL, {
        dtype: "q8",
        device: "wasm",
        progress_callback: (p) => {
          if (p.status === "progress" && p.total) {
            els.qaStatus.textContent = `Downloading question-answering model: ${Math.round(p.loaded / p.total * 100)}%`;
          }
        }
      });
    }
    // The QA model has a limited context window. Use a relevant-sized excerpt.
    const result = await questionAnswerer({ question, context: context.slice(0, 3500) });
    els.answerBox.textContent = result?.answer
      ? `${result.answer}\n\nModel confidence: ${Math.round((result.score || 0) * 100)}%.`
      : "The model could not find a clear answer in the provided text.";
    els.qaStatus.textContent = "Question-answering model ready in this browser.";
  } catch (error) {
    console.error(error);
    els.answerBox.textContent = `Could not answer the question: ${error.message || error}`;
  } finally {
    busy = false;
    updateInputState();
  }
}

function exportResults() {
  if (!latestResults) return;
  const content = [
    "SMART RESEARCH ASSISTANT",
    `Document: ${latestResults.sourceName}`,
    `Created: ${latestResults.date}`,
    "",
    "EXECUTIVE SUMMARY",
    latestResults.summary,
    "",
    "KEY POINTS",
    ...(latestResults.keyPoints.length ? latestResults.keyPoints.map((p,i) => `${i+1}. ${p}`) : ["Not included"]),
    "",
    "KEYWORDS",
    latestResults.keywords.length ? latestResults.keywords.join(", ") : "Not included",
    "",
    "Note: AI-generated results may contain errors. Verify important claims against the original document."
  ].join("\n");
  const blob = new Blob([content], { type: "text/plain;charset=utf-8" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = "research-summary.txt";
  a.click();
  URL.revokeObjectURL(url);
}

async function loadFile(file) {
  if (!file) return;
  if (file.size > 20 * 1024 * 1024) {
    alert("This starter version supports files up to 20 MB.");
    return;
  }
  try {
    els.modelStatus.textContent = "Reading document…";
    const text = await extractText(file);
    if (!text) throw new Error("No selectable text was found. This may be a scanned PDF that needs OCR.");
    currentFileName = file.name;
    els.sourceText.value = text;
    els.fileName.textContent = file.name;
    els.fileSize.textContent = `${formatBytes(file.size)} · ${wordCount(text).toLocaleString()} words`;
    els.fileInfo.classList.remove("hidden");
    els.dropzone.classList.add("hidden");
    updateInputState();
    els.modelStatus.textContent = "Document ready. Select Analyze document to continue.";
  } catch (error) {
    alert(`Could not read this document: ${error.message || error}`);
  }
}

els.fileInput.addEventListener("change", e => loadFile(e.target.files[0]));
els.sourceText.addEventListener("input", () => {
  currentFileName = "";
  updateInputState();
});
els.analyzeButton.addEventListener("click", analyze);
els.askButton.addEventListener("click", askQuestion);
els.questionInput.addEventListener("keydown", e => { if (e.key === "Enter") askQuestion(); });
els.downloadButton.addEventListener("click", exportResults);
$("clearText").addEventListener("click", () => {
  els.sourceText.value = ""; currentFileName = ""; updateInputState();
});
$("removeFile").addEventListener("click", () => {
  currentFileName = ""; els.fileInput.value = ""; els.fileInfo.classList.add("hidden");
  els.dropzone.classList.remove("hidden"); els.sourceText.value = ""; updateInputState();
});
["dragenter","dragover"].forEach(event => els.dropzone.addEventListener(event, e => {
  e.preventDefault(); els.dropzone.classList.add("dragover");
}));
["dragleave","drop"].forEach(event => els.dropzone.addEventListener(event, e => {
  e.preventDefault(); els.dropzone.classList.remove("dragover");
}));
els.dropzone.addEventListener("drop", e => loadFile(e.dataTransfer.files[0]));

function showHistory() {
  $("workspace").classList.add("hidden");
  $("historyView").classList.remove("hidden");
  $("navHistory").classList.add("active"); $("navWorkspace").classList.remove("active");
  const list = $("historyList");
  list.innerHTML = "";
  let history = [];
  try { history = JSON.parse(localStorage.getItem("researchai-history") || "[]"); } catch {}
  if (!history.length) {
    list.innerHTML = '<div class="history-empty">No saved analyses yet. Complete an analysis to see it here.</div>';
    return;
  }
  for (const item of history) {
    const card = document.createElement("div");
    card.className = "history-item";
    const info = document.createElement("div");
    const title = document.createElement("strong"); title.textContent = item.name;
    const date = document.createElement("p"); date.textContent = item.date;
    const summary = document.createElement("p"); summary.textContent = item.summary;
    info.append(title,date,summary); card.append(info); list.append(card);
  }
}
function showWorkspace() {
  $("workspace").classList.remove("hidden"); $("historyView").classList.add("hidden");
  $("navWorkspace").classList.add("active"); $("navHistory").classList.remove("active");
}
$("navHistory").addEventListener("click", showHistory);
$("navWorkspace").addEventListener("click", showWorkspace);
$("backToWorkspace").addEventListener("click", showWorkspace);
updateInputState();
