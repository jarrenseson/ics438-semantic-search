"use client";

import { useEffect, useRef, useState, type FormEvent } from "react";
import { ArrowDown, ArrowRight, ArrowUpRight, Check, ChevronDown, Layers3, Search, SlidersHorizontal } from "lucide-react";

type Model = "numpy-tfidf" | "all-mpnet-base-v2";
type Post = { rank: number; question_id: number; title: string; similarity: number; body: string; url: string };
type Result = { question: string; model: Model; title_weight: number; posts: Post[]; timing: { search_ms: number; total_ms: number; cold_start: boolean } };
type Status = { models: { id: Model; data_available: boolean; loaded: boolean }[] };

const models: { id: Model; name: string; tag: string; description: string }[] = [
  { id: "all-mpnet-base-v2", name: "MPNet", tag: "Semantic", description: "Find related meaning, even when the words are different." },
  { id: "numpy-tfidf", name: "NumPy TF-IDF", tag: "Lexical", description: "Find shared terms, weighted by how distinctive they are." },
];
const examples = ["Remove duplicates from a Python list", "Merge two pandas DataFrames on a shared column", "Undo a Git commit while keeping my changes"];
const nameOf = (model: Model) => models.find((item) => item.id === model)?.name;
const duration = (ms: number) => ms >= 1000 ? `${(ms / 1000).toFixed(2)} s` : `${Math.round(ms)} ms`;

export default function Home() {
  const [question, setQuestion] = useState("");
  const [model, setModel] = useState<Model>("all-mpnet-base-v2");
  const [weight, setWeight] = useState(1);
  const [result, setResult] = useState<Result | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [status, setStatus] = useState<Status | null>(null);
  const [connection, setConnection] = useState("Checking service");
  const input = useRef<HTMLTextAreaElement>(null);
  const results = useRef<HTMLElement>(null);
  const inFlight = useRef(false);

  async function checkStatus() {
    setConnection("Checking service");
    try {
      const response = await fetch("/api/status");
      if (!response.ok) throw new Error();
      setStatus(await response.json());
      setConnection("Search service connected");
    } catch { setStatus(null); setConnection("Search service offline"); }
  }
  useEffect(() => { void checkStatus(); }, []);

  async function submit(event?: FormEvent) {
    event?.preventDefault();
    if (inFlight.current || !question.trim()) return;
    inFlight.current = true;
    setBusy(true); setError(""); setResult(null);
    try {
      const response = await fetch("/api/search", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question: question.trim(), model, title_weight: weight }),
      });
      const data = await response.json();
      if (!response.ok) throw new Error(typeof data.detail === "string" ? data.detail : "Check your question and search settings.");
      setResult(data);
      results.current?.focus({ preventScroll: true });
    } catch (cause) { setError(cause instanceof Error ? cause.message : "Search could not finish. Try again."); }
    finally { inFlight.current = false; setBusy(false); }
  }

  return <div className="site-shell">
    <header className="site-header">
      <a className="brand" href="/" aria-label="Stack Search home"><span className="brand-mark"><Layers3 size={21} strokeWidth={1.7} /></span>stack<span className="brand-light">search</span><span className="project-tag">ICS 438</span></a>
      <button className="service" onClick={() => void checkStatus()} title="Check connection again"><span className={`status-dot ${status ? "online" : ""}`} />{connection}</button>
    </header>

    <main>
      <section className="intro">
        <div><p className="eyebrow">STACK OVERFLOW QUESTION EXPLORER</p><h1>A different way to<br />find your <em>answer.</em></h1></div>
        <p className="intro-copy">Ask a programming question. Explore the ten closest posts with semantic or keyword-based search.</p>
      </section>

      <div className="workspace">
        <aside className="settings" aria-label="Search settings">
          <div className="section-label"><span>01</span> CHOOSE YOUR MODEL</div>
          <div className="model-options" role="group" aria-label="Embedding model">
            {models.map((item) => <button key={item.id} disabled={busy} className={`model-card ${model === item.id ? "selected" : ""}`} aria-pressed={model === item.id} onClick={() => setModel(item.id)}>
              <span className="model-top"><span className="model-tag">{item.tag}</span><span className="radio-mark">{model === item.id && <Check size={12} />}</span></span>
              <strong>{item.name}</strong><span className="model-description">{item.description}</span>
              {status && !status.models.find((m) => m.id === item.id)?.data_available && <span className="missing-data">Model files need setup</span>}
            </button>)}
          </div>
          <details className="advanced"><summary><SlidersHorizontal size={15} /> Search settings <ChevronDown size={14} /></summary>
            <div className="advanced-content"><label htmlFor="weight">Title contribution <strong>{Math.round(weight * 100)}%</strong></label>
              <input id="weight" type="range" min="0" max="1" step="0.1" value={weight} disabled={busy} onChange={(event) => setWeight(Number(event.target.value))} />
              <div className="range-labels"><span>Body only</span><span>Title only</span></div>
              <p>The remaining weight uses the post body. Default: title-only search.</p>
            </div>
          </details>
          <div className="method-note"><Layers3 size={17} /><div><strong>One measure. Two approaches.</strong><p>Both models rank posts by cosine similarity. Higher scores mean closer vectors within the selected model.</p></div></div>
        </aside>

        <div className="search-column">
          <form className="query-card" onSubmit={(event) => void submit(event)}>
            <label className="section-label" htmlFor="question"><span>02</span> ASK YOUR QUESTION</label>
            <textarea ref={input} id="question" value={question} maxLength={2000} disabled={busy} placeholder="How do I remove duplicates from a Python list?" rows={3} onChange={(event) => setQuestion(event.target.value)} onKeyDown={(event) => { if ((event.ctrlKey || event.metaKey) && event.key === "Enter") { event.preventDefault(); void submit(); } }} required />
            <div className="query-footer"><span className="key-hint">Ctrl / ⌘ + Enter to search</span><button className="search-button" type="submit" disabled={busy || !question.trim()}>{busy ? <span className="spinner" /> : <Search size={17} />}{busy ? "Searching…" : "Find related posts"}{!busy && <ArrowRight size={16} />}</button></div>
          </form>

          <section className="results" ref={results} tabIndex={-1} aria-label="Search results" aria-busy={busy}>
            <div className="results-header"><h2>Related posts</h2><span className="sort-label"><ArrowDown size={13} /> Highest similarity first</span></div>
            <div aria-live="polite" className="sr-only">{busy ? "Searching. Loading models and post bodies can take a few seconds." : result ? `${result.posts.length} posts found.` : ""}</div>
            {error && <div className="error-panel" role="alert"><strong>Search could not finish</strong><p>{error}</p><button onClick={() => void submit()}>Try again <ArrowRight size={14} /></button></div>}
            {busy && <div className="loading-panel"><span className="spinner large" /><h3>Looking for your next starting point…</h3><p>Comparing vectors and loading the closest posts.<br />The first search may take longer while the model loads.</p><div className="skeleton" /><div className="skeleton short" /></div>}
            {!busy && !error && !result && <div className="empty-panel"><div className="empty-icon"><Search size={26} strokeWidth={1.3} /></div><h3>Your next solution starts<br />with a good question.</h3><p>Choose a model, ask your question, and<br className="desktop-break" /> let the related posts come to you.</p><div className="example-list"><span>TRY A STARTING POINT</span>{examples.map((example) => <button key={example} onClick={() => { setQuestion(example); input.current?.focus(); }}>{example}<ArrowUpRight size={14} /></button>)}</div></div>}
            {!busy && result && <>
              <div className="result-summary"><span><strong>{result.posts.length} posts</strong> · {nameOf(result.model)} · {Math.round(result.title_weight * 100)}% title</span><span title="Backend time includes model loading when needed, retrieval, body loading, and text preparation.">{duration(result.timing.total_ms)} total</span></div>
              <p className="submitted-question">Results for “{result.question}”</p>
              {result.posts.length === 0 ? <div className="empty-panel"><h3>No matching terms found.</h3><p>Try more specific programming terms or switch models.</p></div> : result.posts.map((post) => <article className="post" key={post.question_id}>
                <span className="post-rank">{String(post.rank).padStart(2, "0")}</span>
                <div className="post-content"><div className="post-meta"><span>STACK OVERFLOW · {post.question_id}</span><span className="score">{post.similarity.toFixed(4)} <span>cosine</span></span></div>
                  <h3><a href={post.url} target="_blank" rel="noopener noreferrer">{post.title}<ArrowUpRight size={16} /></a></h3>
                  <p className="post-preview">{post.body.replace(/\s+/g, " ").slice(0, 220)}{post.body.length > 220 ? "…" : ""}</p>
                  <details className="post-body"><summary>Read full post <ChevronDown size={14} /></summary><pre>{post.body}</pre></details>
                </div>
              </article>)}
              <p className="score-note">Cosine scores describe vector similarity, not answer correctness. Scores from different models are not directly comparable.</p>
            </>}
          </section>
        </div>
      </div>
    </main>
    <footer className="site-footer"><span>Stack Search <span className="footer-divider">/</span> ICS 438</span><span>Built for questions worth exploring.</span></footer>
  </div>;
}
