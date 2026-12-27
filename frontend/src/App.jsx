import { useEffect, useRef, useState } from "react";
import { resetConversation, sendChatQuestion } from "./api.js";
import { parseExcerptBlocks } from "./excerptParser.js";

const SUGGESTED_QUESTIONS = [
  "What is the standard 1-year FD interest rate?",
  "What is the daily UPI transaction limit?",
  "What are the foreclosure charges for a personal loan?",
  "What is the foreign currency markup fee on FinBase credit cards?",
];

function createSessionId() {
  return `web_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 8)}`;
}

function SourceExcerpt({ text }) {
  const blocks = parseExcerptBlocks(text);
  return (
    <div className="source-excerpt">
      {blocks.map((block, bIdx) => {
        if (block.type === "table") {
          return (
            <div key={bIdx} className="excerpt-table-wrap">
              <table className="excerpt-table">
                <thead>
                  <tr>
                    {block.headers.map((h, hIdx) => (
                      <th key={hIdx}>{h}</th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {block.rows.map((row, rIdx) => (
                    <tr key={rIdx}>
                      {row.map((cell, cIdx) => (
                        <td key={cIdx}>{cell}</td>
                      ))}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          );
        }
        return (
          <p key={bIdx} className="excerpt-paragraph">
            {block.text}
          </p>
        );
      })}
    </div>
  );
}

function SourceCards({ sources }) {
  const [expandedIndex, setExpandedIndex] = useState(null);

  if (!sources || sources.length === 0) return null;

  return (
    <div className="sources-block">
      <div className="sources-heading">Sources ({sources.length})</div>
      <div className="sources-grid">
        {sources.map((src, idx) => {
          const isOpen = expandedIndex === idx;
          return (
            <div key={`${src.document}-${src.section}-${src.page}-${idx}`} className="source-card">
              <div className="source-card-header">
                <span className="source-doc">{src.document}</span>
                <span className="source-page">Page {src.page}</span>
              </div>
              <div className="source-section">{src.section}</div>
              {src.excerpt && (
                <button
                  type="button"
                  className="source-toggle"
                  onClick={() => setExpandedIndex(isOpen ? null : idx)}
                >
                  {isOpen ? "Hide excerpt" : "View excerpt"}
                </button>
              )}
              {isOpen && src.excerpt && <SourceExcerpt text={src.excerpt} />}
            </div>
          );
        })}
      </div>
    </div>
  );
}

export default function App() {
  const [conversationId, setConversationId] = useState(() => createSessionId());
  const [messages, setMessages] = useState([]);
  const [input, setInput] = useState("");
  const [loading, setLoading] = useState(false);
  const [slowLoading, setSlowLoading] = useState(false);
  const [error, setError] = useState("");
  const [showResetConfirm, setShowResetConfirm] = useState(false);
  const bottomRef = useRef(null);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, loading, slowLoading]);

  useEffect(() => {
    if (!loading) {
      setSlowLoading(false);
      return;
    }
    const timer = setTimeout(() => setSlowLoading(true), 10000);
    return () => clearTimeout(timer);
  }, [loading]);

  useEffect(() => {
    if (!showResetConfirm) return;
    function onKeyDown(e) {
      if (e.key === "Escape") {
        setShowResetConfirm(false);
      }
    }
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [showResetConfirm]);

  async function submitQuestion(rawQuestion) {
    const trimmed = rawQuestion.trim();
    if (!trimmed) {
      setError("Please enter a question before sending.");
      return;
    }
    if (loading) return;

    setError("");
    setMessages((prev) => [...prev, { role: "user", text: trimmed }]);
    setLoading(true);

    try {
      const data = await sendChatQuestion(trimmed, conversationId);
      setInput("");
      setConversationId(data.conversation_id || conversationId);
      setMessages((prev) => [
        ...prev,
        {
          role: "assistant",
          text: data.answer,
          sources: data.sources || [],
          abstained: Boolean(data.abstained),
          grounded: Boolean(data.grounded),
          standaloneQuery: data.standalone_query,
          askedQuestion: trimmed,
        },
      ]);
    } catch (err) {
      setError(err.message || "Something went wrong. Please try again.");
    } finally {
      setLoading(false);
    }
  }

  function handleFormSubmit(e) {
    e.preventDefault();
    submitQuestion(input);
  }

  function handleKeyDown(e) {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      submitQuestion(input);
    }
  }

  async function performReset() {
    if (loading) return;
    setShowResetConfirm(false);
    setError("");
    try {
      await resetConversation(conversationId);
    } catch {
      // Even if server reset fails, start a fresh client session ID
    }
    setConversationId(createSessionId());
    setMessages([]);
    setInput("");
  }

  function handleResetClick() {
    if (loading) return;
    if (messages.length === 0) {
      performReset();
      return;
    }
    setShowResetConfirm(true);
  }

  return (
    <div className="app-shell">
      <header className="app-header">
        <div className="brand">
          <h1>FinBase Support</h1>
          <p>Answers grounded in FinBase policy documents</p>
        </div>
        <button
          type="button"
          className="reset-btn"
          onClick={handleResetClick}
          disabled={loading}
        >
          New chat
        </button>
      </header>

      <main className="chat-main">
        {messages.length === 0 ? (
          <section className="welcome-card">
            <h2>How can I help you today?</h2>
            <p>
              Ask about Fixed Deposits, UPI limits, personal loans, credit cards, or FinBase policies.
            </p>
            <div className="suggestions-list">
              {SUGGESTED_QUESTIONS.map((q) => (
                <button
                  key={q}
                  type="button"
                  className="suggestion-chip"
                  onClick={() => submitQuestion(q)}
                  disabled={loading}
                >
                  {q}
                </button>
              ))}
            </div>
          </section>
        ) : (
          <div className="messages-list">
            {messages.map((msg, i) => (
              <article
                key={i}
                className={`message-row ${msg.role === "user" ? "user-row" : "assistant-row"}`}
              >
                <div className={`message-bubble ${msg.role === "user" ? "user-bubble" : "assistant-bubble"}`}>
                  {msg.role === "assistant" && msg.abstained && (
                    <span className="status-badge abstained-badge">Not found in policy docs</span>
                  )}
                  {msg.role === "assistant" &&
                    msg.standaloneQuery &&
                    msg.standaloneQuery.toLowerCase() !== (msg.askedQuestion || "").toLowerCase() && (
                      <div className="rewritten-note">
                        Searched as: &ldquo;{msg.standaloneQuery}&rdquo;
                      </div>
                    )}
                  <div className="message-text">{msg.text}</div>
                  {msg.role === "assistant" && <SourceCards sources={msg.sources} />}
                </div>
              </article>
            ))}
            {loading && (
              <div className="message-row assistant-row">
                <div className="message-bubble assistant-bubble loading-bubble" role="status" aria-live="polite">
                  <div className="loading-main">
                    <span className="loading-dots" aria-hidden="true">
                      <span />
                      <span />
                      <span />
                    </span>
                    <span>Searching FinBase documents...</span>
                  </div>
                  {slowLoading && (
                    <div className="loading-subnote">Still working on your answer...</div>
                  )}
                </div>
              </div>
            )}
            <div ref={bottomRef} />
          </div>
        )}
      </main>

      {error && (
        <div className="error-banner" role="alert">
          <span>{error}</span>
          <button type="button" className="error-close" onClick={() => setError("")} aria-label="Dismiss error">
            ×
          </button>
        </div>
      )}

      <form className="composer" onSubmit={handleFormSubmit}>
        <textarea
          className="composer-input"
          rows={2}
          placeholder="Ask a question or follow-up..."
          value={input}
          onChange={(e) => setInput(e.target.value)}
          onKeyDown={handleKeyDown}
          disabled={loading}
          maxLength={1000}
        />
        <button type="submit" className="send-btn" disabled={loading || !input.trim()}>
          {loading ? "Sending..." : "Send"}
        </button>
      </form>

      {showResetConfirm && (
        <div
          className="confirm-backdrop"
          onClick={() => setShowResetConfirm(false)}
        >
          <div
            className="confirm-dialog"
            role="dialog"
            aria-modal="true"
            aria-labelledby="reset-dialog-title"
            onClick={(e) => e.stopPropagation()}
          >
            <p id="reset-dialog-title" className="confirm-message">
              Start a new chat? This conversation will be cleared.
            </p>
            <div className="confirm-actions">
              <button
                type="button"
                className="confirm-cancel-btn"
                onClick={() => setShowResetConfirm(false)}
                autoFocus
              >
                Cancel
              </button>
              <button
                type="button"
                className="confirm-ok-btn"
                onClick={performReset}
              >
                New chat
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
