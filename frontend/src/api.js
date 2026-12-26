const API_BASE = "";

async function parseErrorDetail(response, fallbackMessage) {
  try {
    const data = await response.json();
    if (typeof data?.detail === "string") return data.detail;
    if (Array.isArray(data?.detail) && data.detail[0]?.msg) {
      return data.detail[0].msg;
    }
  } catch {
    // ignore JSON parse failure
  }
  return fallbackMessage;
}

export async function sendChatQuestion(question, conversationId) {
  const response = await fetch(`${API_BASE}/api/chat`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      question,
      conversation_id: conversationId,
    }),
  });

  if (!response.ok) {
    const msg = await parseErrorDetail(
      response,
      `Request failed (${response.status}). Please try again.`
    );
    throw new Error(msg);
  }

  return response.json();
}

export async function resetConversation(conversationId) {
  const response = await fetch(`${API_BASE}/api/chat/reset`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ conversation_id: conversationId }),
  });

  if (!response.ok) {
    const msg = await parseErrorDetail(response, "Could not reset conversation.");
    throw new Error(msg);
  }

  return response.json();
}
