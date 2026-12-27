/**
 * Parse a source excerpt into paragraph and table blocks.
 * - Lines formatted as "Col: val | Col: val" become rows under a single header row.
 * - Duplicate raw header lines ("Col | Col") immediately before a matching table are dropped.
 * - Any line that cannot be parsed cleanly stays as plain text.
 */

function parseKvRow(line) {
  if (!line.includes("|")) return null;
  const parts = line.split("|").map((p) => p.trim());
  if (parts.length < 2) return null;

  const pairs = [];
  for (const part of parts) {
    const colonIdx = part.indexOf(":");
    if (colonIdx <= 0) return null;
    const col = part.slice(0, colonIdx).trim();
    const val = part.slice(colonIdx + 1).trim();
    if (!col) return null;
    pairs.push({ col, val });
  }
  return pairs;
}

function isMatchingHeaderLine(line, headers) {
  if (!line.includes("|")) return false;
  const cols = line.split("|").map((c) => c.trim().toLowerCase());
  if (cols.length !== headers.length) return false;
  return cols.every((c, i) => c === headers[i].toLowerCase());
}

export function parseExcerptBlocks(excerpt) {
  if (!excerpt) return [];
  const lines = excerpt
    .split(/\r?\n/)
    .map((ln) => ln.trim())
    .filter(Boolean);

  const blocks = [];
  let activeTable = null;
  let activeHeaderKey = "";

  for (const line of lines) {
    const pairs = parseKvRow(line);
    if (pairs) {
      const headers = pairs.map((p) => p.col);
      const headerKey = headers.join("\u0000");

      if (activeTable && headerKey === activeHeaderKey) {
        activeTable.rows.push(pairs.map((p) => p.val));
      } else {
        // Drop immediately preceding duplicated header line ("Col1 | Col2 | ...")
        const prev = blocks[blocks.length - 1];
        if (prev && prev.type === "paragraph" && isMatchingHeaderLine(prev.text, headers)) {
          blocks.pop();
        }
        activeTable = {
          type: "table",
          headers,
          rows: [pairs.map((p) => p.val)],
        };
        activeHeaderKey = headerKey;
        blocks.push(activeTable);
      }
    } else {
      activeTable = null;
      activeHeaderKey = "";
      blocks.push({ type: "paragraph", text: line });
    }
  }

  return blocks;
}
