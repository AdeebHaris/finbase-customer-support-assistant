import assert from "node:assert/strict";
import test from "node:test";
import { parseExcerptBlocks } from "./excerptParser.js";

test("parses Column: value rows into one table and drops duplicate header line", () => {
  const input = [
    "Section 1: FD Rates",
    "Tenure Bucket | Regular Customer Rate (p.a.) | Senior Citizen Rate (60+ yrs)",
    "Tenure Bucket: 7 days to 180 days | Regular Customer Rate (p.a.): 5.50% p.a. | Senior Citizen Rate (60+ yrs): 6.00% p.a.",
    "Tenure Bucket: 1 year to less than 2 years | Regular Customer Rate (p.a.): 7.50% p.a. | Senior Citizen Rate (60+ yrs): 8.00% p.a.",
    "• Senior citizens receive +0.50% p.a.",
  ].join("\n");

  const blocks = parseExcerptBlocks(input);
  assert.equal(blocks.length, 3);
  assert.deepEqual(blocks[0], { type: "paragraph", text: "Section 1: FD Rates" });
  assert.deepEqual(blocks[1], {
    type: "table",
    headers: [
      "Tenure Bucket",
      "Regular Customer Rate (p.a.)",
      "Senior Citizen Rate (60+ yrs)",
    ],
    rows: [
      ["7 days to 180 days", "5.50% p.a.", "6.00% p.a."],
      ["1 year to less than 2 years", "7.50% p.a.", "8.00% p.a."],
    ],
  });
  assert.deepEqual(blocks[2], {
    type: "paragraph",
    text: "• Senior citizens receive +0.50% p.a.",
  });
});

test("keeps unparseable rows as plain text paragraphs", () => {
  const input = [
    "Normal intro line",
    "Broken | row without colons",
    "Col A: 10 | Col B: 20",
  ].join("\n");

  const blocks = parseExcerptBlocks(input);
  assert.equal(blocks.length, 3);
  assert.equal(blocks[0].type, "paragraph");
  assert.deepEqual(blocks[1], { type: "paragraph", text: "Broken | row without colons" });
  assert.equal(blocks[2].type, "table");
});
