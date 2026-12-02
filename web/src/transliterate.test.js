import test from "node:test";
import assert from "node:assert/strict";
import { describe, options, syllable, textFromLayout, wordText } from "./transliterate.js";

test("options split ambiguous labels", () => {
  assert.deepEqual(options("be_bi"), ["be", "bi"]);
  assert.deepEqual(options("ngo_ngu"), ["ngo", "ngu"]);
  assert.deepEqual(options("ba"), ["ba"]);
});

test("policies choose the reading", () => {
  assert.equal(syllable("be_bi", "i_u"), "bi");
  assert.equal(syllable("bo_bu", "i_u"), "bu");
  assert.equal(syllable("be_bi", "e_o"), "be");
  assert.equal(syllable("o_u", "both"), "[o/u]");
  assert.equal(syllable("ba", "both"), "ba");
});

test("words and lines are joined like the server does", () => {
  assert.equal(wordText(["ba", "ka", "b"]), "bakab");
  const layout = [[[0, 1], [2, 3]]];
  assert.equal(textFromLayout(layout, ["ba", "be_bi", "ta", "ng"]), "babi tang");
  assert.equal(textFromLayout([[[0]], [[1]]], ["a", "ng"]), "a\nng");
});

test("describe", () => {
  assert.equal(describe("be_bi"), "be / bi");
  assert.equal(describe("ba"), "ba");
  assert.equal(describe("a"), "a");
  assert.equal(describe("ng"), "ng (no vowel)");
  assert.equal(describe("nga"), "nga");
});

test("five spelling options", () => {
  const labels = ["be_bi", "bo_bu", "e_i", "o_u", "ngo_ngu"];
  const expected = {
    i_u: ["bi", "bu", "i", "u", "ngu"],
    e_o: ["be", "bo", "e", "o", "ngo"],
    i_o: ["bi", "bo", "i", "o", "ngo"],
    e_u: ["be", "bu", "e", "u", "ngu"],
  };
  for (const [policy, want] of Object.entries(expected)) {
    assert.deepEqual(labels.map((l) => syllable(l, policy)), want, policy);
  }
  assert.equal(syllable("be_bi", "both"), "[be/bi]");
  assert.equal(syllable("ba", "e_u"), "ba");
  assert.equal(syllable("ng", "i_o"), "ng");
  assert.equal(wordText(["pe_pi", "po_pu", "l"], "i_o"), "pipol");
});
