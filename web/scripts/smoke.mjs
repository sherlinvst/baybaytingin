import { readFile } from "node:fs/promises";
import { getInfo, readPhoto, setApiBase } from "../src/api.js";
import { textFromLayout } from "../src/transliterate.js";

const [url, file] = process.argv.slice(2);
setApiBase(url);
const info = await getInfo();
console.log("info:", info.model, `${info.labels.length} labels`);
const result = await readPhoto(new Blob([await readFile(file)], { type: "image/jpeg" }), true);
console.log("image:", result.image, "| glyphs:", result.glyphs.length, "| layout:", JSON.stringify(result.layout));
const labels = result.glyphs.map((g) => g.label);
console.log("text with i_u:", JSON.stringify(textFromLayout(result.layout, labels, "i_u")));
console.log("server text   :", JSON.stringify(result.text));
console.log("fields on a glyph:", Object.keys(result.glyphs[0]).sort().join(", "));
try {
  await readPhoto(new Blob(["not an image"], { type: "image/jpeg" }), true);
} catch (e) {
  console.log("bad file ->", e.kind, "|", e.message);
}
