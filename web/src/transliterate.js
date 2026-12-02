export const POLICIES = [
  ["i_u", "i and u"],
  ["e_o", "e and o"],
  ["i_o", "i and o"],
  ["e_u", "e and u"],
  ["both", "both"],
];

export function options(label) {
  return label.includes("_") ? label.split("_") : [label];
}

export function syllable(label, policy = "i_u") {
  const o = options(label);
  if (o.length === 1) return o[0];
  if (policy === "both") return `[${o.join("/")}]`;
  const [forEI, forOU] = policy.split("_");
  const wanted = o[0].endsWith("e") ? forEI : forOU; 
  return o.find((x) => x.endsWith(wanted)) ?? o[0];
}

export function wordText(labels, policy = "i_u") {
  return labels.map((l) => syllable(l, policy)).join("");
}

export function textFromLayout(layout, labels, policy = "i_u") {
  return layout
    .map((line) => line.map((word) => wordText(word.map((i) => labels[i]), policy)).join(" "))
    .join("\n");
}

export function describe(label) {
  const o = options(label);
  if (o.length > 1) return o.join(" / ");
  return /[aeiou]$/.test(label) ? label : `${label} (no vowel)`;
}
