// Builds the presentation for the three VBN thalamus experiments.
const pptxgen = require("pptxgenjs");
const { applyTheme } = require("/home/atrin/.claude/skills/synced/5b6d3f15-fc51-4046-bff7-3d0853c67308_b3017fe8-c266-4af7-a747-616016e1f55d/pptx/scripts/apply_theme.js");

const OUT = process.argv[2] || "deck.pptx";
const EXP = "/home/atrin/Documents/University/Research/allensdk/experiments/";

const THEME = {
  name: "VBN thalamus",
  headFontFace: "Cambria",
  bodyFontFace: "Calibri",
  colors: {
    dk1: "1A1F26", lt1: "FFFFFF", dk2: "16202B", lt2: "F1F3F6",
    accent1: "2A78D6", // LGd
    accent2: "EB6834", // LP
    accent3: "1BAF7A", // VISp
    accent4: "EDA100", // higher visual
    accent5: "008300", // SC/MRN
    accent6: "6250D6", // posterior / other thalamus
    hlink: "2A78D6", folHlink: "6250D6",
  },
};
// Hex values for options that only accept hex, and for colours outside the theme.
const HEX = { ink: "16202B", muted: "5B6573", soft: "B8C2CF", gray: "8A8984", line: "D5DAE1", card: "F1F3F6", MG: "E87BA4", hipp: "E34948" };

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; // 13.333 x 7.5 in
pres.author = "Atrin Hojjat";
pres.title = "Thalamus, choice and arousal in Visual Behavior Neuropixels";
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
const C = pres.SchemeColor;

const REGION = {
  LGd: C.accent1, LP: C.accent2, VISp: C.accent3, "Higher visual": C.accent4,
  "SC/MRN": C.accent5, "Post. thalamus": C.accent6, MG: HEX.MG,
};

// ---------- layouts ----------
pres.defineSlideMaster({
  title: "DARK_TITLE",
  background: { color: C.text2 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.8, y: 1.9, w: 11.7, h: 1.9, fontFace: "Cambria", fontSize: 40, bold: true, color: C.background1, valign: "bottom", align: "left", margin: 0 }, text: "" } },
    { placeholder: { options: { name: "body", type: "body", x: 0.8, y: 4.05, w: 11.7, h: 1.2, fontSize: 20, color: HEX.soft, valign: "top", margin: 0 }, text: "" } },
  ],
});
pres.defineSlideMaster({
  title: "SECTION",
  background: { color: C.text2 },
  objects: [
    { placeholder: { options: { name: "kicker", type: "body", x: 0.8, y: 1.9, w: 11.7, h: 0.5, fontSize: 16, bold: true, color: HEX.soft, margin: 0 }, text: "" } },
    { placeholder: { options: { name: "title", type: "title", x: 0.8, y: 2.45, w: 11.7, h: 1.3, fontFace: "Cambria", fontSize: 40, bold: true, color: C.background1, valign: "top", align: "left", margin: 0 }, text: "" } },
    { placeholder: { options: { name: "body", type: "body", x: 0.8, y: 3.9, w: 8.6, h: 1.4, fontSize: 18, color: HEX.soft, valign: "top", margin: 0 }, text: "" } },
  ],
  slideNumber: { x: 12.3, y: 7.0, w: 0.6, h: 0.3, fontSize: 10, color: HEX.soft, align: "right" },
});
pres.defineSlideMaster({
  title: "CONTENT",
  background: { color: C.background1 },
  margin: [0.5, 0.6, 0.6, 0.6],
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 0.35, w: 12.1, h: 0.85, fontFace: "Cambria", fontSize: 32, bold: true, color: C.text2, valign: "middle", align: "left", margin: 0 }, text: "" } },
    { text: { text: "Thalamus in VBN · three experiments · Atrin Hojjat", options: { x: 0.6, y: 7.0, w: 8, h: 0.3, fontSize: 10, color: HEX.gray, margin: 0 } } },
  ],
  slideNumber: { x: 12.3, y: 7.0, w: 0.45, h: 0.3, fontSize: 10, color: HEX.gray, align: "right" },
});

// ---------- helpers ----------
const SIZES = {}; // filled lazily from PNG headers
const fs = require("fs");
function pngSize(path) {
  if (!SIZES[path]) {
    const b = fs.readFileSync(path);
    SIZES[path] = { w: b.readUInt32BE(16), h: b.readUInt32BE(20) };
  }
  return SIZES[path];
}
function figure(slide, path, box, alt, align = "center") {
  const s = pngSize(path);
  const scale = Math.min(box.w / s.w, box.h / s.h);
  const w = s.w * scale, h = s.h * scale;
  const x = align === "left" ? box.x : box.x + (box.w - w) / 2;
  const y = box.y + (box.h - h) / 2;
  slide.addImage({ path, x, y, w, h, altText: alt, objectName: "figure" });
  return { x, y, w, h };
}
function text(slide, t, o) {
  slide.addText(t, Object.assign({ isTextBox: true, margin: 0, fontSize: 15, color: C.text1, valign: "top" }, o));
}
function bullets(slide, items, o) {
  const runs = items.map((it, i) => {
    const r = typeof it === "string" ? { text: it, options: {} } : it;
    r.options = Object.assign({ bullet: { indent: 16 }, paraSpaceAfter: 6 }, r.options);
    if (i < items.length - 1) r.options.breakLine = true;
    return r;
  });
  text(slide, runs, Object.assign({ fontSize: 15 }, o));
}
function card(slide, x, y, w, h, fill = C.background2, name = "card") {
  slide.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, fill: { color: fill }, line: { color: fill }, rectRadius: 0.08, objectName: name });
}
function chip(slide, label, x, y, color, w) {
  const width = w || Math.max(0.75, 0.12 * label.length + 0.35);
  slide.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w: width, h: 0.34, fill: { color }, line: { color }, rectRadius: 0.17, objectName: "chip " + label });
  text(slide, label, { x, y, w: width, h: 0.34, fontSize: 12, bold: true, color: C.background1, align: "center", valign: "middle" });
  return width;
}
function stat(slide, value, label, x, y, w, color, size = 40) {
  text(slide, value, { x, y, w, h: 0.75, fontSize: size, bold: true, color, fontFace: "Cambria", valign: "bottom" });
  text(slide, label, { x, y: y + 0.8, w, h: 0.75, fontSize: 13, color: HEX.muted });
}
function numberBadge(slide, n, x, y, color) {
  slide.addShape(pres.shapes.OVAL, { x, y, w: 0.5, h: 0.5, fill: { color }, line: { color }, objectName: "badge " + n });
  text(slide, String(n), { x, y, w: 0.5, h: 0.5, fontSize: 16, bold: true, color: C.background1, align: "center", valign: "middle" });
}
function arrow(slide, x, y, w) {
  slide.addShape(pres.shapes.RIGHT_ARROW, { x, y, w, h: 0.32, fill: { color: HEX.line }, line: { color: HEX.line }, objectName: "arrow" });
}
function content(section, title) {
  const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: section });
  s.addText(title, { placeholder: "title" });
  return s;
}
function takeaway(slide, runs, box) {
  card(slide, box.x, box.y, box.w, box.h);
  text(slide, runs, { x: box.x + 0.25, y: box.y + 0.2, w: box.w - 0.5, h: box.h - 0.4, fontSize: 15 });
}

// =====================================================================
// Opening
// =====================================================================
pres.addSection({ title: "Opening" });
{
  const s = pres.addSlide({ masterName: "DARK_TITLE", sectionTitle: "Opening" });
  s.addText("Thalamus, choice and arousal in Visual Behavior Neuropixels", { placeholder: "title" });
  s.addText([{ text: "Three experiments on 16 sessions: lick timing, pupil size and running speed", options: { breakLine: true } }, { text: "Atrin Hojjat · November 2026" }], { placeholder: "body" });
  let x = 0.8;
  for (const [k, col] of Object.entries(REGION)) x += chip(s, k, x, 5.6, col) + 0.15;
  s.addNotes(
    "This talk presents three analyses of the Allen Visual Behavior Neuropixels dataset. Each one asks how thalamic activity relates to one behavioural or state variable: the decision to lick, pupil size, and running speed.\n\n" +
    "The coloured labels are the region colours used in every figure. Blue is LGd, orange is LP, green is primary visual cortex, yellow is the higher visual areas, dark green is the deep superior colliculus with the midbrain reticular nucleus, and purple is posterior thalamus.\n\n" +
    "All results are correlational. None of the experiments manipulates activity."
  );
}
{
  const s = content("Opening", "Three questions and short answers");
  const cols = [
    { n: 1, col: C.accent5, q: "When does the decision to lick appear, relative to the image, visual cortex and thalamus?",
      big: "≈250 ms", lab: "SC/MRN choice signal (half-rise 130 ms) precedes the first lick (387 ms)",
      a: "Visual onset 31–40 ms, change signal 43–55 ms. The choice signal is largest in SC/MRN and appears even without an image change." },
    { n: 2, col: C.accent1, q: "Does thalamic activity track pupil size, and how does it compare with visual cortex?",
      big: "r = 0.14", lab: "LGd vs pupil within the active block (VISp 0.08); 0.20 pooled over blocks",
      a: "LGd couples more strongly than VISp. LGd burst spikes are more frequent when the pupil is small. Pupil does not scale flash responses." },
    { n: 3, col: C.accent2, q: "Is running speed recorded, and does it map onto thalamic firing?",
      big: "57%", lab: "of LGd units fire more when running; LP: 27% more, 35% less",
      a: "Mice run 80% of task time. LGd firing rises with running and survives pupil adjustment. LP units split in both directions." },
  ];
  cols.forEach((c, i) => {
    const x = 0.6 + i * 4.1, y = 1.45, w = 3.85;
    card(s, x, y, w, 5.3);
    numberBadge(s, c.n, x + 0.25, y + 0.25, c.col);
    text(s, c.q, { x: x + 0.9, y: y + 0.22, w: w - 1.1, h: 1.2, fontSize: 13, bold: true, color: C.text2 });
    text(s, c.big, { x: x + 0.25, y: y + 1.55, w: w - 0.5, h: 0.8, fontSize: 36, bold: true, color: c.col, fontFace: "Cambria", valign: "bottom" });
    text(s, c.lab, { x: x + 0.25, y: y + 2.4, w: w - 0.5, h: 0.8, fontSize: 12, color: HEX.muted });
    text(s, c.a, { x: x + 0.25, y: y + 3.25, w: w - 0.5, h: 1.85, fontSize: 14 });
  });
  s.addNotes(
    "These are the three questions and the one-line answers. The rest of the talk shows how each answer was obtained.\n\n" +
    "Experiment 1: after an image change, LGd and V1 respond at about 31 to 34 ms, and a change-specific signal follows at 43 to 55 ms. Information about whether the mouse will lick is largest in SC/MRN, where it reaches half its maximum at about 130 ms, roughly 250 ms before the median first lick at 387 ms.\n\n" +
    "Experiment 2: LGd firing correlates with pupil size more strongly than V1 firing. The headline value of 0.20 pools all task blocks. Within the active block alone LGd is 0.14 and V1 0.08, so the comparison holds, but the pooled number is inflated by differences between blocks.\n\n" +
    "Experiment 3: the mice run most of the time. LGd units mostly increase firing with running; LP has as many units that decrease as units that increase."
  );
}
{
  const s = content("Opening", "Dataset and task");
  text(s, "Change-detection task (active block)", { x: 0.6, y: 1.45, w: 7, h: 0.4, fontSize: 18, bold: true, color: C.text2 });
  // flash sequence
  const seq = ["A", "", "A", "", "A", "", "B", ""];
  let x = 0.6;
  seq.forEach((lab, i) => {
    const isFlash = i % 2 === 0, w = isFlash ? 0.7 : 1.1;
    const fill = lab === "B" ? C.accent1 : isFlash ? C.text2 : C.background2;
    s.addShape(pres.shapes.RECTANGLE, { x, y: 2.0, w, h: 0.7, fill: { color: fill }, line: { color: isFlash ? fill : HEX.line }, objectName: "flash " + i });
    if (lab) text(s, lab, { x, y: 2.0, w, h: 0.7, fontSize: 18, bold: true, color: C.background1, align: "center", valign: "middle" });
    x += w;
  });
  text(s, "Each image 250 ms, then 500 ms gray", { x: 0.6, y: 2.78, w: 3.4, h: 0.3, fontSize: 11, color: HEX.muted });
  text(s, "image change", { x: 4.3, y: 2.78, w: 1.4, h: 0.3, fontSize: 11, color: C.accent1, bold: true });
  bullets(s, [
    "Lick in the response window after a change → water reward (hit); no lick → miss",
    "Catch trials: sham change, a lick is a false alarm",
    "3–5% of repeated flashes are omitted",
  ], { x: 0.6, y: 3.3, w: 6.6, h: 1.6, fontSize: 15 });
  // session structure
  text(s, "One session, in order", { x: 0.6, y: 5.0, w: 7, h: 0.4, fontSize: 18, bold: true, color: C.text2 });
  const blocks = [["Active task ~60 min", 3.0, C.text2], ["Gray 5 min", 1.0, HEX.gray], ["Gabors", 0.9, HEX.gray], ["Flashes", 0.9, HEX.gray], ["Passive replay", 2.6, C.accent6]];
  x = 0.6;
  blocks.forEach(([lab, w, col]) => {
    s.addShape(pres.shapes.RECTANGLE, { x, y: 5.5, w: w - 0.05, h: 0.6, fill: { color: col }, line: { color: col }, objectName: "block " + lab });
    text(s, lab, { x, y: 5.5, w: w - 0.05, h: 0.6, fontSize: 12, bold: true, color: C.background1, align: "center", valign: "middle" });
    x += w;
  });
  text(s, "Not to scale. Passive replay repeats the active images with the lick spout retracted.", { x: 0.6, y: 6.2, w: 8.4, h: 0.3, fontSize: 11, color: HEX.muted });
  // right column
  card(s, 9.0, 1.45, 3.73, 5.05);
  stat(s, "16", "sessions (15 mice), chosen for ≥15 good units in LGd and LP and ≥20 in VISp", 9.25, 1.55, 3.3, C.text2, 44);
  stat(s, "~60 Hz", "pupil area and wheel speed, recorded in every session", 9.25, 3.15, 3.3, C.text2, 36);
  stat(s, "3", "sessions with thalamic histology flags, excluded from thalamic results", 9.25, 4.75, 3.3, C.text2, 36);
  s.addNotes(
    "The dataset is Visual Behavior Neuropixels from the Allen Institute (Bennett et al., Cell 2026). Head-fixed mice on a running wheel watch natural images flashed for 250 ms with 500 ms of gray screen between flashes. When the image identity changes, a lick within the response window earns water.\n\n" +
    "Each session continues after the task: a short gray screen, receptive-field mapping with Gabors, full-field flashes, and a passive replay of the same image sequence with the lick spout withdrawn. The active and passive blocks are useful because the visual input is the same and only engagement differs.\n\n" +
    "I selected the 16 sessions with the best thalamic coverage: at least 15 good units in both LGd and LP and at least 20 in V1. Three of them have histology flags for the thalamic probe, so thalamic results exclude them. Including them changes the results by a few milliseconds or a few hundredths of a correlation."
  );
}
{
  const s = content("Opening", "What was recorded, and what was not");
  const rows = [
    ["LGd", C.accent1, "First-order visual thalamus", "409"],
    ["LP", C.accent2, "Higher-order visual thalamus (mouse pulvinar)", "441"],
    ["MG", HEX.MG, "Auditory thalamus (MGv, MGd, MGm)", "895"],
    ["Post. thalamus", C.accent6, "Posterior and multisensory: SGN, PIL, POL, PoT, PP", "965"],
    ["VISp", C.accent3, "Primary visual cortex", "778"],
    ["Higher visual", C.accent4, "VISl, VISal, VISpm, VISam, …", "3373"],
    ["SC/MRN", C.accent5, "Deep superior colliculus + midbrain reticular nucleus; premotor stand-in (9 sessions)", "116"],
  ];
  text(s, "Units after QC, primary sample (13 sessions, 12 mice)", { x: 0.6, y: 1.4, w: 8, h: 0.35, fontSize: 13, color: HEX.muted });
  rows.forEach(([name, col, desc, n], i) => {
    const y = 1.9 + i * 0.62;
    chip(s, name, 0.6, y + 0.04, col, 1.75);
    text(s, desc, { x: 2.55, y, w: 5.6, h: 0.45, fontSize: 14, valign: "middle" });
    text(s, n, { x: 8.1, y, w: 0.8, h: 0.45, fontSize: 15, bold: true, align: "right", valign: "middle", color: C.text2 });
  });
  card(s, 9.3, 1.4, 3.43, 5.1);
  text(s, "Not recorded", { x: 9.55, y: 1.6, w: 3, h: 0.4, fontSize: 18, bold: true, color: C.text2 });
  bullets(s, [
    { text: "Motor thalamus (VAL, VM)", options: { bold: true } },
    { text: "Somatosensory relay (VPM, VPL)", options: { bold: true } },
    "The question about 'mobility thalamus' cannot be answered with this dataset.",
    "SC/MRN is the closest premotor structure that was recorded.",
  ], { x: 9.55, y: 2.15, w: 3.0, h: 4.1, fontSize: 14 });
  s.addNotes(
    "These are the region groups used in all three experiments, with the number of units that pass quality control in the primary sample.\n\n" +
    "The original question asked about motor thalamus. VAL and VM contain essentially no units anywhere in this dataset, and VPM and VPL are also missing. So the analyses use the thalamic nuclei that were recorded and treat SC/MRN as the premotor comparison.\n\n" +
    "SC/MRN is the weakest group statistically: it is present in only 9 or 10 of the 16 sessions and has 116 units in the primary sample. Its confidence intervals are the widest in every experiment.\n\n" +
    "Quality control is the standard Allen set: quality good, amplitude cutoff below 0.1, presence ratio above 0.9, ISI violations below 0.5."
  );
}
{
  const s = content("Opening", "Shared pipeline and statistics");
  const steps = [
    ["Allen S3", "16 NWB files, ~2.7 GB each"],
    ["Cloud droplet", "Downloaded next to the bucket; blake2b hash check"],
    ["Local cache", "Spikes, pupil, running, licks, trials per session"],
    ["3 analyses", "Run in parallel, one session at a time"],
    ["Reports", "HTML + code + CSV per experiment"],
  ];
  steps.forEach(([h, d], i) => {
    const x = 0.6 + i * 2.5;
    card(s, x, 1.5, 2.1, 1.7);
    text(s, h, { x: x + 0.15, y: 1.65, w: 1.8, h: 0.4, fontSize: 15, bold: true, color: C.text2 });
    text(s, d, { x: x + 0.15, y: 2.2, w: 1.8, h: 1.0, fontSize: 12, color: HEX.muted });
    if (i < steps.length - 1) arrow(s, x + 2.13, 2.2, 0.34);
  });
  const rules = [
    ["Replication unit", "Sessions (or mice), not units. Units in a session are averaged first."],
    ["Uncertainty", "95% percentile bootstrap CIs, resampling sessions or mice."],
    ["Significance per unit", "Circular-shift nulls preserve autocorrelation; Benjamini–Hochberg FDR."],
    ["Clock", "Flash onsets use display-corrected start_time (≈45 ms after the trial clock); LGd responds 23–38 ms later."],
  ];
  rules.forEach(([h, d], i) => {
    const y = 3.65 + i * 0.75;
    numberBadge(s, i + 1, 0.6, y, C.text2);
    text(s, h, { x: 1.3, y: y + 0.02, w: 2.6, h: 0.5, fontSize: 15, bold: true, color: C.text2, valign: "middle" });
    text(s, d, { x: 3.9, y: y + 0.02, w: 8.8, h: 0.5, fontSize: 15, valign: "middle" });
  });
  s.addNotes(
    "The files were downloaded to a cloud machine in the same region as the Allen S3 bucket, where the transfer took minutes instead of hours. The whole run cost about 0.43 US dollars. Every file was checked against the hash in the Allen manifest, then converted to a compact per-session cache.\n\n" +
    "Four rules are shared by all three experiments. First, the unit of replication is the session or the mouse. Thousands of units from 13 sessions are not thousands of independent samples. Second, every number comes with a 95% bootstrap interval over sessions. Third, when a single unit is tested, the null distribution comes from circularly shifting the behavioural trace, which keeps its slow autocorrelation, followed by false-discovery-rate correction. Fourth, the timing check: start_time is the display-corrected flash onset, and LGd responds 23 to 38 ms after it, which confirms that the clock is right."
  );
}

// =====================================================================
// Experiment 1
// =====================================================================
pres.addSection({ title: "Exp 1 · Lick timing" });
{
  const s = pres.addSlide({ masterName: "SECTION", sectionTitle: "Exp 1 · Lick timing" });
  s.addText("Experiment 1", { placeholder: "kicker" });
  s.addText("When does the mouse decide to lick?", { placeholder: "title" });
  s.addText("Compare the time of the image change, the visual responses, thalamic activity and the first lick. 15 sessions, 14 mice.", { placeholder: "body" });
  s.addNotes("The first experiment follows a single trial from the image change to the lick and asks where along that path the decision becomes visible.");
}
{
  const s = content("Exp 1 · Lick timing", "How the lick experiment works");
  const steps = [
    ["Responses", "Align spikes to the change flash in 2 ms bins. Population PSTH per region, hits and misses separately. Onset = first 10 ms above baseline + 3 SD."],
    ["Change signal", "Change-flash response minus the response to the preceding repeated flash on the same trial."],
    ["Decoding", "10 random units per region, causal 50 ms windows. Change vs repeat, and hit vs miss. Shuffle null, 99th percentile."],
    ["Lick side", "Lick-aligned activity after subtracting the predicted flash response. No-change licks: 6,210 spontaneous licks. Reaction-time tertiles."],
  ];
  steps.forEach(([h, d], i) => {
    const x = 0.6 + i * 3.05;
    card(s, x, 1.5, 2.85, 3.0);
    numberBadge(s, i + 1, x + 0.2, 1.7, C.accent5);
    text(s, h, { x: x + 0.85, y: 1.72, w: 1.9, h: 0.45, fontSize: 16, bold: true, color: C.text2, valign: "middle" });
    text(s, d, { x: x + 0.2, y: 2.4, w: 2.45, h: 2.0, fontSize: 13 });
  });
  text(s, "Behaviour on engaged trials (median across 15 sessions)", { x: 0.6, y: 4.8, w: 8, h: 0.35, fontSize: 13, color: HEX.muted });
  stat(s, "0.83", "hit rate (CI 0.81–0.88)", 0.6, 5.1, 2.6, C.text2);
  stat(s, "0.12", "false-alarm rate (0.10–0.24)", 3.65, 5.1, 2.6, C.text2);
  stat(s, "2.03", "d′ (1.60–2.38)", 6.7, 5.1, 2.6, C.text2);
  stat(s, "387 ms", "median first lick after change (342–416)", 9.75, 5.1, 3.0, C.text2);
  s.addNotes(
    "The analysis has four parts.\n\n" +
    "One: change-aligned population responses per region, split by hit and miss. Latency is measured two ways, onset and half-maximum. Because onset depends on how many units are averaged, I also report it with exactly 10 random units per region.\n\n" +
    "Two: the change signal. Each change flash is compared with the repeated flash just before it in the same trial. Their difference is what is specific to the change.\n\n" +
    "Three: decoding. A regularised linear classifier, equivalent to shrinkage LDA, reads 10 units in causal 50 ms windows. It answers two questions: was this the change flash or the repeat, and will the mouse lick on this change or not. The null comes from shuffled labels.\n\n" +
    "Four: the lick side. Activity is aligned to the first lick after subtracting what the flash alone would predict. Spontaneous licks without any change give a test that does not depend on a change. Reaction time is split into tertiles.\n\n" +
    "One session was excluded because the mouse never engaged: 13 hits against 278 misses. The behaviour is typical for this task, with d-prime around 2."
  );
}
{
  const s = content("Exp 1 · Lick timing", "Visual areas respond first; SC/MRN follows");
  figure(s, EXP + "lick_timing/figs/fig2_psth_hit_miss.png", { x: 0.6, y: 1.35, w: 8.3, h: 5.4 }, "Change-aligned population PSTHs per region, hits vs misses vs preceding flash");
  takeaway(s, [
    { text: "Onset with 10 units", options: { bold: true, breakLine: true, color: C.text2 } },
    { text: "LGd 31 ms · VISp 34 · higher visual 37 · LP 40 · SC/MRN 62", options: { breakLine: true } },
    { text: " ", options: { breakLine: true, fontSize: 8 } },
    { text: "Hit vs miss", options: { bold: true, breakLine: true, color: C.text2 } },
    { text: "Cortex responds more on hits. SC/MRN and posterior thalamus respond on hits and barely on misses. The mean LGd and LP responses do not differ.", options: { breakLine: true } },
    { text: " ", options: { breakLine: true, fontSize: 8 } },
    { text: "Change signal", options: { bold: true, breakLine: true, color: C.text2 } },
    { text: "Starts at 43–55 ms in all visual regions. LP reaches half of its peak first (45 ms), because it barely responds to the repeated image." },
  ], { x: 9.15, y: 1.35, w: 3.58, h: 5.4 });
  s.addNotes(
    "Solid lines are hits, dashed lines misses, and gray lines the response to the preceding repeated flash.\n\n" +
    "The order of visual onsets matches the anatomy: LGd and V1 first at about 31 and 34 ms, then the higher visual areas and LP, then SC/MRN at about 62 ms. These are onsets, the first departure from baseline, so they are earlier than the half-maximum latencies in Bennett et al. My half-max values (LGd 41, VISp 39 ms) are close to theirs.\n\n" +
    "The difference between hits and misses depends on the region. In cortex the response is simply larger on hits. In SC/MRN and posterior thalamus the difference is almost all-or-none. In the mean LGd and LP responses there is no stable difference in the first 300 ms.\n\n" +
    "LP is interesting here. Its response to the repeated image is about half of its change response, so its change signal becomes large fastest, even though it does not start first."
  );
}
{
  const s = content("Exp 1 · Lick timing", "Choice information grows largest in SC/MRN");
  figure(s, EXP + "lick_timing/figs/fig4_decoding.png", { x: 0.6, y: 1.35, w: 12.1, h: 4.15 }, "Decoding accuracy over time: change vs repeat and hit vs miss");
  stat(s, "50–70 ms", "change vs repeat decodable in every region (10 units)", 0.6, 5.55, 3.6, C.text2, 30);
  stat(s, "50–60 ms", "hit vs miss rises in LGd and cortex, then stays near 0.6", 4.6, 5.55, 3.6, C.accent1, 30);
  stat(s, "0.74 at 200 ms", "hit vs miss in SC/MRN; half-rise 130 ms (100–170)", 8.6, 5.55, 4.1, C.accent5, 30);
  s.addNotes(
    "Left panel: can 10 units tell the change flash from the repeat? Every region can, within 50 to 70 ms. With 10 ms steps and 50 ms windows, the visual regions cannot be ordered against each other.\n\n" +
    "Right panel: can the same 10 units tell whether the mouse will lick on this change? Hit-versus-miss decoding is slightly above chance even before the change, at 0.51 to 0.55, which reflects slow state differences between hit and miss trials. Relative to that baseline, the information rises at 50 to 60 ms in LGd and visual cortex and then stays near 0.6. In SC/MRN it keeps growing and reaches 0.74 at 200 ms, with a half-rise at 130 ms. That is well before the earliest licks at about 270 ms and matches the 123 ms midbrain lick-decoding latency in Bennett et al.\n\n" +
    "The second rise after 350 ms in all regions coincides with licking and reward."
  );
}
{
  const s = content("Exp 1 · Lick timing", "SC/MRN predicts licks without any change");
  figure(s, EXP + "lick_timing/figs/fig5b_flash_lick.png", { x: 0.6, y: 1.35, w: 8.4, h: 5.4 }, "Repeated flashes followed by a lick vs flashes with no lick");
  takeaway(s, [
    { text: "Test", options: { bold: true, breakLine: true, color: C.text2 } },
    { text: "3,650 repeated flashes followed by a lick vs 11,824 flashes with no lick. No image change on either.", options: { breakLine: true } },
    { text: " ", options: { breakLine: true, fontSize: 8 } },
    { text: "Result", options: { bold: true, breakLine: true, color: C.text2 } },
    { text: "SC/MRN decoding rises at 60 ms and reaches 0.68 at 150 ms. Posterior thalamus 0.59. LGd, LP, VISp ≤ 0.56.", options: { breakLine: true } },
    { text: " ", options: { breakLine: true, fontSize: 8 } },
    { text: "Reading", options: { bold: true, breakLine: true, color: C.text2 } },
    { text: "The signal is a larger response to whichever flash the mouse acts on, not a change detector and not a slow motor ramp." },
  ], { x: 9.2, y: 1.35, w: 3.53, h: 5.4 });
  s.addNotes(
    "This is the cleanest test in the experiment. Catch-trial false alarms are too rare, only 66 in total, but spontaneous licks during repeated images are common: 6,210 of them, most aborting the trial. They come about 350 ms after a flash, close to the hit reaction time, so they behave like false alarms to repeated flashes.\n\n" +
    "I compared repeated flashes that were followed by a lick with repeated flashes that were not. Nothing changes on screen in either case. SC/MRN and posterior thalamus still respond more strongly to the flashes the mouse will lick to, from 60 to 70 ms after the flash. The visual regions carry little of this.\n\n" +
    "So the SC/MRN signal does not need an image change. It looks like a flash-evoked response that is larger when a lick follows. Figure 7 in the report supports this: aligned to the change, the reaction-time tertiles overlap; aligned to the lick, the rise moves earlier for slow trials. That comparison has wide intervals, so I treat it as supporting, not decisive.\n\n" +
    "Pre-flash accuracy is slightly above chance in every region, so licks are more likely in some brain states than others."
  );
}
{
  const s = content("Exp 1 · Lick timing", "From change to lick: the measured cascade");
  figure(s, EXP + "lick_timing/figs/fig8_cascade.png", { x: 0.6, y: 1.3, w: 7.4, h: 5.55 }, "Timeline of measured events from change to lick", "left");
  const items = [
    ["31–40 ms", "Visual onset: LGd, VISp, then higher visual, LP", C.accent1],
    ["43–55 ms", "Change-specific signal in all visual regions", C.accent3],
    ["50–60 ms", "Hit/miss information in LGd and cortex", C.accent4],
    ["62 ms", "SC/MRN visual onset", C.accent5],
    ["130 ms", "SC/MRN choice signal at half-rise", C.accent5],
    ["387 ms", "First lick; reward ≈10 ms later", C.text2],
  ];
  items.forEach(([t, d, col], i) => {
    const y = 1.45 + i * 0.88;
    text(s, t, { x: 8.3, y, w: 1.75, h: 0.6, fontSize: 22, bold: true, color: col, fontFace: "Cambria", valign: "middle" });
    text(s, d, { x: 10.1, y, w: 2.65, h: 0.6, fontSize: 13, valign: "middle" });
  });
  s.addNotes(
    "This figure collects every latency from the experiment on one time axis. The open diamonds are the reference values from Bennett et al.\n\n" +
    "Read from top to bottom: the image appears, LGd and V1 respond at about 31 and 34 ms, a change-specific signal appears at 43 to 55 ms, hit-or-miss information is present in LGd and cortex from 50 to 60 ms, SC/MRN responds at about 62 ms, and its choice signal reaches half its rise at about 130 ms. The first lick comes at 387 ms.\n\n" +
    "Two points of disagreement with the dataset paper. First, they report LP as the earliest region for change decoding, at about 51 ms. Here LP's change decoding is at 50 ms, tied with cortex. At this resolution, with 10 units and 50 ms windows, the regions cannot be ordered. LP's change signal does reach half-maximum first in the PSTHs. Second, my median lick is 387 ms against their 424 ms, probably because of session selection, the trial filters, and the lick sensor leading the frame clock by about 9 ms.\n\n" +
    "Visual latency does not predict reaction time: slow-minus-fast onset differences are within plus or minus 4 ms in every region."
  );
}

// =====================================================================
// Experiment 2
// =====================================================================
pres.addSection({ title: "Exp 2 · Pupil" });
{
  const s = pres.addSlide({ masterName: "SECTION", sectionTitle: "Exp 2 · Pupil" });
  s.addText("Experiment 2", { placeholder: "kicker" });
  s.addText("Does thalamic activity track pupil size?", { placeholder: "title" });
  s.addText("Pupil size as an index of arousal, compared across thalamus and visual cortex. 13 sessions, 12 mice.", { placeholder: "body" });
  s.addNotes("Pupil size is a standard readout of arousal and noradrenergic tone. The second experiment asks which thalamic nuclei follow it, how closely, and whether the thalamic firing mode changes with it.");
}
{
  const s = content("Exp 2 · Pupil", "How the pupil experiment works");
  const steps = [
    ["Clean pupil", "Drop blinks and outliers (>6 robust SD), bridge gaps ≤0.5 s, 1 Hz low-pass, z-score per session"],
    ["Bin", "Spike counts and pupil in 1-s bins; active, spontaneous and passive blocks"],
    ["Correlate", "Pearson r per unit with pupil and with its derivative (dilation)"],
    ["Test", "199 circular shifts per unit, then BH FDR"],
  ];
  steps.forEach(([h, d], i) => {
    const x = 0.6 + i * 3.05;
    card(s, x, 1.5, 2.85, 2.35);
    numberBadge(s, i + 1, x + 0.2, 1.7, C.accent1);
    text(s, h, { x: x + 0.85, y: 1.72, w: 1.9, h: 0.45, fontSize: 16, bold: true, color: C.text2, valign: "middle" });
    text(s, d, { x: x + 0.2, y: 2.35, w: 2.45, h: 1.4, fontSize: 13 });
  });
  text(s, "Controls and follow-ups", { x: 0.6, y: 4.15, w: 6, h: 0.4, fontSize: 18, bold: true, color: C.text2 });
  const extra = [
    ["Running", "Stationary bins only (<2 cm/s), and partial r after regressing out speed, speed² and block"],
    ["Timing", "Population correlation at lags of ±10 s; peak lag per session"],
    ["Bursts", "Lu et al. 1992 rule: ≥100 ms silence, then spikes ≤4 ms apart. LGd and LP only"],
    ["Flash gain", "Does pupil add an offset to, or scale, image responses? Cross-validated models"],
  ];
  extra.forEach(([h, d], i) => {
    const x = 0.6 + (i % 2) * 6.15, y = 4.7 + Math.floor(i / 2) * 1.0;
    text(s, h, { x, y, w: 1.5, h: 0.8, fontSize: 15, bold: true, color: C.accent1 });
    text(s, d, { x: x + 1.5, y, w: 4.45, h: 0.8, fontSize: 14 });
  });
  s.addNotes(
    "The pupil trace is cleaned first: blinks and implausible values are removed, short gaps are interpolated, and the trace is low-pass filtered at 1 Hz and z-scored per session. Pupil area is an image measure, not a calibrated diameter.\n\n" +
    "Spikes and pupil are both averaged in 1-second bins. For each unit I compute the correlation with pupil size and with its derivative, which separates dilation from constriction.\n\n" +
    "Significance per unit uses a circular-shift null: the pupil trace is rotated in time within each block, which keeps its slow structure but breaks its alignment with the spikes.\n\n" +
    "Running is the main confound, because running dilates the pupil and also changes thalamic firing. Two controls address it: restricting to stationary bins, and partial correlation with speed regressed out.\n\n" +
    "Bursts use the classic criterion from cat LGN: at least 100 ms of silence followed by spikes less than 4 ms apart. That approximates T-type calcium bursts from spike times alone."
  );
}
{
  const s = content("Exp 2 · Pupil", "LGd tracks pupil more strongly than V1");
  figure(s, EXP + "pupil_thalamus/results/01_region_summary.png", { x: 0.6, y: 1.3, w: 12.1, h: 3.95 }, "Per-region pupil coupling: session median r, significant fractions, peak lag");
  const st = [
    ["0.20", "LGd, pooled over blocks (0.15–0.25)", C.accent1],
    ["0.18", "LP, pooled (0.15–0.21)", C.accent2],
    ["0.13", "VISp, pooled (0.08–0.19)", C.accent3],
    ["40%", "LGd units significantly positive (FDR < 0.05)", C.accent1],
  ];
  st.forEach(([v, l, col], i) => stat(s, v, l, 0.6 + i * 3.05, 5.2, 2.85, col, 32));
  s.addNotes(
    "Each dot is a session. The large markers are means across sessions with bootstrap intervals.\n\n" +
    "Pooled across the active, spontaneous and passive blocks, the median unit correlation is 0.20 in LGd and 0.18 in LP, against 0.13 in V1 and 0.08 in the higher visual areas. The paired difference LGd minus V1 is 0.067, with an interval from 0.001 to 0.127, so it is only just above zero. About 40% of LGd units are significantly positively coupled.\n\n" +
    "SC/MRN is the exception: its mean is slightly negative and its interval includes zero.\n\n" +
    "These pooled values need a caveat, on the next slide."
  );
}
{
  const s = content("Exp 2 · Pupil", "Pooled r overstates coupling within a block");
  figure(s, EXP + "pupil_thalamus/results/04_controls.png", { x: 0.6, y: 1.3, w: 6.5, h: 3.2 }, "Raw, stationary and running-adjusted pupil coupling per block");
  // small table of within-block values (mean session median r)
  const hdr = { bold: true, color: C.background1, fill: { color: C.text2 }, fontSize: 12 };
  const rows = [
    [{ text: "Mean r", options: hdr }, { text: "Pooled", options: hdr }, { text: "Active", options: hdr }, { text: "Passive", options: hdr }, { text: "Gray", options: hdr }],
    ["LGd", "0.20", "0.14", "0.12", "0.03"],
    ["LP", "0.18", "0.07", "0.08", "0.05"],
    ["VISp", "0.13", "0.08", "0.05", "0.00"],
    ["LGd, run-adjusted", "0.08", "0.12", "0.04", "0.00"],
    ["LP, run-adjusted", "0.07", "0.08", "0.04", "0.01"],
  ];
  s.addTable(rows, { x: 7.3, y: 1.35, w: 5.43, colW: [1.71, 0.93, 0.93, 0.93, 0.93], fontSize: 13, color: C.text1, border: { type: "solid", pt: 0.5, color: HEX.line }, rowH: 0.45, valign: "middle" });
  bullets(s, [
    { text: "Pupil size and firing both differ between blocks, so pooling adds between-block covariation to the headline r.", options: {} },
    { text: "Within the active block, LGd (0.14) still exceeds VISp (0.08). LP does not (0.07).", options: {} },
    { text: "Regressing out running barely changes active-block LGd (0.14 → 0.12). The larger pooled drop (0.20 → 0.08) comes mostly from the block terms in the regression.", options: {} },
  ], { x: 0.6, y: 4.75, w: 12.1, h: 2.0, fontSize: 15 });
  s.addNotes(
    "This slide corrects how the first summary of this experiment was phrased.\n\n" +
    "The headline correlations pool all three blocks. Pupil size and firing rates both differ between the active task, the gray screen and the passive replay, so part of the pooled correlation is simply 'both were higher in one block than another'. The table gives the same statistic computed within each block.\n\n" +
    "Within the active block, LGd is 0.14 against 0.08 in V1, so LGd still couples more strongly than V1. LP drops to 0.07, the same as V1. So the statement that holds within blocks is about LGd, not about visual thalamus in general.\n\n" +
    "The first summary also said that much of the coupling runs through running, because the running-adjusted pooled value falls from 0.20 to 0.08. That adjustment also removes block indicators. Within the active block alone, removing running changes LGd only from 0.14 to 0.12. In the passive block the drop is larger, 0.12 to 0.04. So running explains part of the coupling in passive viewing and little of it during the task.\n\n" +
    "These within-block values were computed from the experiment's own summary table, results/session_coupling_summary.csv."
  );
}
{
  const s = content("Exp 2 · Pupil", "Firing leads pupil by about one second");
  figure(s, EXP + "pupil_thalamus/results/05_timing.png", { x: 0.6, y: 1.3, w: 12.1, h: 3.3 }, "Population correlation with pupil at lags of ±10 s");
  stat(s, "1.3 s", "LP peak lag (1.0–1.7), the tightest thalamic estimate", 0.6, 4.75, 3.7, C.accent2, 34);
  stat(s, "1.5 s", "higher visual areas (1.2–2.0)", 4.6, 4.75, 3.0, C.accent4, 34);
  stat(s, "1.1 s", "LGd, wide interval (−0.4 to 2.8)", 7.9, 4.75, 3.0, C.accent1, 34);
  text(s, "1-s bins: most peaks sit at the first positive lag bin. This is a coarse lead, not a measured delay, and not evidence that thalamus drives the pupil.", { x: 0.6, y: 6.25, w: 12.1, h: 0.55, fontSize: 14, italic: true, color: HEX.muted });
  s.addNotes(
    "At a positive lag, firing now is correlated with pupil size later. In the active and passive blocks all four regions peak at about one second, which is the first positive bin. In the spontaneous gray-screen block LP's curve is broader and peaks highest.\n\n" +
    "Across sessions LP's peak lag is 1.3 s with a fairly tight interval, the higher visual areas 1.5 s, and LGd 1.1 s with a wide interval.\n\n" +
    "The pupil is a slow, filtered readout of arousal, so most neural arousal signals are expected to lead it by about a second. The result is consistent with that. It does not show that LP causes dilation, and it does not order the regions, because they all peak at the same bin. Finer bins would be needed to measure delays."
  );
}
{
  const s = content("Exp 2 · Pupil", "Small pupil, more burst spikes in LGd");
  figure(s, EXP + "pupil_thalamus/results/06_bursts.png", { x: 0.6, y: 1.3, w: 7.6, h: 2.75 }, "Burst-spike fraction by pupil size and by pupil phase", "left");
  takeaway(s, [
    { text: "Burst fraction, large minus small pupil", options: { bold: true, breakLine: true, color: C.text2 } },
    { text: "LGd −1.5 pp (−2.0 to −1.1); 3.4% → 1.9%", options: { breakLine: true } },
    { text: "LP −1.2 pp (−1.7 to −0.8)", options: { breakLine: true } },
    { text: " ", options: { breakLine: true, fontSize: 8 } },
    { text: "Constriction minus dilation", options: { bold: true, breakLine: true, color: C.text2 } },
    { text: "LGd +0.9 pp (0.45 to 1.45); LP +0.2 pp", options: { breakLine: true } },
    { text: " ", options: { breakLine: true, fontSize: 8 } },
    { text: "Same direction as Crombie et al. 2024 in an independent mouse dLGN dataset." },
  ], { x: 8.5, y: 1.3, w: 4.23, h: 3.4 });
  text(s, "Flash responses", { x: 0.6, y: 4.4, w: 6, h: 0.4, fontSize: 18, bold: true, color: C.text2 });
  bullets(s, [
    "Pupil slope of the flash-evoked response: every region's interval includes zero (e.g. LGd 0.08, −0.50 to 0.59 spikes/s per z).",
    "Additive and multiplicative gain models predict held-out flashes equally well.",
    "Bursts are detected but not typed: the analysis keeps only the fraction of burst spikes, not per-burst events.",
  ], { x: 0.6, y: 4.9, w: 12.1, h: 1.9, fontSize: 15 });
  s.addNotes(
    "Thalamic relay cells fire in two modes. In tonic mode they fire single spikes. When hyperpolarised, T-type calcium channels de-inactivate and the cell fires a burst. Low arousal favours bursting.\n\n" +
    "The data agree. In LGd, 3.4% of spikes are in bursts when the pupil is in its smallest third, against 1.9% in its largest third. Bursts are also slightly more common while the pupil is constricting than while it dilates. LP shows the size effect but only a small phase effect.\n\n" +
    "The flash-response analysis is a null result: pupil size does not measurably scale the response to individual image flashes in any region.\n\n" +
    "One limitation matters for the next step. The burst detection only counts burst spikes. It does not keep individual bursts, so it cannot describe burst types: how many spikes, how the intervals evolve, how long the silence before and after is. That is the follow-up I propose at the end."
  );
}

// =====================================================================
// Experiment 3
// =====================================================================
pres.addSection({ title: "Exp 3 · Running" });
{
  const s = pres.addSlide({ masterName: "SECTION", sectionTitle: "Exp 3 · Running" });
  s.addText("Experiment 3", { placeholder: "kicker" });
  s.addText("Does running speed map onto thalamic firing?", { placeholder: "title" });
  s.addText("Wheel speed against firing in each region, with pupil as a covariate. 16 sessions for behaviour, 13 for neural results.", { placeholder: "body" });
  s.addNotes("The third experiment asks whether locomotion, measured as wheel speed, is reflected in thalamic firing, and whether that survives controlling for arousal.");
}
{
  const s = content("Exp 3 · Running", "How the running experiment works");
  const steps = [
    ["Speed", "Forward wheel speed at 60 Hz, 1-s bins. Running ≥5 cm/s, stationary <1 cm/s"],
    ["Coupling", "Per-unit correlation with speed; modulation index (run − still)/(run + still)"],
    ["Test", "999 circular shifts within block, BH FDR per session and block"],
    ["Controls", "Partial r with pupil regressed out; onsets and offsets of running bouts"],
  ];
  steps.forEach(([h, d], i) => {
    const x = 0.6 + i * 3.05;
    card(s, x, 1.5, 2.85, 2.35);
    numberBadge(s, i + 1, x + 0.2, 1.7, C.accent2);
    text(s, h, { x: x + 0.85, y: 1.72, w: 1.9, h: 0.45, fontSize: 16, bold: true, color: C.text2, valign: "middle" });
    text(s, d, { x: x + 0.2, y: 2.35, w: 2.45, h: 1.4, fontSize: 13 });
  });
  text(s, "Behaviour (16 sessions, 15 mice)", { x: 0.6, y: 4.15, w: 8, h: 0.4, fontSize: 18, bold: true, color: C.text2 });
  stat(s, "80%", "of active-task time spent running (65–91%)", 0.6, 4.55, 3.7, C.accent2, 40);
  stat(s, "−16.7 cm/s", "speed in seconds with a lick vs without (−22.9 to −10.7)", 4.6, 4.55, 4.0, C.accent2, 40);
  stat(s, "+5.6 pp", "running fraction when engaged vs disengaged (0.9–11.4)", 8.9, 4.55, 3.8, C.accent2, 40);
  s.addNotes(
    "Wheel speed is recorded at 60 Hz in every session. Backward wheel movement is set to zero, so this is forward speed. Firing and speed are binned at 1 second.\n\n" +
    "Each unit gets two measures. The correlation uses all speeds. The modulation index compares the running and stationary extremes only. Significance again comes from circular shifts and FDR correction.\n\n" +
    "Two controls: partial correlation with pupil area regressed out, to separate running from general arousal, and alignment to the start and end of running bouts.\n\n" +
    "Behaviourally these mice run most of the time, 80% of the active task. They slow down when they lick, by about 17 cm/s, so running and licking are linked, and the direction of that link is not established. The large running fraction also means stationary samples are scarce in some sessions."
  );
}
{
  const s = content("Exp 3 · Running", "LGd rises with running; LP splits both ways");
  figure(s, EXP + "running_thalamus/results/main_summary.png", { x: 0.6, y: 1.3, w: 12.1, h: 4.1 }, "Running modulation index, fraction of significant units by sign, and activity around run onset");
  stat(s, "+0.13", "LGd modulation index (0.08–0.19)", 0.6, 5.3, 2.8, C.accent1, 32);
  stat(s, "57% / 9%", "LGd units positive / negative", 3.55, 5.3, 2.8, C.accent1, 32);
  stat(s, "27% / 35%", "LP units positive / negative; net index 0.00", 6.5, 5.3, 3.0, C.accent2, 32);
  stat(s, "+0.10", "VISp index (0.04–0.16), weaker than LGd", 9.75, 5.3, 2.95, C.accent3, 32);
  s.addNotes(
    "Left: the running modulation index per region. LGd shows the clearest increase, +0.13, and V1 follows with +0.10. LP's mean is zero.\n\n" +
    "Middle: the fractions of significantly positive and negative units. This explains LP. It is not unmodulated: 27% of its units increase with running and 35% decrease, so the averages cancel. Posterior thalamus leans negative, 44% of units. SC/MRN has both signs and the largest absolute correlations.\n\n" +
    "Right: population activity around the moment speed crosses 5 cm/s. Most regions increase around the crossing, with LGd and V1 staying elevated during the run.\n\n" +
    "The LGd result agrees with earlier reports of locomotion effects in mouse dLGN, for example Erisken et al. 2014."
  );
}
{
  const s = content("Exp 3 · Running", "LGd running signal survives pupil control");
  figure(s, EXP + "running_thalamus/results/pupil_adjustment.png", { x: 0.6, y: 1.3, w: 12.1, h: 3.95 }, "Raw vs pupil-adjusted running coupling per region");
  stat(s, "0.086", "LGd partial r after pupil (0.053–0.115)", 0.6, 5.25, 3.0, C.accent1, 32);
  stat(s, "87%", "of LGd's absolute coupling retained", 3.75, 5.25, 2.8, C.accent1, 32);
  stat(s, "105%", "of LP's absolute coupling retained; its mean stays near zero", 6.7, 5.25, 3.2, C.accent2, 32);
  stat(s, "0.31", "SC/MRN median |r|, the largest of any region", 10.05, 5.25, 2.65, C.accent5, 32);
  s.addNotes(
    "Running and pupil dilation go together, so a running correlation could be an arousal correlation. Here both firing and speed have pupil area regressed out.\n\n" +
    "LGd keeps most of its coupling: partial correlation 0.086, and 87% of its absolute coupling magnitude remains.\n\n" +
    "One correction to the earlier summary, which said LP's coupling goes to zero. LP's mean correlation was already near zero before adjustment, because positive and negative units cancel. Its absolute coupling is fully retained, 105%. So LP's running coupling is as strong as before; it is mixed in sign.\n\n" +
    "Together with experiment 2, this suggests that in LGd running and pupil each carry some independent signal. The two experiments use different statistics, so I would not compare the percentages directly.\n\n" +
    "SC/MRN has the strongest coupling of all, a median absolute correlation of 0.31, but from only 9 sessions."
  );
}
{
  const s = content("Exp 3 · Running", "Activity rises before speed crosses 5 cm/s");
  figure(s, EXP + "running_thalamus/results/onset_traces.png", { x: 0.6, y: 1.25, w: 5.2, h: 5.6 }, "Population firing and wheel speed around locomotion onsets", "left");
  text(s, "First 10% population change, relative to the 5 cm/s crossing (985 onsets, 12 sessions)", { x: 6.1, y: 1.35, w: 6.6, h: 0.6, fontSize: 13, color: HEX.muted });
  const hdr = { bold: true, color: C.background1, fill: { color: C.text2 }, fontSize: 13 };
  const rows = [
    [{ text: "Region", options: hdr }, { text: "Crossing (s)", options: hdr }, { text: "95% CI", options: hdr }],
    ["VISp", "−0.75", "−1.65 to −0.55"],
    ["Higher visual", "−0.75", "−1.05 to −0.55"],
    ["LGd", "−0.55", "−0.85 to −0.35"],
    ["LP", "−0.55", "−0.75 to −0.25"],
    ["SC/MRN (8 sessions)", "−0.55", "−1.95 to −0.35"],
    ["Posterior thalamus", "−0.35", "−0.85 to −0.25"],
    ["Hippocampus", "−0.15", "−0.55 to −0.15"],
  ];
  s.addTable(rows, { x: 6.1, y: 2.0, w: 6.6, colW: [2.8, 1.6, 2.2], fontSize: 13, color: C.text1, border: { type: "solid", pt: 0.5, color: HEX.line }, rowH: 0.38, valign: "middle" });
  bullets(s, [
    "The wheel starts to accelerate before the 5 cm/s crossing, so these leads are not leads over movement onset.",
    "SC/MRN's active-block trace rises from about −1.5 s, but from 4 sessions.",
  ], { x: 6.1, y: 5.3, w: 6.6, h: 1.5, fontSize: 14 });
  s.addNotes(
    "Each panel shows population firing aligned to the moment speed crosses 5 cm/s, after at least 2 seconds of standing still. The bottom-right panel is the wheel speed itself on the same bouts.\n\n" +
    "Almost every region crosses a 10% change about half a second before the threshold crossing: V1 and higher visual areas at about −0.75 s, LGd, LP and SC/MRN at about −0.55 s.\n\n" +
    "Another correction to the earlier summary, which said SC/MRN ramps 1 to 1.5 s before running and LGd and cortex rise right at onset. The table in the report shows that LGd and cortex also cross about 0.5 to 0.75 s early. The earlier SC/MRN rise is visible in the active-block trace, but that trace has 4 sessions and the interval runs to −1.95 s.\n\n" +
    "The wheel trace shows why these are not motor-command latencies: speed is already rising before it reaches 5 cm/s. The report treats these times as descriptive."
  );
}

// =====================================================================
// Synthesis
// =====================================================================
pres.addSection({ title: "Synthesis" });
{
  const s = content("Synthesis", "Two groups of regions, two kinds of signal");
  const hdr = { bold: true, color: C.background1, fill: { color: C.text2 }, fontSize: 14 };
  const cell = (t, o = {}) => ({ text: t, options: Object.assign({ fontSize: 13 }, o) });
  const reg = (t, col) => ({ text: t, options: { bold: true, color: C.background1, fill: { color: col }, fontSize: 14 } });
  const rows = [
    [{ text: "Region", options: hdr }, { text: "Lick decision (Exp 1)", options: hdr }, { text: "Pupil (Exp 2)", options: hdr }, { text: "Running (Exp 3)", options: hdr }],
    [reg("LGd", C.accent1), cell("Onset 31 ms; hit/miss decodable from the population pattern, no mean difference"), cell("Strongest within-block coupling (0.14 active); more bursts with small pupil"), cell("Increases (57% units +); survives pupil adjustment")],
    [reg("LP", C.accent2), cell("Change signal reaches half-max first (45 ms); little lick signal"), cell("0.07 within active block; peak lag 1.3 s"), cell("Mixed: 27% +, 35% −; net zero")],
    [reg("VISp", C.accent3), cell("Onset 34 ms; larger response on hits from 55 ms"), cell("0.08 within active block"), cell("Increases, weaker than LGd")],
    [reg("SC/MRN", C.accent5), cell("Largest choice signal (0.74); also before spontaneous licks"), cell("No positive coupling (−0.10, CI includes 0)"), cell("Strongest |r| (0.31), both signs")],
    [reg("Post. thal.", C.accent6), cell("Choice signal like SC/MRN, smaller (0.59)"), cell("Weak (0.10 pooled)"), cell("Leans negative (44% −)")],
  ];
  s.addTable(rows, { x: 0.6, y: 1.4, w: 12.1, colW: [1.7, 3.6, 3.4, 3.4], color: C.text1, border: { type: "solid", pt: 0.5, color: HEX.line }, rowH: [0.45, 0.72, 0.72, 0.6, 0.72, 0.6], valign: "middle" });
  takeaway(s, [
    { text: "Interpretation: ", options: { bold: true, color: C.text2 } },
    { text: "LGd and the visual areas follow the stimulus and the animal's state. SC/MRN and posterior thalamus carry the choice to act. LP is the least uniform region: strong change signal, mixed running signs." },
  ], { x: 0.6, y: 5.55, w: 12.1, h: 1.2 });
  s.addNotes(
    "This table puts the three experiments side by side, one row per region.\n\n" +
    "A pattern emerges. LGd and visual cortex respond first and most reliably to the image, and their activity follows arousal and locomotion. SC/MRN and posterior thalamus respond later and weakly to the image, but they carry most of the information about whether the mouse will act, including before spontaneous licks.\n\n" +
    "LP does not fit either group cleanly. It has the fastest-growing change signal, a mixed-sign running signal, and an arousal signal that is weak within blocks.\n\n" +
    "This division is an interpretation of correlations across three separate analyses, not a tested model."
  );
}
{
  const s = content("Synthesis", "Limits on what these data can show");
  const lim = [
    ["Correlational", "No manipulation. Running, licking, pupil, reward and time all covary."],
    ["No motor thalamus", "VAL/VM and VPM/VPL were not recorded. SC/MRN is a stand-in, present in 8–10 sessions."],
    ["Coarse time for state", "Pupil and running use 1-s bins; they cannot resolve delays shorter than a second."],
    ["Pooling across blocks", "Pooled pupil correlations include between-block differences; within-block values are lower."],
    ["Spike sorting", "Late burst spikes can be missed, and the ISI-violation QC may drop the burstiest units."],
    ["Session selection", "Sessions were picked for thalamic coverage, not for behaviour or SC/MRN."],
  ];
  lim.forEach(([h, d], i) => {
    const col = i % 2, row = Math.floor(i / 2);
    const x = 0.6 + col * 6.15, y = 1.5 + row * 1.75;
    card(s, x, y, 5.95, 1.55);
    text(s, h, { x: x + 0.25, y: y + 0.18, w: 5.45, h: 0.4, fontSize: 17, bold: true, color: C.text2 });
    text(s, d, { x: x + 0.25, y: y + 0.65, w: 5.45, h: 0.8, fontSize: 14 });
  });
  s.addNotes(
    "These are the limits that apply across the three experiments.\n\n" +
    "Everything is correlational. In particular, running, licking, pupil and reward are all linked, and regression can only remove linear relations with the measured covariates.\n\n" +
    "Motor thalamus is missing from the dataset. SC/MRN is the best available substitute and has the fewest sessions.\n\n" +
    "The state analyses use 1-second bins, so they can say that firing leads the pupil by about a second, not by how much exactly.\n\n" +
    "Spike sorting can lose the later, smaller spikes of a burst, and the ISI-violation criterion may remove the units that burst most. Both would make burst fractions conservative."
  );
}
{
  const s = content("Synthesis", "Proposed next steps");
  const nx = [
    ["Burst types", C.accent1, "Keep every burst as an event: pre-burst silence, trigger (spontaneous, flash on, flash off), spikes per burst, ISI progression, post-burst silence, inter-burst interval. Set thresholds per region from ISI return maps. Pilot on Visual Coding session 715093703, then rerun on the 16 VBN sessions."],
    ["SC/MRN decision signal", C.accent5, "Test change-locked vs lick-locked timing with more SC/MRN sessions; the current tertile comparison has overlapping intervals."],
    ["Finer state timing", C.accent2, "Repeat the pupil and running lags with 100 ms bins and within-block statistics only."],
    ["LP subdivisions", C.accent2, "Split LP by CCF position into colliculus-recipient and cortex-recipient parts and repeat the change and running analyses."],
  ];
  nx.forEach(([h, col, d], i) => {
    const y = 1.45 + i * 1.33;
    numberBadge(s, i + 1, 0.6, y + 0.05, col);
    text(s, h, { x: 1.3, y: y + 0.05, w: 3.0, h: 0.5, fontSize: 17, bold: true, color: C.text2, valign: "middle" });
    text(s, d, { x: 4.3, y: y + 0.05, w: 8.4, h: 1.15, fontSize: 14 });
  });
  s.addNotes(
    "The first next step is the one I care most about. Detecting bursts is not enough; the question is what kind of bursts these are. That means keeping each burst as an event with its features: how long the cell was silent before it, what triggered it, how many spikes it has, how the intervals between its spikes change, and how it ends. With those features bursts can be classified and the classes compared against pupil, running and the task. The thresholds should be set per region from ISI return maps rather than taken from cat LGN. Spike times for the 16 sessions are not stored locally, so the plan is a pilot on a local Visual Coding session with LGd and LP, then a rerun on the cloud machine.\n\n" +
    "The second is to settle whether the SC/MRN signal is locked to the stimulus or to the lick, using more sessions with SC/MRN coverage.\n\n" +
    "The third is to measure the pupil and running lags properly, with finer bins and within-block statistics.\n\n" +
    "The fourth is to split LP into its subdivisions, since its mixed signs may come from mixing two populations."
  );
}

// =====================================================================
// Backup
// =====================================================================
pres.addSection({ title: "Backup" });
{
  const s = content("Backup", "Backup: statistical details");
  const hdr = { bold: true, color: C.background1, fill: { color: C.text2 }, fontSize: 13 };
  const rows = [
    [{ text: "", options: hdr }, { text: "Lick timing", options: hdr }, { text: "Pupil", options: hdr }, { text: "Running", options: hdr }],
    ["Sessions (mice)", "15 (14); thalamus 12 (11)", "13 (12)", "13 (12); behaviour 16 (15)"],
    ["Time base", "2 ms PSTH bins; 50 ms decoding windows, 10 ms steps", "1-s bins; pupil low-passed at 1 Hz", "1-s bins; 100 ms for onset traces"],
    ["Main statistic", "Onset, half-max, decoding accuracy", "Pearson r per unit, session median", "Pearson r, modulation index"],
    ["Null", "Label shuffle, 25 reruns, 99th percentile", "199 circular shifts per unit, BH FDR", "999 circular shifts per unit, BH FDR"],
    ["CI", "Session bootstrap, 5,000 (medians) or 2,000 (curves)", "Session bootstrap, 3,000", "Mouse-cluster bootstrap, 2,000"],
    ["Classifier", "Ridge least squares (≈ shrinkage LDA), 5-fold CV, classes balanced", "—", "—"],
  ];
  s.addTable(rows, { x: 0.6, y: 1.45, w: 12.1, colW: [2.0, 3.6, 3.2, 3.3], fontSize: 13, color: C.text1, border: { type: "solid", pt: 0.5, color: HEX.line }, rowH: 0.62, valign: "middle" });
  s.addNotes("Reference slide for questions about methods. The full methods sections are in each experiment's report.html.");
}
{
  const s = content("Backup", "Backup: where everything is");
  const rows = [
    ["Experiment 1", "allensdk/experiments/lick_timing/", "report.html · code/analyze.py, decode.py, flash_lick.py, figures.py · results/*.csv"],
    ["Experiment 2", "allensdk/experiments/pupil_thalamus/", "report.html · code/analyze.py (rewritten for readability; same outputs) · results/"],
    ["Experiment 3", "allensdk/experiments/running_thalamus/", "report.html · code/analyze.py, transition_speed.py, report.py · results/"],
    ["Shared", "allensdk/experiments/COMMON_BRIEF.md", "Region groups, QC, timing rules · _droplet_setup/ has the download and extraction scripts"],
  ];
  rows.forEach(([h, p, d], i) => {
    const y = 1.5 + i * 1.3;
    card(s, 0.6, y, 12.1, 1.1);
    text(s, h, { x: 0.85, y: y + 0.15, w: 2.2, h: 0.8, fontSize: 16, bold: true, color: C.text2, valign: "middle" });
    text(s, [
      { text: p, options: { fontFace: "Courier New", fontSize: 13, breakLine: true, color: C.text2 } },
      { text: d, options: { fontSize: 13, color: HEX.muted } },
    ], { x: 3.1, y: y + 0.15, w: 9.4, h: 0.8, valign: "middle" });
  });
  s.addNotes("Reference slide. Every figure in the talk was generated from the data by the scripts in these folders; the CSV tables behind each figure are in results/.");
}

(async () => {
  await pres.writeFile({ fileName: OUT });
  await applyTheme(OUT, THEME);
  console.log("wrote", OUT);
})();
