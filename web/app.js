const story = await (await fetch("story.json")).json();
const { years, published, trend, scores, size } = story;
const $ = (id) => document.getElementById(id);
const PITCH = 0.00714; // square kilometres in a 105 x 68 m football pitch
const pitches = (area) => Math.round(area / PITCH);
const clear = years.filter((y) => y.clear);
const first = clear[0], last = clear.at(-1);

/* The lake's own words. Each line holds until the next one begins. */
const LINES = [
  [years[0].year, "I began on top of a glacier, when small ponds of meltwater joined together. Some autumns, ice or snow hides my edges."],
  [first.year, `This is the earliest clear outline of me here. I am already ${pitches(first.area_km2)} football pitches of meltwater, sitting on top of a glacier.`],
  [1995, "At my eastern end stands a wall of ice. Pieces of it break off and fall into me, and each one leaves more room for water."],
  [2002, "I only grow one way: east, into the glacier that feeds me. Look at my right-hand edge."],
  [2009, "A ridge of loose rock left by the glacier holds me in. Below it are trails, fields and villages."],
  [2016, "In 2016, people came to lower me. They cut a channel and let my surface drop about 3.4 metres, so I would press less on the ridge."],
  [2018, "Lowering me did not stop the ice from melting. I kept moving east."],
  [last.year, `In ${last.year} I cover ${pitches(last.area_km2)} football pitches. That is ${(last.area_km2 / first.area_km2).toFixed(1)} times what I was in ${first.year}.`],
];

/* Scrolling through the years */
const section = $("story");
section.style.height = `${years.length * 16 + 100}vh`;
$("outline").setAttribute("viewBox", `0 0 ${size[0]} ${size[1]}`);
$("photo").width = size[0];
$("photo").height = size[1];
$("scrub").max = years.length - 1;
for (const { year } of years) new Image().src = `images/${year}.jpg`;

let current = -1;
function show(index) {
  if (index === current) return;
  current = index;
  const y = years[index];
  $("photo").src = `images/${y.year}.jpg`;
  $("photo").alt = `Satellite image of Imja lake in autumn ${y.year}`;
  $("outline").innerHTML = y.clear ? `<path d="${y.outline.map((ring) => `M${ring.map((p) => p.join(" ")).join("L")}Z`).join("")}"/>` : "";
  $("year").textContent = y.year;
  $("area").textContent = y.clear
    ? `${y.area_km2.toFixed(2)} km², or ${pitches(y.area_km2)} football pitches`
    : "Snow or ice hides the shoreline this year, so it is not measured.";
  const words = LINES.filter(([from]) => from <= y.year).at(-1)?.[1] ?? "";
  if ($("words").textContent !== words) $("words").textContent = words;
  $("scrub").value = index;
  $("scrub").setAttribute("aria-valuetext", String(y.year));
}
const travel = () => section.offsetHeight - innerHeight;
function onScroll() {
  const progress = Math.min(1, Math.max(0, -section.getBoundingClientRect().top / travel()));
  show(Math.round(progress * (years.length - 1)));
}
addEventListener("scroll", onScroll, { passive: true });
addEventListener("resize", onScroll);
$("scrub").addEventListener("input", (event) => {
  const share = event.target.value / (years.length - 1);
  scrollTo({ top: section.offsetTop + share * travel(), behavior: "instant" });
});
onScroll();

/* Growth chart */
const W = 1000, H = 460, L = 44, R = 16, T = 16, B = 32;
const SERIES = [["This project", "var(--lake)"], ["Hi-MAG", "var(--himag)"], ["GLO", "var(--glo)"]];
const NAMES = { "Hi-MAG": "Hi-MAG team, 2008 to 2017", GLO: "Glacial Lake Observatory, 2017 to 2024" };
const [start, end] = [years[0].year - 1, trend.forecast_year + 1];
const top = Math.ceil(trend.forecast[2] * 2 + 0.2) / 2;
const x = (year) => L + ((year - start) / (end - start)) * (W - L - R);
const y = (area) => H - B - (area / top) * (H - T - B);
const path = (points) => points.map(([year, area], i) => `${i ? "L" : "M"}${x(year)} ${y(area)}`).join("");

const grid = Array.from({ length: Math.round(top / 0.5) + 1 }, (_, i) => i * 0.5).map((v) =>
  `<line x1="${L}" x2="${W - R}" y1="${y(v)}" y2="${y(v)}" stroke="var(--line)"/><text x="${L - 8}" y="${y(v) + 5}" text-anchor="end">${v.toFixed(1)}</text>`);
const ticks = [1990, 2000, 2010, 2020, 2030].filter((v) => v < end).map((v) => `<text x="${x(v)}" y="${H - 8}" text-anchor="middle">${v}</text>`);
const others = Object.entries(published).flatMap(([name, series]) => {
  const colour = SERIES.find(([n]) => n === name)[1];
  return Object.entries(series).map(([year, area]) => `<circle cx="${x(+year)}" cy="${y(area)}" r="4.5" fill="${colour}" stroke="var(--page)" stroke-width="2"/>`);
});
const ours = years.map((d) => d.clear
  ? `<circle cx="${x(d.year)}" cy="${y(d.area_km2)}" r="5.5" fill="var(--lake)" stroke="var(--page)" stroke-width="2"/>`
  : `<path d="M${x(d.year)} ${y(0)}v-12" stroke="var(--soft)" stroke-width="3"/>`);
const [low, middle, high] = trend.forecast;
const fx = x(trend.forecast_year);
$("chart").innerHTML = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Lake area in square kilometres from ${first.year} to ${last.year}, rising">
  ${grid.join("")}${ticks.join("")}<text x="${L + 6}" y="${T + 4}">km²</text>
  <path d="${path(trend.curve.filter(([year]) => year <= last.year))}" fill="none" stroke="var(--lake)" stroke-width="2"/>
  <path d="${path(trend.curve.filter(([year]) => year >= last.year))}" fill="none" stroke="var(--lake)" stroke-width="2" stroke-dasharray="5 6"/>
  <line x1="${fx}" x2="${fx}" y1="${y(low)}" y2="${y(high)}" stroke="var(--lake)" stroke-width="2"/>
  ${others.join("")}${ours.join("")}
  <line id="cross" y1="${T}" y2="${H - B}" stroke="var(--soft)" visibility="hidden"/></svg><div class="tip" id="tip" hidden></div>`;
$("legend").innerHTML = SERIES.map(([name, colour]) => `<span style="--c:${colour}">${NAMES[name] ?? name}</span>`).join("");
const pace = (perYear) => Math.round(perYear / PITCH);
$("growth-title").textContent = `It used to grow by ${pace(trend.first_decade_per_year)} football pitches a year. Now it grows by ${pace(trend.last_decade_per_year)}.`;
$("forecast").textContent = `If the lake keeps to the same curve, it will cover about ${middle.toFixed(1)} km² in ${trend.forecast_year}, and most likely between ${low.toFixed(1)} and ${high.toFixed(1)}.`;

$("chart").addEventListener("pointermove", (event) => {
  const box = $("chart").firstElementChild.getBoundingClientRect();
  const year = start + (((event.clientX - box.left) / box.width) * W - L) / (W - L - R) * (end - start);
  const near = years.reduce((a, b) => (Math.abs(b.year - year) < Math.abs(a.year - year) ? b : a));
  const rows = Object.entries(published).filter(([, s]) => s[near.year]).map(([n, s]) => `<br>${n}: ${s[near.year].toFixed(2)} km²`);
  $("tip").innerHTML = `<strong>${near.year}</strong><br>This project: ${near.clear ? `${near.area_km2.toFixed(2)} km²` : "hidden by snow or ice"}${rows.join("")}`;
  $("tip").hidden = false;
  $("cross").setAttribute("x1", x(near.year));
  $("cross").setAttribute("x2", x(near.year));
  $("cross").setAttribute("visibility", "visible");
  const half = $("tip").offsetWidth / 2;
  $("tip").style.left = `${Math.min(box.width - half, Math.max(half, (x(near.year) / W) * box.width))}px`;
  $("tip").style.top = `${(y(near.clear ? near.area_km2 : 0.1) / H) * box.height - 14}px`;
});
$("chart").addEventListener("pointerleave", () => {
  $("tip").hidden = true;
  $("cross").setAttribute("visibility", "hidden");
});

$("table").innerHTML = `<table><thead><tr><th scope="col">Year</th><th scope="col">This project (km²)</th><th scope="col">Hi-MAG</th><th scope="col">GLO</th></tr></thead><tbody>${years.map((d) =>
  `<tr><th scope="row">${d.year}</th><td>${d.clear ? d.area_km2.toFixed(2) : "hidden by snow or ice"}</td><td>${published["Hi-MAG"][d.year]?.toFixed(2) ?? ""}</td><td>${published.GLO[d.year]?.toFixed(2) ?? ""}</td></tr>`).join("")}</tbody></table>`;

const gaps = Object.values(published).flatMap((series) => clear.filter((d) => series[d.year]).map((d) => Math.abs(d.area_km2 / series[d.year] - 1)));
const typical = gaps.sort((a, b) => a - b)[Math.floor(gaps.length / 2)];
const share = (value) => `${Math.round(value * 100)}%`;
$("trust").innerHTML = `<p>For Imja, the traced area typically differs from two published maps by <strong>${share(typical)}</strong>. Those maps were made by other teams, and they differ from each other too.</p>
  <p>The model learned from other parts of the Himalaya and never saw this region. Tested on every lake around Everest, its outlines overlap the Hi-MAG team's by <strong>${share(scores.with_terrain.unet.iou)}</strong>. A standard colour rule manages ${share(scores.with_terrain.water_rule.iou)}. Both had help from a terrain map, because mountain shadows look a lot like water. From the photo alone they score ${share(scores.photo_only.unet.iou)} and ${share(scores.photo_only.water_rule.iou)}.</p>
  <p>Imja is traced from the photo alone. The terrain map is about ten years old, and it still shows ice where there is now lake.</p>`;
