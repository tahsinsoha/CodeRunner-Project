"use strict";

const GAMES = ["Wordle", "Fibble1", "Fibble2", "Fibble3", "Fibble4", "Fibble5"];
const nLies = (game) => (game === "Wordle" ? 0 : Number(game.slice(-1)));
const maxGuesses = (game) => (game === "Wordle" ? 6 : 9);
const COLORS = ["-", "Y", "G"];
const COLOR_NAME = { "-": "gray", Y: "yellow", G: "green" };
const CLS = { "-": "x", Y: "y", G: "g" };

let WORDS = null; // {answers, allowed}
let ALLOWED = null; // Set
let DATA = null; // games.json

const $ = (id) => document.getElementById(id);
const el = (tag, cls, text) => {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text !== undefined) e.textContent = text;
  return e;
};

// ---- game rules (same as wordle_fibble/feedback.py) ----

function score(guess, secret) {
  const out = ["-", "-", "-", "-", "-"];
  const left = {};
  for (let i = 0; i < 5; i++) {
    if (guess[i] === secret[i]) out[i] = "G";
    else left[secret[i]] = (left[secret[i]] || 0) + 1;
  }
  for (let i = 0; i < 5; i++) {
    if (out[i] !== "G" && left[guess[i]] > 0) {
      out[i] = "Y";
      left[guess[i]]--;
    }
  }
  return out.join("");
}

function applyLies(truth, k) {
  const positions = [0, 1, 2, 3, 4].sort(() => Math.random() - 0.5).slice(0, k);
  const shown = truth.split("");
  for (const p of positions) {
    const others = COLORS.filter((c) => c !== truth[p]);
    shown[p] = others[Math.floor(Math.random() * 2)];
  }
  return shown.join("");
}

// A word fits if every line differs from its true feedback in exactly k tiles.
// Guessed words are out, since guessing the secret ends the game.
function fits(word, lines, k) {
  for (const { guess, shown } of lines) {
    if (guess === word) return false;
    const truth = score(guess, word);
    let wrong = 0;
    for (let i = 0; i < 5; i++) if (truth[i] !== shown[i]) wrong++;
    if (wrong !== k) return false;
  }
  return true;
}

// ---- boards ----

function tile(letter, color, truth, markLie) {
  const t = el("div", "tile");
  if (letter) {
    t.textContent = letter;
    t.classList.add("filled");
  }
  if (color) t.classList.add(CLS[color]);
  if (markLie && truth && truth !== color) {
    t.classList.add("lie");
    t.title = `Shown ${COLOR_NAME[color]}, really ${COLOR_NAME[truth]}`;
    t.appendChild(el("span", `truth ${CLS[truth]}`));
  }
  return t;
}

function renderBoard(container, rows, nRows, opts = {}) {
  container.replaceChildren();
  for (let r = 0; r < nRows; r++) {
    const row = el("div", "row");
    const data = rows[r];
    for (let i = 0; i < 5; i++) {
      if (!data) row.appendChild(tile("", null));
      else {
        const t = tile(data.guess[i] || "", data.shown ? data.shown[i] : null,
          data.truth ? data.truth[i] : null, opts.markLies);
        if (opts.animateRow === r) {
          t.classList.add("reveal");
          t.style.animationDelay = `${i * 0.08}s`;
        }
        row.appendChild(t);
      }
    }
    container.appendChild(row);
  }
}

// ---- tabs ----

function showTab(name) {
  document.querySelectorAll("nav button").forEach((x) => x.classList.toggle("active", x.dataset.tab === name));
  document.querySelectorAll(".tab").forEach((t) => t.classList.toggle("active", t.id === name));
}

document.querySelectorAll("nav button").forEach((b) =>
  b.addEventListener("click", () => {
    showTab(b.dataset.tab);
    history.replaceState(null, "", `#${b.dataset.tab}`);
  })
);
if (document.getElementById(location.hash.slice(1))?.classList.contains("tab")) showTab(location.hash.slice(1));

function fillGameSelect(select, value) {
  for (const g of GAMES) {
    const o = el("option", "", g === "Wordle" ? "Wordle (no lies)" : `${g} (${nLies(g)} ${nLies(g) === 1 ? "lie" : "lies"} per line)`);
    o.value = g;
    select.appendChild(o);
  }
  select.value = value;
}

// ---- play ----

const play = { game: "Fibble1", secret: "", lines: [], current: "", done: false, showLies: false };

function newGame() {
  play.game = $("play-game").value;
  play.secret = WORDS.answers[Math.floor(Math.random() * WORDS.answers.length)];
  play.lines = [];
  play.current = "";
  play.done = false;
  play.showLies = false;
  $("play-msg").textContent = "";
  $("play-truth").hidden = true;
  $("play-truth").textContent = "Show the lies";
  const k = nLies(play.game);
  $("play-rules").textContent = k === 0
    ? "Wordle: every tile tells the truth. You have 6 guesses."
    : `Fibble${k}: every line has exactly ${k} ${k === 1 ? "tile" : "tiles"} showing the wrong color (an all-green line is always true). You have 9 guesses.`;
  renderPlay();
  buildKeyboard();
}

function renderPlay(animateRow) {
  const rows = play.lines.map((l) => ({ guess: l.guess, shown: l.shown, truth: l.truth }));
  if (!play.done) rows.push({ guess: play.current });
  renderBoard($("play-board"), rows, maxGuesses(play.game), { markLies: play.showLies, animateRow });
  updateFits();
}

function updateFits() {
  const show = $("play-fits").checked;
  $("play-side").hidden = !show;
  if (!show) return;
  const k = nLies(play.game);
  const lines = play.lines.filter((l) => l.truth !== "GGGGG");
  const list = WORDS.answers.filter((w) => fits(w, lines, k));
  $("play-count").textContent = list.length === 1 ? "1 word still fits" : `${list.length} words still fit`;
  $("play-list").textContent = list.slice(0, 400).join(" ") + (list.length > 400 ? " ..." : "");
}

function buildKeyboard() {
  const kb = $("keyboard");
  kb.replaceChildren();
  const rows = ["qwertyuiop", "asdfghjkl", "+zxcvbnm<"];
  // Key colors are only honest in Wordle; in Fibble they would repeat the lies.
  const best = {};
  if (nLies(play.game) === 0) {
    const rank = { "-": 0, Y: 1, G: 2 };
    for (const { guess, shown } of play.lines)
      for (let i = 0; i < 5; i++)
        if (!(guess[i] in best) || rank[shown[i]] > rank[best[guess[i]]]) best[guess[i]] = shown[i];
  }
  for (const r of rows) {
    const row = el("div", "krow");
    for (const ch of r) {
      const label = ch === "+" ? "Enter" : ch === "<" ? "Del" : ch;
      const key = el("button", "key" + (label.length > 1 ? " wide" : ""), label);
      if (best[ch]) key.classList.add(CLS[best[ch]]);
      key.addEventListener("click", () => handleKey(label === "Enter" ? "Enter" : label === "Del" ? "Backspace" : ch));
      row.appendChild(key);
    }
    kb.appendChild(row);
  }
}

function shakeCurrentRow() {
  const row = $("play-board").children[play.lines.length];
  if (!row) return;
  row.classList.remove("shake");
  void row.offsetWidth;
  row.classList.add("shake");
}

function handleKey(key) {
  if (play.done) return;
  if (key === "Enter") {
    if (play.current.length < 5) return shakeCurrentRow();
    if (!ALLOWED.has(play.current)) {
      $("play-msg").textContent = "Not in the word list";
      return shakeCurrentRow();
    }
    const guess = play.current;
    const truth = score(guess, play.secret);
    const won = truth === "GGGGG";
    const shown = won ? truth : applyLies(truth, nLies(play.game));
    play.lines.push({ guess, shown, truth });
    play.current = "";
    $("play-msg").textContent = "";
    if (won || play.lines.length === maxGuesses(play.game)) {
      play.done = true;
      $("play-msg").textContent = won
        ? `Solved in ${play.lines.length}!`
        : `Out of guesses. The word was ${play.secret.toUpperCase()}.`;
      if (nLies(play.game) > 0) $("play-truth").hidden = false;
    }
    renderPlay(play.lines.length - 1);
    buildKeyboard();
  } else if (key === "Backspace") {
    play.current = play.current.slice(0, -1);
    renderPlay();
  } else if (/^[a-z]$/.test(key) && play.current.length < 5) {
    play.current += key;
    renderPlay();
  }
}

document.addEventListener("keydown", (e) => {
  if (!$("play").classList.contains("active") || e.metaKey || e.ctrlKey || e.altKey) return;
  if (e.target.tagName === "SELECT") return;
  const key = e.key.length === 1 ? e.key.toLowerCase() : e.key;
  if (key === "Enter" || key === "Backspace" || /^[a-z]$/.test(key)) {
    e.preventDefault();
    handleKey(key);
  }
});

// ---- watch ----

const watch = { step: 0, timer: null };

function watchGames() {
  return DATA.plays[$("watch-game").value];
}

function watchLongest() {
  const idx = Number($("watch-word").value);
  return Math.max(...DATA.solvers.map((s) => watchGames()[s.id][idx].guesses.length));
}

function renderWatch(animate) {
  const game = $("watch-game").value;
  const idx = Number($("watch-word").value);
  const markLies = $("watch-lies").checked;
  const boards = $("watch-boards");
  boards.replaceChildren();
  for (const s of DATA.solvers) {
    const g = watchGames()[s.id][idx];
    const card = el("div", "card");
    card.appendChild(el("h3", "", s.label));
    card.appendChild(el("div", "tag", s.kind));
    const board = el("div", "board");
    const n = Math.min(watch.step, g.guesses.length);
    const rows = [];
    for (let r = 0; r < n; r++) rows.push({ guess: g.guesses[r], shown: g.shown[r], truth: g.truth[r] });
    const animateRow = animate && n === watch.step ? n - 1 : undefined;
    renderBoard(board, rows, maxGuesses(game), { markLies, animateRow });
    card.appendChild(board);
    const res = el("div", "result");
    if (n === g.guesses.length) {
      res.textContent = g.won ? `Solved in ${n}` : "Did not solve it";
      res.classList.add(g.won ? "win" : "loss");
    }
    card.appendChild(res);
    if (s.llm) card.appendChild(el("div", "note", n > 0 ? `"${g.notes[n - 1]}"` : ""));
    boards.appendChild(card);
  }
  $("watch-step").textContent = `guess ${Math.min(watch.step, watchLongest())} / ${watchLongest()}`;
}

function renderWatchTable() {
  const game = $("watch-game").value;
  const table = el("table");
  const head = el("tr");
  ["Solver", "Win rate", "Mean guesses (wins)"].forEach((h) => head.appendChild(el("th", "", h)));
  table.appendChild(head);
  const rows = DATA.solvers.map((s) => {
    const games = DATA.plays[game][s.id];
    const wins = games.filter((g) => g.won);
    return {
      label: s.label,
      rate: wins.length / games.length,
      mean: wins.length ? wins.reduce((a, g) => a + g.guesses.length, 0) / wins.length : NaN,
    };
  }).sort((a, b) => b.rate - a.rate || a.mean - b.mean);
  for (const r of rows) {
    const tr = el("tr");
    tr.appendChild(el("td", "", r.label));
    const td = el("td");
    const bar = el("span", "bar");
    bar.style.width = `${r.rate * 120}px`;
    td.append(bar, `${Math.round(r.rate * 100)}%`);
    tr.appendChild(td);
    tr.appendChild(el("td", "", isNaN(r.mean) ? "-" : r.mean.toFixed(2)));
    table.appendChild(tr);
  }
  $("watch-table").replaceChildren(table);
}

function stopWatch() {
  clearInterval(watch.timer);
  watch.timer = null;
  $("watch-play").innerHTML = "&#9654; Play";
}

function watchReset() {
  stopWatch();
  watch.step = 0;
  renderWatch();
}

function watchNext() {
  if (watch.step >= watchLongest()) return false;
  watch.step++;
  renderWatch(true);
  return true;
}

$("watch-next").addEventListener("click", () => { stopWatch(); watchNext(); });
$("watch-back").addEventListener("click", () => { stopWatch(); watch.step = Math.max(0, watch.step - 1); renderWatch(); });
$("watch-end").addEventListener("click", () => { stopWatch(); watch.step = watchLongest(); renderWatch(); });
$("watch-play").addEventListener("click", () => {
  if (watch.timer) return stopWatch();
  if (watch.step >= watchLongest()) watch.step = 0;
  $("watch-play").innerHTML = "&#10074;&#10074; Pause";
  watchNext();
  watch.timer = setInterval(() => { if (!watchNext()) stopWatch(); }, 1300);
});
$("watch-lies").addEventListener("change", () => renderWatch());
$("watch-game").addEventListener("change", () => { renderWatchTable(); watchReset(); });
$("watch-word").addEventListener("change", watchReset);
$("watch-random").addEventListener("click", () => {
  $("watch-word").value = Math.floor(Math.random() * DATA.secrets.length);
  watchReset();
});

// ---- start ----

$("play-game").addEventListener("change", newGame);
$("play-new").addEventListener("click", newGame);
$("play-fits").addEventListener("change", updateFits);
$("play-truth").addEventListener("click", () => {
  play.showLies = !play.showLies;
  $("play-truth").textContent = play.showLies ? "Hide the lies" : "Show the lies";
  renderPlay();
});

Promise.all([fetch("data/words.json").then((r) => r.json()), fetch("data/games.json").then((r) => r.json())])
  .then(([words, data]) => {
    WORDS = words;
    ALLOWED = new Set(words.allowed);
    DATA = data;
    fillGameSelect($("play-game"), "Fibble1");
    fillGameSelect($("watch-game"), "Fibble3");
    data.secrets.forEach((w, i) => {
      const o = el("option", "", `${i + 1}. ${w.toUpperCase()}`);
      o.value = i;
      $("watch-word").appendChild(o);
    });
    newGame();
    renderWatchTable();
    watchReset();
  })
  .catch((err) => {
    document.querySelector("main").prepend(el("p", "msg",
      `Could not load the game data (${err}). Open the page through a web server, not as a file.`));
  });
