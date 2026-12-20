// Copy buttons, the code tabs, "On this page" tracking, the mobile menu and search.
(function () {
  document.querySelectorAll(".content .highlight, .step .highlight").forEach(function (box) {
    var b = document.createElement("button");
    b.className = "copy"; b.type = "button"; b.textContent = "Copy";
    b.onclick = function () {
      navigator.clipboard.writeText(box.querySelector("pre").innerText.replace(/\n$/, "")).then(function () {
        b.textContent = "Copied"; setTimeout(function () { b.textContent = "Copy"; }, 1500);
      });
    };
    box.appendChild(b);
  });
  document.querySelectorAll(".copy-text").forEach(function (b) {
    b.onclick = function () {
      navigator.clipboard.writeText(b.dataset.copy).then(function () { b.textContent = "Copied"; setTimeout(function () { b.textContent = "Copy"; }, 1500); });
    };
  });
  document.querySelectorAll(".code-tabs button").forEach(function (t) {
    t.onclick = function () {
      var root = t.closest(".hero-code");
      root.querySelectorAll(".code-tabs button, .pane").forEach(function (e) { e.classList.toggle("on", e.dataset.pane === t.dataset.pane); });
    };
  });

  // the mobile menu also carries the top tabs
  var side = document.querySelector(".sidebar"), tabs = document.querySelector(".tabs");
  if (side && tabs) {
    var m = document.createElement("div");
    m.className = "mobile-tabs";
    tabs.querySelectorAll("a").forEach(function (a) { var c = a.cloneNode(true); c.className = "item"; m.appendChild(c); });
    side.insertBefore(m, side.firstChild);
  }
  document.querySelector(".menu").onclick = function () { document.body.classList.toggle("nav-open"); };

  var links = Array.prototype.slice.call(document.querySelectorAll(".toc a"));
  if (links.length) {
    var heads = links.map(function (a) { return document.getElementById(decodeURIComponent(a.hash.slice(1))); });
    var mark = function () {
      var at = 0;
      heads.forEach(function (h, i) { if (h && h.getBoundingClientRect().top < 120) at = i; });
      links.forEach(function (a, i) { a.classList.toggle("on", i === at); });
    };
    document.addEventListener("scroll", mark, { passive: true }); mark();
  }

  var input = document.querySelector(".search input"), box = document.querySelector(".results"), index = null, sel = -1;
  function load() {
    if (index) return Promise.resolve(index);
    return fetch("assets/search.json").then(function (r) { return r.json(); }).then(function (j) { index = j; return j; });
  }
  function esc(s) { return s.replace(/[&<>"]/g, function (c) { return { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]; }); }
  function find(q) {
    var words = q.toLowerCase().split(/\s+/).filter(Boolean), hits = [];
    index.forEach(function (p) {
      var text = p.x.toLowerCase(), title = p.t.toLowerCase();
      if (!words.every(function (w) { return text.indexOf(w) >= 0 || title.indexOf(w) >= 0; })) return;
      var score = words.reduce(function (s, w) { return s + (title.indexOf(w) >= 0 ? 10 : 0); }, 0);
      var sec = p.s.filter(function (h) { return words.some(function (w) { return h[0].toLowerCase().indexOf(w) >= 0; }); });
      sec.slice(0, 3).forEach(function (h) { hits.push({ score: score + 6, title: h[0], page: p.t, url: p.u + "#" + h[1] }); });
      var i = text.indexOf(words[0]);
      var snip = i < 0 ? p.x.slice(0, 90) : (i > 40 ? "…" : "") + p.x.slice(Math.max(0, i - 40), i + 70) + "…";
      hits.push({ score: score, title: p.t, page: snip, url: p.u });
    });
    return hits.sort(function (a, b) { return b.score - a.score; }).slice(0, 10);
  }
  function show() {
    var q = input.value.trim();
    if (!q) { box.hidden = true; return; }
    load().then(function () {
      var hits = find(q); sel = -1;
      box.innerHTML = hits.length ? hits.map(function (h) { return '<a href="' + h.url + '"><b>' + esc(h.title) + "</b><small>" + esc(h.page) + "</small></a>"; }).join("")
        : '<div class="none">Nothing found for “' + esc(q) + "”</div>";
      box.hidden = false;
    });
  }
  input.addEventListener("input", show);
  input.addEventListener("focus", function () { load(); if (input.value) show(); });
  input.addEventListener("keydown", function (e) {
    var a = box.querySelectorAll("a");
    if (e.key === "ArrowDown" || e.key === "ArrowUp") {
      e.preventDefault(); sel = Math.max(0, Math.min(a.length - 1, sel + (e.key === "ArrowDown" ? 1 : -1)));
      a.forEach(function (x, i) { x.classList.toggle("sel", i === sel); });
    } else if (e.key === "Enter" && a.length) { location.href = a[Math.max(sel, 0)].href; }
    else if (e.key === "Escape") { box.hidden = true; input.blur(); }
  });
  document.addEventListener("click", function (e) { if (!e.target.closest(".search")) box.hidden = true; });
  document.addEventListener("keydown", function (e) {
    if (e.key === "/" && document.activeElement !== input) { e.preventDefault(); input.focus(); }
  });
})();
