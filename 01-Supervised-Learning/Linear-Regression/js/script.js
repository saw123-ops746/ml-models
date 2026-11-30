(function () {
  "use strict";
  // Mobile menu
  var toggle = document.getElementById("menu-toggle"), menu = document.getElementById("menu");
  toggle.addEventListener("click", function () {
    var open = menu.classList.toggle("open");
    toggle.setAttribute("aria-expanded", String(open));
  });
  menu.addEventListener("click", function (e) {
    if (e.target.tagName === "A") { menu.classList.remove("open"); toggle.setAttribute("aria-expanded", "false"); }
  });

  // Build search index from article sections
  var sections = Array.prototype.map.call(document.querySelectorAll("article > section[id]"), function (s) {
    var h = s.querySelector("h2");
    return { id: s.id, title: h ? h.textContent : s.id, text: s.textContent.replace(/\s+/g, " ") };
  });
  var input = document.getElementById("search"), list = document.getElementById("results");

  function snippet(text, q) {
    var i = text.toLowerCase().indexOf(q);
    var start = Math.max(0, i - 40);
    return (start ? "…" : "") + text.slice(start, i + q.length + 60) + "…";
  }
  function render() {
    var q = input.value.trim().toLowerCase();
    list.innerHTML = "";
    if (q.length < 2) { list.hidden = true; return; }
    var hits = sections.filter(function (s) { return s.text.toLowerCase().indexOf(q) !== -1; });
    if (!hits.length) {
      var li = document.createElement("li"); li.className = "none"; li.textContent = "No sections match “" + input.value.trim() + "”.";
      list.appendChild(li);
    }
    hits.forEach(function (s) {
      var li = document.createElement("li"), a = document.createElement("a"), small = document.createElement("small");
      a.href = "#" + s.id; a.textContent = s.title; small.textContent = snippet(s.text, q);
      a.appendChild(document.createElement("br")); a.appendChild(small);
      li.appendChild(a); list.appendChild(li);
    });
    list.hidden = false;
  }
  input.addEventListener("input", render);
  input.addEventListener("keydown", function (e) { if (e.key === "Escape") { input.value = ""; render(); } });
  list.addEventListener("click", function () { list.hidden = true; });
  document.querySelectorAll("[data-focus-search]").forEach(function (a) {
    a.addEventListener("click", function () { setTimeout(function () { input.focus(); }, 0); });
  });

  // Back-to-top visibility and TOC highlighting
  var top = document.getElementById("top"), links = document.querySelectorAll(".toc a");
  function onScroll() {
    top.classList.toggle("show", window.scrollY > 600);
    var current = "";
    sections.forEach(function (s) { var el = document.getElementById(s.id); if (el.getBoundingClientRect().top < 140) current = s.id; });
    links.forEach(function (a) { a.classList.toggle("active", a.getAttribute("href") === "#" + current); });
  }
  window.addEventListener("scroll", onScroll, { passive: true }); onScroll();
})();
