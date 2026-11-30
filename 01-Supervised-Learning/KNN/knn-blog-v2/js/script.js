// Syntax highlighting (highlight.js) and copy buttons with visible feedback.
if (window.hljs) hljs.highlightAll();
document.querySelectorAll(".code").forEach(box => {
  const btn = box.querySelector("button"), code = box.querySelector("code");
  btn.addEventListener("click", async () => {
    try { await navigator.clipboard.writeText(code.innerText); btn.textContent = "Copied"; }
    catch (e) { btn.textContent = "Copy failed: select and press Ctrl+C"; }
    setTimeout(() => (btn.textContent = "Copy code"), 2000);
  });
});
// Filter for the full 150-row table (search text + species).
const q = document.getElementById("row-search"), sp = document.getElementById("row-species");
if (q && sp) {
  const rows = [...document.querySelectorAll("#all-rows tbody tr")], count = document.getElementById("row-count");
  const run = () => { let n = 0; rows.forEach(r => { const ok = r.textContent.toLowerCase().includes(q.value.toLowerCase()) && (!sp.value || r.lastElementChild.textContent === sp.value); r.hidden = !ok; n += ok; }); count.textContent = n + " rows shown"; };
  q.addEventListener("input", run); sp.addEventListener("change", run);
}
