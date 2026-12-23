// The frame that the pages share: the texts, the language, the header with the switch, and the footer.

const PAGES = [["index.html", "nav.mark"], ["trust.html", "nav.trust"], ["check.html", "nav.check"]];

/** A new element with attributes and, if given, its text or child elements. */
export function el(tag, attributes = {}, content = []) {
  const node = document.createElement(tag);
  for (const [name, value] of Object.entries(attributes)) node.setAttribute(name, value);
  if (typeof content === "string") node.textContent = content;
  else node.append(...content);
  return node;
}

/** The text with each {name} replaced by its value. */
export function fill(text, values = {}) {
  return text.replace(/\{(\w+)\}/g, (all, name) => values[name] ?? all);
}

function frame(strings, lang, change) {
  const here = location.pathname.split("/").pop() || "index.html";
  const toggle = el("button", {
    type: "button", id: "toggle", class: "toggle", lang: lang === "zh" ? "en" : "zh-Hant",
    "aria-label": strings["lang.label"],
  }, strings["lang.switch"]);
  toggle.addEventListener("click", () => {
    change();
    document.getElementById("toggle").focus();
  });
  const links = PAGES.map(([page, key]) =>
    el("a", { href: page, ...(page === here ? { "aria-current": "page" } : {}) }, strings[key]));
  document.getElementById("top").replaceChildren(el("div", { class: "wrap" }, [
    el("div", { class: "bar" }, [el("p", { class: "brand" }, strings["site.name"]), toggle]),
    el("nav", { "aria-label": strings["nav.label"] }, links),
  ]));
  document.getElementById("foot").replaceChildren(
    el("p", {}, strings["foot.data"]), el("p", {}, strings["foot.licence"]));
}

/**
 * Load the texts, pick the language from the browser and draw the frame. render(strings, lang) places the page's own
 * words; it runs again each time the visitor switches the language. Elements with data-text="key" are filled here.
 */
export async function startPage(render) {
  const old = document.getElementById("old");
  let texts;
  try {
    texts = await (await fetch("strings.json")).json();
  } catch (error) {
    old.textContent = "The page couldn't load its texts. Please reload it. 未能載入網頁文字，請重新載入。";
    throw error;
  }
  old.remove();
  let lang = navigator.language.toLowerCase().startsWith("zh") ? "zh" : "en";
  const draw = () => {
    const strings = texts[lang];
    document.documentElement.lang = lang === "zh" ? "zh-Hant" : "en";
    frame(strings, lang, () => {
      lang = lang === "en" ? "zh" : "en";
      draw();
    });
    for (const node of document.querySelectorAll("[data-text]")) node.textContent = strings[node.dataset.text];
    render(strings, lang);
  };
  draw();
}
