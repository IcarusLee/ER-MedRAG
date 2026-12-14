const get = (id) => document.getElementById(id);
const form = get("query-form");
const input = get("question");
const submit = get("submit");
const retry = get("retry");
const examples = get("examples");

let activeQuery;
let working = false;

function element(tag, text, className) {
  const node = document.createElement(tag);
  node.textContent = text;
  if (className) node.className = className;
  return node;
}

async function request(path, body) {
  const options = body ? {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  } : undefined;
  const response = await fetch(path, options);
  const result = await response.json();
  if (!response.ok) throw new Error(result.error || "请求失败，请重试。");
  return result;
}

function status(id, text, isError = false) {
  const node = get(id);
  node.textContent = text;
  node.hidden = !text;
  node.classList.toggle("error", isError);
}

function setWorking(value) {
  working = value;
  submit.disabled = value;
  retry.disabled = value;
  input.readOnly = value;
  examples.querySelectorAll("button").forEach((button) => { button.disabled = value; });
}

function sourceLink(item) {
  const link = element("a", `PMID ${item.pmid} ↗`);
  link.href = `https://pubmed.ncbi.nlm.nih.gov/${encodeURIComponent(item.pmid)}/`;
  link.target = "_blank";
  link.rel = "noopener noreferrer";
  return link;
}

function showEvidence(triplets, passages) {
  const list = get("triplets");
  const count = get("evidence-count");
  const originals = get("passages");
  list.replaceChildren();
  originals.replaceChildren();
  count.hidden = !triplets.length;
  count.textContent = `${triplets.length} 条`;
  get("passage-list").hidden = !passages.length;
  get("passage-list").open = false;
  for (const item of triplets) {
    const article = element("article", "", "triplet");
    article.id = item.id;
    const heading = element("div", "", "triplet-heading");
    heading.append(element("span", item.id, "triplet-id"), sourceLink(item));
    const fields = element("dl", "", "triplet-fields");
    for (const [field, label] of [["condition", "条件"], ["relation", "关系"], ["conclusion", "结论"]]) {
      const group = element("div", "", "triplet-field");
      group.append(element("dt", label), element("dd", item[field]));
      fields.append(group);
    }
    const details = element("details", "");
    details.append(element("summary", "查看证据原文"), element("p", item.title, "source-title"),
      element("blockquote", item.quote));
    article.append(heading, fields, details);
    list.append(article);
  }
  for (const item of passages) {
    const article = element("article", "", "passage");
    article.append(sourceLink(item), element("p", item.title, "source-title"),
      element("blockquote", item.quote));
    originals.append(article);
  }
}

function showAnswer(result) {
  status("answer-status", "");
  get("answer-body").hidden = false;
  const label = get("answer-letter");
  label.hidden = !result.answer;
  label.textContent = result.answer || "";
  get("answer-text").textContent = result.conclusion;
  get("answer-model").textContent = result.model || "";
}

async function generateAnswer() {
  retry.hidden = true;
  get("answer-body").hidden = true;
  status("answer-status", "本地答题器正在根据三元组选择答案…");
  try {
    showAnswer(await request("/api/answer", activeQuery));
  } catch (error) {
    status("answer-status", error.message, true);
    retry.hidden = false;
  }
}

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  if (working) return;
  const text = input.value.trim();
  if (!text) {
    status("query-error", "请输入英文题目。", true);
    input.focus();
    return;
  }
  status("query-error", "");
  status("evidence-status", "正在检索摘要并抽取证据…");
  status("answer-status", "等待证据三元组。");
  get("answer-body").hidden = true;
  retry.hidden = true;
  activeQuery = undefined;
  showEvidence([], []);
  setWorking(true);
  try {
    const { triplets, passages } = await request("/api/extract", { text });
    showEvidence(triplets, passages);
    status("evidence-status", triplets.length ? "" : "没有抽取到与题目相关的三元组。");
    if (triplets.length) {
      const evidence = triplets.map(({ condition, relation, conclusion }) => ({
        condition, relation, conclusion,
      }));
      activeQuery = { text, triplets: evidence };
      await generateAnswer();
    } else {
      status("answer-status", "证据不足，无法生成结论。");
    }
  } catch (error) {
    status("evidence-status", error.message, true);
    status("answer-status", "等待证据三元组。");
  } finally {
    setWorking(false);
  }
});

retry.addEventListener("click", async () => {
  if (working || !activeQuery) return;
  setWorking(true);
  try {
    await generateAnswer();
  } finally {
    setWorking(false);
  }
});

request("/api/examples").then((cases) => {
  for (const item of cases) {
    const button = element("button", item.dataset, "example");
    button.type = "button";
    button.title = item.label;
    button.setAttribute("aria-label", `${item.dataset} · ${item.label}`);
    button.disabled = working;
    button.addEventListener("click", () => {
      input.value = item.text;
      status("query-error", "");
      input.focus();
    });
    examples.append(button);
  }
}).catch((error) => status("query-error", error.message, true));
