// The page is a tool: on a desktop everything is on one screen, in small type. No model is downloaded.
//   node tests/layout.mjs [screenshot-dir]
import assert from "node:assert/strict";
import { chromium, open, serve } from "./page.mjs";

const shots = process.argv[2];
const { server, base } = await serve();
const browser = await chromium.launch();

/** What is on the screen: type sizes of visible text, page scroll, and which main parts and cards stick out. */
const look = () => {
  const inside = (e) => { const r = e.getBoundingClientRect(); return r.width > 0 && r.height > 0 && r.left >= -1 && r.top >= -1 && r.right <= innerWidth + 1 && r.bottom <= innerHeight + 1; };
  const text = [...document.querySelectorAll("body *")].filter((e) => e.checkVisibility() && e.tagName !== "OPTION" && [...e.childNodes].some((n) => n.nodeType === 3 && n.textContent.trim()));
  return {
    sizes: [...new Set([...text, document.querySelector("#q")].map((e) => parseFloat(getComputedStyle(e).fontSize)))].sort((a, b) => a - b),
    scrolls: [document.documentElement.scrollHeight - innerHeight, document.documentElement.scrollWidth - innerWidth],
    outside: [".bar", ".side", ".results", "#detail", "#q", "#head", "#detail .big", "#detail .similar"].filter((s) => { const e = document.querySelector(s); return e && !inside(e); }),
    hidden: [...document.querySelectorAll("#list .card")].filter((e) => !inside(e)).length,
  };
};

const sizes = [["desktop", { width: 1440, height: 900 }], ["wide", { width: 2560, height: 1355 }], ["phone", { width: 390, height: 844 }], ["narrow", { width: 320, height: 700 }]];
try {
  for (const [name, viewport] of sizes) {
    const page = await browser.newPage({ viewport }), errors = [], small = viewport.width < 860;
    page.on("pageerror", (e) => errors.push(e.message));
    page.on("console", (m) => m.type() === "error" && errors.push(m.text()));
    await open(page, base);
    await page.waitForLoadState("networkidle");
    const check = async (state) => {
      const got = await page.evaluate(look);
      assert.ok(Math.max(...got.sizes) <= 28 && got.sizes.length <= 5, `${name} ${state}: type sizes ${got.sizes}`);
      assert.equal(got.scrolls[1], 0, `${name} ${state}: the page scrolls sideways`);
      if (!small) assert.deepEqual([got.scrolls[0], got.outside], [0, []], `${name} ${state}`);
      return got;
    };
    const shot = async (state) => shots && name !== "narrow" && page.screenshot({ path: `${shots}/${state}-${viewport.width}.png`, fullPage: small });
    const sample = async (text) => {
      await page.evaluate(() => (window.lastSearch = null));
      await page.locator(".queries button", { hasText: text }).click();
      await page.waitForFunction(() => window.lastSearch);
      await page.waitForLoadState("networkidle");
    };

    const first = await check("first sample");
    if (!small) assert.equal(first.hidden, 0, `${name}: every match of the sample is on the screen`);
    await shot("result");

    await page.locator("#list .card").nth(1).click();
    await page.waitForLoadState("networkidle");
    assert.equal(await page.locator("#list .card").nth(1).getAttribute("aria-pressed"), "true");
    if (small) {
      assert.ok(await page.locator("#detail").isVisible(), `${name}: the product opens`);
      if (shots && name === "phone") await page.screenshot({ path: `${shots}/selected-390.png` });
      await page.click(".close-detail");
      assert.ok(await page.locator("#detail").isHidden());
    } else {
      await check("product open");
      await page.waitForTimeout(200);
      await shot("selected");
    }

    await sample("jeans");
    assert.equal(await page.locator("#list .card").count(), 0);
    assert.equal(await page.locator("#more .sign q").textContent(), "jeans");
    assert.ok((await page.locator("#near .tile").count()) > 0, "the closest products are shown, marked as not a match");
    assert.match(await page.locator("#near-head").textContent(), /none of them a match/);
    await check("not sold");
    await shot("no-result");

    // a kind with no match among the results is answered in words, and can be undone
    await sample("brown leather belt");
    const kinds = page.locator("#kinds button");
    const all = await page.locator("#list .card").count();
    for (let i = 1; i < (await kinds.count()); i++) {
      await kinds.nth(i).click();
      if (await page.locator("#empty").isVisible()) break;
    }
    if (await page.locator("#empty").isVisible()) assert.match(await page.locator("#empty").textContent(), /among the matches/);
    await kinds.first().click();
    assert.equal(await page.locator("#list .card").count(), all);

    // by keyboard alone: ask, move to a match, open it
    await page.evaluate(() => (window.lastSearch = null));
    await page.fill("#q", "brown leather belt with a silver buckle");
    await page.press("#q", "Enter");
    await page.waitForFunction(() => window.lastSearch);
    await page.evaluate(() => (window.lastView = null));
    await page.locator("#list .card").nth(2).focus();
    await page.keyboard.press("Enter");
    assert.equal(await page.evaluate(() => window.lastView.item), Number(await page.locator("#list .card").nth(2).getAttribute("data-item")));
    if (small) await page.keyboard.press("Escape");

    // an empty box goes back to all products
    await page.fill("#q", "");
    await page.click("#ask button");
    assert.equal(await page.locator("#head").textContent(), "All products");
    assert.ok((await page.locator("#list .card").count()) === 30);
    await check("all products");

    await page.click("#how-open");
    assert.ok(await page.locator("#how").isVisible());
    assert.ok((await page.locator("#found tr").count()) === 5);
    await check("how it was measured");
    if (shots && name !== "narrow") await page.screenshot({ path: `${shots}/how-${viewport.width}.png` });
    await page.click("#how-close");
    assert.deepEqual(errors, []);
    console.log(`${name}: passed, type sizes ${first.sizes.join(" ")}`);
    await page.close();
  }
} finally {
  await browser.close();
  server.close();
}
