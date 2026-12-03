// Real screenshots of the OPIM 5509 leaderboard for the report (re-run Thu Dec 3 / Fri Dec 4).
// node report/screenshot_leaderboard.js  ->  report/figures/leaderboard_*.png, then: python report/build_report.py
const { chromium } = require('playwright');
const path = require('path');
const URL = 'https://storage.googleapis.com/opim5509-dl-leaderboard-f26/index.html';
const ME = 'Rama llama';
const OUT = path.join(__dirname, 'figures');

(async () => {
  const browser = await chromium.launch();
  const page = await browser.newPage({ viewport: { width: 1400, height: 1000 }, deviceScaleFactor: 2 });
  await page.goto(URL, { waitUntil: 'networkidle' });
  const updated = await page.evaluate(() => (document.body.innerText.match(/updated [^\n]*?\(Eastern\)/) || [''])[0]);

  // 1. Grading window (Final project tab): full table, unedited
  await page.click("button[data-tab='final']");
  const table = page.locator("[data-panel='final'] table").first();
  await table.screenshot({ path: path.join(OUT, 'leaderboard_final_full.png') });

  // 2. Same table, only my row + the grey yardstick rows (the rubric says not to name other students)
  await page.evaluate((me) => {
    document.querySelectorAll("[data-panel='final'] table tbody tr").forEach((r) => {
      const first = r.querySelector('td');
      const ranked = first && /^\d+$/.test(first.innerText.trim());
      if (ranked && !r.innerText.includes(me)) r.style.display = 'none';
    });
  }, ME);
  await table.screenshot({ path: path.join(OUT, 'leaderboard_final_myrow.png') });

  // 3. My ranges hour by hour (Part 2 tab): pick my nickname, 1 and 24 hours ahead
  await page.reload({ waitUntil: 'networkidle' });
  await page.click("button[data-tab='range']");
  const sel = page.locator("[data-panel='range'] select").first();
  const value = await sel.evaluate((s, me) => [...s.options].find((o) => o.text.includes(me)).value, ME);
  await sel.selectOption(value);
  for (const lead of ['1', '24']) {
    await page.locator(`[data-panel='range'] button[data-lead='${lead}']`).first().click();
    await page.waitForTimeout(400);
    const figs = page.locator("[data-panel='range'] figure");
    const n = await figs.count();
    for (let i = 0; i < n; i++) {
      const f = figs.nth(i);
      if (await f.isVisible()) { await f.screenshot({ path: path.join(OUT, `leaderboard_myrange_${lead}h.png`) }); break; }
    }
  }
  await browser.close();
  console.log('saved screenshots |', updated);
})();
