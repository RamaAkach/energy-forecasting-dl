// Screenshots of my Part 2 notebook's own outputs (rendered with: jupyter nbconvert --to html <notebook>).
// node report/notebook_screenshots.js <notebook.html>  ->  report/figures/nb_*.png
const { chromium } = require('playwright');
const path = require('path');
const html = process.argv[2];
const OUT = path.join(__dirname, 'figures');
// [cell index, what to capture, file name]
const SHOTS = [
  [16, 'table', 'nb_table_2025.png'],        // Part 6 scoreboard on 2025
  [18, 'table', 'nb_table_2026.png'],        // Part 7 one look at 2026
  [22, 'table', 'nb_table_misses.png'],      // Part 7 biggest misses
  [28, 'markdown', 'nb_your_turn.png'],      // what I tried
  [29, 'markdown', 'nb_part10.png'], [30, 'output', 'nb_part10_out.png'],
  [31, 'markdown', 'nb_part11.png'], [32, 'output', 'nb_part11_out.png'],
  [33, 'markdown', 'nb_part12.png'], [34, 'output', 'nb_part12_out.png'],
  [35, 'markdown', 'nb_part13.png'], [36, 'output', 'nb_part13_out.png'],
];
(async () => {
  const browser = await chromium.launch();
  const page = await browser.newPage({ viewport: { width: 860, height: 1000 }, deviceScaleFactor: 3 });
  await page.goto('file://' + path.resolve(html), { waitUntil: 'load' });
  // larger, darker text so the tables stay readable when placed in the report
  await page.addStyleTag({ content: `
    .jp-RenderedMarkdown, .jp-RenderedMarkdown td, .jp-RenderedMarkdown th { font-size: 16px !important; color: #000 !important; }
    .jp-RenderedMarkdown h2 { font-size: 21px !important; }
    table.dataframe, table.dataframe td, table.dataframe th { font-size: 16px !important; color: #000 !important; }
    .jp-OutputArea-output pre { font-size: 14px !important; color: #000 !important; }` });
  const cells = page.locator('.jp-Cell');
  for (const [i, kind, name] of SHOTS) {
    const cell = cells.nth(i);
    let target;
    if (kind === 'table') target = cell.locator('table.dataframe').last();
    else if (kind === 'output') target = cell.locator('.jp-OutputArea').first();
    else target = cell.locator('.jp-RenderedMarkdown').first();
    await target.scrollIntoViewIfNeeded();
    await target.screenshot({ path: path.join(OUT, name) });
    console.log('saved', name);
  }
  await browser.close();
})();
