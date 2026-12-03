// node report/make_pdf.js -> report/Rama_llama_final_report.pdf (+ page previews)
const { chromium } = require('playwright');
const path = require('path');
(async () => {
  const browser = await chromium.launch();
  const page = await browser.newPage({ viewport: { width: 682, height: 1000 } });
  await page.emulateMedia({ media: 'print' });
  await page.goto('file://' + path.join(__dirname, 'report.html'), { waitUntil: 'networkidle' });
  // does the text page fit on one Letter page? (11in - 1.2in margins = 9.8in = 940.8 CSS px)
  const h = await page.evaluate(() => document.querySelector('.page1').getBoundingClientRect().height);
  const words = await page.evaluate(() => document.querySelector('.page1').innerText.split(/\s+/).length);
  console.log('page-1 text height', Math.round(h), 'px of 940 available |', words, 'words');
  await page.pdf({ path: path.join(__dirname, 'Rama_llama_final_report.pdf'), format: 'Letter', printBackground: true,
                   margin: { top: '0.6in', bottom: '0.6in', left: '0.7in', right: '0.7in' } });
  await browser.close();
})();
