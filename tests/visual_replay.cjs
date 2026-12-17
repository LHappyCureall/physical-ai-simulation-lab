// Optional real Chromium check of the packaged offline V6 replay.
const {chromium}=require("playwright");
const assert=require("node:assert/strict");
const path=require("node:path");
const {pathToFileURL}=require("node:url");
(async()=>{
  const browser=await chromium.launch({headless:true,channel:process.env.CHROME_CHANNEL});
  try {
    const page=await browser.newPage({viewport:{width:1360,height:900}});
    const errors=[];
    page.on("pageerror",e=>errors.push(e.message));
    await page.route("https://**/*",r=>r.abort());
    await page.goto(pathToFileURL(path.resolve("reference/visual/replay.html")).href);
    assert.equal(await page.locator(".board").count(),4);
    assert.equal(await page.locator("#case option").count(),7);
    if(process.argv[2]) await page.screenshot({path:process.argv[2],fullPage:true});
    for (let n=0;n<7;n++){
      await page.selectOption("#case",String(n));
      await page.click("#reset");
      await page.click("#later");
      assert.ok(Number(await page.inputValue("#timeline"))>=1);
      await page.click("#next");
      await page.click("#previous");
      for(const tick of [0,3,6,30,120]){
        await page.locator("#timeline").fill(String(tick));
        assert.doesNotMatch(await page.locator("body").innerText(),/NaN|undefined|Infinity/);
      }
    }
    await page.setViewportSize({width:385,height:850});
    assert.ok(await page.evaluate(()=>document.body.scrollWidth<=innerWidth));
    assert.deepEqual(errors,[]);
    console.log("Verified 7 visual sequences, timeline, collision navigation and mobile layout.");
  } finally {await browser.close();}
})().catch(e=>{console.error(e);process.exitCode=1});
