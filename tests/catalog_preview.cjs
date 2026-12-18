// Optional browser check. Start python -m asset_lab.catalog --serve first.
const {chromium}=require("playwright");
const assert=require("node:assert/strict");
const path=require("node:path");
const fs=require("node:fs/promises");
(async()=>{
  const browser=await chromium.launch({headless:true,channel:process.env.CHROME_CHANNEL});
  try {
    const page=await browser.newPage({viewport:{width:1360,height:900}});
    const errors=[];
    page.on("pageerror",e=>errors.push(e.message));
    await page.goto(process.argv[2]||"http://127.0.0.1:8731/");
    await page.waitForSelector("#usda:enabled");
    for(const kind of ["crate","worktable","shelving"]){
      await page.click('[data-kind="'+kind+'"]');
      await page.waitForSelector("#usda:enabled");
      assert.match(await page.innerText("#spec"),new RegExp("^"+kind+" "));
      await page.locator("#view").press("ArrowRight");
      await page.click("#home");
      await page.waitForFunction(()=>document.querySelector("#view").width>600);
      if(process.argv[3])await page.screenshot({path:path.join(process.argv[3],kind+".png")});
      await page.click("#wire");
      await page.fill("#gap","78");
      assert.equal(await page.innerText("#gapLabel"),"78%");
      await page.click("#wire");
      await page.fill("#mass","-1");
      await page.waitForFunction(()=>document.querySelector("#status").textContent.includes("Mass"));
      assert.ok(await page.isDisabled("#usda"));
      await page.fill("#mass","32.5");
      await page.waitForSelector("#usda:enabled");
      for(const [ext,re] of [["usda",/physics:mass = 32\.5/],["urdf",/<mass value="32\.5"/],["json",/mass=32\.5/]]){
        const [download]=await Promise.all([page.waitForEvent("download"),page.click("#"+ext)]);
        assert.equal(download.suggestedFilename(),kind+"."+ext);
        assert.match(await fs.readFile(await download.path(),"utf8"),re);
      }
    }
    await page.setViewportSize({width:385,height:850});
    await page.click("#home");
    assert.ok(await page.evaluate(()=>document.body.scrollWidth<=innerWidth));
    if(process.argv[3])await page.screenshot({path:path.join(process.argv[3],"mobile.png"),fullPage:true});
    assert.deepEqual(errors,[]);
    console.log("Verified 3 templates, field validation, 9 downloads and mobile width.");
  } finally {await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
