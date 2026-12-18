// Usage: node tests/multiview_gallery.cjs path/to/index.html [screenshot.png]
const assert=require("node:assert/strict");
const path=require("node:path");
const {pathToFileURL}=require("node:url");
const {chromium}=require("playwright");

(async()=>{
  const browser=await chromium.launch({headless:true,channel:process.env.CHROME_CHANNEL});
  try{
    const page=await browser.newPage({viewport:{width:1380,height:1000}});
    const errors=[];
    page.on("pageerror",e=>errors.push(e.message));
    await page.route(/^https?:/,route=>{errors.push(route.request().url());return route.abort()});
    await page.goto(pathToFileURL(path.resolve(process.argv[2]||"reference/scene/index.html")).href);
    const ready=tag=>page.waitForFunction(key=>document.getElementById("viewport").dataset.ready===key,tag);
    const hash=()=>page.locator("#viewport").evaluate(c=>{
      const pixels=c.getContext("2d").getImageData(0,0,c.width,c.height).data;
      let opaque=0,h=0;
      for(let i=0;i<pixels.length;i+=104){
        if(pixels[i+3]!==255)continue;
        opaque++;
        h=(Math.imul(h,31)+pixels[i]+pixels[i+1])>>>0;
      }
      if(opaque<100)throw Error("Missing solid voxel geometry");
      return h;
    });
    const frames=()=>page.evaluate(()=>new Promise(r=>requestAnimationFrame(()=>requestAnimationFrame(()=>r()))));
    await ready("test_00-multi");
    if(process.argv[3])await page.screenshot({path:process.argv[3],fullPage:true});
    assert.equal(await page.locator(".thumb").count(),12);
    const initial=await hash();
    for(const mode of ["one","truth"]){
      await page.click("#"+mode);
      await ready("test_00-"+mode);
      assert.notEqual(await hash(),initial);
    }
    await page.click("#multi");
    await ready("test_00-multi");
    await page.press("#viewport","ArrowLeft");
    await frames();
    assert.notEqual(await hash(),initial);
    await page.click("#reset");
    assert.equal(await hash(),initial);
    await page.click("#plus");
    await frames();
    assert.notEqual(await hash(),initial);
    await page.click("#minus");
    await page.click("#reset");
    const first=await page.getAttribute("#photo","src");
    await page.click("#cam1");
    assert.notEqual(await page.getAttribute("#photo","src"),first);
    assert.notEqual(await hash(),initial);
    await page.click("#cam0");
    for(let i=0;i<12;i++){
      const id="test_"+String(i).padStart(2,"0");
      await page.selectOption("#scene",id);
      await ready(id+"-multi");
      await page.waitForFunction(()=>document.getElementById("photo").naturalWidth===512);
      for(const metric of ["oneScore","multiScore"]){
        const v=parseFloat(await page.textContent("#"+metric));
        assert.ok(v>=0&&v<=100);
      }
      await hash();
    }
    await page.click("#next");await ready("test_00-multi");
    await page.click("#prev");await ready("test_11-multi");
    await page.setViewportSize({width:370,height:820});
    await page.click("#test_04");await ready("test_04-multi");
    await frames();await hash();
    assert.ok(await page.evaluate(()=>document.body.scrollWidth<=innerWidth));
    assert.doesNotMatch(await page.locator("body").innerText(),/NaN|undefined|Infinity/);
    assert.deepEqual(errors,[]);
    console.log("Verified 12 scenes, all volume modes, camera directions, orbit, zoom, reset and mobile layout offline.");
  }finally{await browser.close()}
})().catch(error=>{console.error(error);process.exitCode=1});
