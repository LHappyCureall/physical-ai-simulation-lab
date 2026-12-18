// Optional audit. Run from the repository root with Playwright installed.
const {chromium} = require("playwright");
const assert = require("node:assert/strict");
const path = require("node:path");
const {pathToFileURL} = require("node:url");

(async () => {
  const browser = await chromium.launch({
    headless:true, channel:process.env.CHROME_CHANNEL, args:["--disable-gpu"]
  });
  try {
    const page = await browser.newPage({viewport:{width:1380,height:1130}});
    const errors = [];
    page.on("pageerror", e => errors.push(e.message));
    await page.route(/^https?:/, route => {
      errors.push("External request " + route.request().url());
      return route.abort();
    });
    await page.goto(pathToFileURL(path.resolve("reference/impact/replay.html")).href);
    assert.equal(await page.getAttribute("[aria-pressed=true]", "data-mode"), "learned");
    assert.equal(await page.locator("[data-mode]").count(), 6);
    const examples = await page.locator("#scene option").allTextContents();
    assert.ok(examples.length > 0);
    assert.equal(new Set(examples).size, examples.length);
    for (let i = 0; i < examples.length; i++) {
      await page.selectOption("#scene", String(i));
      const result = await page.evaluate(index => {
        const sample = JSON.parse(document.querySelector("#data").textContent)[index];
        const read = id => document.getElementById(id).textContent;
        const slider = document.getElementById("scrub");
        function seek(frame) {
          slider.value = frame;
          slider.dispatchEvent(new Event("input"));
        }
        const mistakes = [];
        if (sample.attrs.length !== document.querySelectorAll("#bodyRows tr").length) mistakes.push("bodies");
        for (const button of document.querySelectorAll("[data-mode]")) {
          const key = button.dataset.mode;
          button.click();
          for (const frame of [0, 29, 30, 31, 153, 299, 300]) {
            seek(frame);
            let sum = 0;
            for (const [j,[x,y]] of sample.truth[frame].entries()) {
              const [px,py] = sample[key][frame][j];
              const error = Math.hypot(px-x,py-y);
              sum += error;
              if (Math.abs(parseFloat(read("error-"+j))-error) > .00501) mistakes.push("body error");
              const force = frame < 300 ? Math.hypot(...sample.actions[frame][j]).toFixed(2)+" N" : "—";
              if (read("force-"+j) !== force) mistakes.push("force");
            }
            const value = sum/sample.attrs.length;
            if (Math.abs(+read("now")-value) > .00501 || read("v-"+key) !== read("now")+" mm") {
              mistakes.push(key+" error at "+frame);
            }
            if (read("time") !== (frame/30).toFixed(2)+" s") mistakes.push("time");
          }
        }
        const lanes = Array.from(document.querySelectorAll(".lane"));
        lanes.forEach((button, track) => {
          const frames = sample.events.flatMap((row,j)=>row[track] ? [j+1] : []);
          if (button.disabled !== !frames.length) mistakes.push("event controls");
          if (parseInt(button.querySelector("b").textContent) !== frames.length) mistakes.push("event count");
          if (!frames.length) return;
          seek(0);
          button.click();
          if (+slider.value !== frames[0]) mistakes.push("first event");
          seek(frames.at(-1));
          button.click();
          if (+slider.value !== frames[0]) mistakes.push("event wrap");
        });
        return {id:sample.id, count:lanes.length, mistakes};
      }, i);
      assert.deepEqual(result, {id:examples[i], count:4, mistakes:[]});
    }
    await page.click("#next");
    assert.equal(await page.inputValue("#scene"), "0");
    await page.click("#prev");
    assert.equal(await page.inputValue("#scene"), String(examples.length-1));
    await page.locator("#scrub").fill("20");
    await page.click("#step");
    assert.equal(await page.inputValue("#scrub"), "21");
    await page.click("#back");
    await page.selectOption("#speed", "1");
    await page.click("#play");
    await page.waitForFunction(() => +document.getElementById("scrub").value > 20);
    await page.click("#play");
    await page.uncheck("#ghost");
    await page.check("#ghost");
    await page.click('[data-mode="learned"]');
    await page.locator("#scrub").fill("129");
    await page.click("#chart", {position:{x:20,y:30}});
    assert.ok(+await page.inputValue("#scrub") < 129);
    await page.locator("#scrub").fill("129");
    for (const width of [1380, 1070, 830, 600, 411, 375, 320]) {
      await page.setViewportSize({width,height:1130});
      assert.ok(await page.evaluate(() => document.body.scrollWidth <= innerWidth), String(width));
      assert.ok(await page.evaluate(() => [...document.querySelectorAll("[data-mode]")].every(
        b => b.scrollWidth <= b.clientWidth + 1 && b.offsetHeight <= 38
      )), "Forecast labels clipped or wrapped at " + width);
      assert.doesNotMatch(await page.innerText("body"), /NaN|undefined|Infinity/);
      if (process.argv[2] && [1380,375].includes(width)) {
        await page.screenshot({path:process.argv[2]+"impact"+width+".png",fullPage:true,timeout:10000});
      }
    }
    assert.deepEqual(errors, []);
    console.log("Verified", examples.length, "examples, six modes, event navigation, playback and mobile offline.");
  } finally {
    await browser.close();
  }
})().catch(e => {console.error(e); process.exitCode=1});
