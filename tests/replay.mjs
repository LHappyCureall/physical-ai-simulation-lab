// Node-only checks of the generated data and UI handlers using a small DOM test double.
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {runInNewContext} from 'node:vm';
import {join} from 'node:path';

const dir = process.argv[2] || 'reference';
const html = readFileSync(join(dir, 'replay.html'), 'utf8');
const summary = JSON.parse(readFileSync(join(dir, 'summary.json')));
const source = html.split('<script>')[1].split('</script>')[0];
const elements = {};
class Element {
  constructor(value) {
    this.value = value;
    this.children = [];
    this.dataset = {};
    this.style = {};
    this.clientWidth = 400;
    this.clientHeight = 140;
    this.offsetWidth = 95;
    this.parts = {};
  }
  replaceChildren(...children) {this.children = children;}
  get lastElementChild(){return this.children.at(-1);}
  querySelector(s){return this.parts[s] ||= new Element();}
  querySelectorAll(){return this.children;}
  append(v){this.children.push(v);}
  prepend(v){this.children.unshift(v);}
  insertBefore(v){this.append(v);}
  removeAttribute(s){delete this[s];}
  setAttribute(s,v){this[s] = v;}
  remove(){}
}
for (const match of html.split('<script>')[0].matchAll(/ id="([^"]+)"/g)) elements[match[1]] = new Element();
for (const name of ['blind','mlp','fit','oracle','wide','guarded']) elements[name] = new Element();
for (const id of ['engines','splits']) {
  const group = html.split('id="'+id+'"')[1].split('</div>')[0];
  elements[id].replaceChildren(...Array.from(group.matchAll(/value="([^"]+)"/g), m=>new Element(m[1])));
}
let frame;
const api = runInNewContext(source + '\n;({data, getTrial:()=>trial, time:()=>t})', {
  Option:Element, performance:{now:()=>0}, window:{addEventListener(){}},
  requestAnimationFrame:f=>{frame=f;return 1;}, cancelAnimationFrame:()=>{},
  document:{getElementById:id=>elements[id], createElement:()=>new Element()},
});
let count = 0;
for (const phase of ['first','second']) {
  elements.experiment.onchange({target:{value:phase}});
  for (const engine of elements.engines.children) {
    engine.onclick();
    for (const button of elements.splits.children) {
      if (button.hidden) continue;
      button.onclick();
      const split = button.value;
      const group = split === 'OOD' && phase === 'second' ? 'heavy' : split;
      const stats = summary[phase][engine.value][group];
      const rows = api.data[phase][engine.value].filter(r=>r.split===split);
      assert.equal(rows.length, elements.object.children.length * 3);
      for (const key of Object.keys(rows[0].methods)) {
        const col = key === 'mlp' && phase==='second' ? 'original' : key;
        const actual = rows.filter(r=>r.methods[key].hit).length;
        assert.equal(actual, stats[col].hits);
        for (const row of rows) {
          const path = row.methods[key].x;
          assert.equal(path.length, 181);
          assert.ok(path.every(Number.isFinite));
          assert.equal(path[0], 0);
          count++;
        }
      }
      elements.goals.lastElementChild.onclick();
      assert.equal(api.getTrial().goal, .55);
      const id = api.getTrial().id;
      elements.next.onclick();
      assert.notEqual(api.getTrial().id,id);
      elements.prev.onclick();
      assert.equal(api.getTrial().id,id);
      elements.miss.onclick();
      assert.equal(api.getTrial().methods.mlp.hit, false);
      elements.focus.onclick();
      elements.slider.oninput({target:{value:0.25}});
      assert.equal(api.time(), .25);
      elements.speed.value = '1';
      elements.play.onclick();
      frame(500);
      assert.equal(api.time(), .75);
      frame(3500);
      assert.equal(api.time(), 3);
      elements.focus.onclick();
    }
  }
}
assert.equal(count,8064);
console.log('Passed 10 cohort views, '+count+' paths and UI handler checks.');
