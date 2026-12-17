// Compare automatic decisions and displayed scores against Python TFLite records.
const fs = require('node:fs'), assert = require('node:assert/strict'), path=require('node:path');
for(const name of ['samples','infer','dashboard'])require('../docs/demo/'+name+'.js');
const D=globalThis.MACHINEEAR;
assert.equal(D.examples.length,6);
for(const sample of D.examples)for(const mode of ['fp32','int8']){
  const filename='M1_seed11_'+mode+'_'+sample.condition+'.csv';
  const file=fs.readFileSync(path.join(__dirname,'../results/raw/quant_scores',filename),'utf8');
  const [header,...rows]=file.trim().split(/\r?\n/);
  const line=rows.find(row=>row.startsWith(sample.file+','));
  assert.ok(line,sample.file);
  const expected=Number(line.split(',')[header.split(',').indexOf('score')]);
  const actual=D.predict(sample,mode);
  assert.equal(sample.x.length,313*128);
  assert.ok(Math.abs(actual-expected)<0.0001);
  assert.equal(actual.toFixed(3),expected.toFixed(3));
  assert.equal(actual>=D.threshold,expected>=D.threshold);
  console.log(sample.file,sample.condition,mode,actual.toFixed(3));
}
