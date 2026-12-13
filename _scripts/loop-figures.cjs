// Run with node _scripts/loop-figures.cjs. No dependencies.
const fs = require('node:fs');
const path = require('node:path');
const assert = require('node:assert/strict');
const out = path.join(__dirname, '../assets/images/loop');
const ink = '#183e43', teal = '#126958', blue = '#255b9a', orange = '#b84b21';
const mint = '#d6eee5', sky = '#dfeafa', peach = '#fce5d7', muted = '#536b6a';
let elements = [];
function box(x,y,w,h,fill,r=8,stroke='none') {
  elements.push(`<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="${r}" fill="${fill}" stroke="${stroke}"/>`);
}
function label(x,y,value,color=ink,size=21,anchor='middle') {
  elements.push(`<text x="${x}" y="${y+size*0.34}" text-anchor="${anchor}" font-size="${size}" fill="${color}">${value}</text>`);
}
function cell(cx,cy,w,h,value,fill=mint,color=teal,size=22) {
  box(cx-w/2,cy-h/2,w,h,fill);
  label(cx,cy,value,color,size);
}
function arrow(x,y,x2,y2) {
  elements.push(`<path d="M${x} ${y} L${x2} ${y2}" fill="none" stroke="${muted}" stroke-width="2" marker-end="url(#head)"/>`);
}
function save(name,title,h) {
  fs.writeFileSync(path.join(out,name+'.svg'),`<svg xmlns="http://www.w3.org/2000/svg" width="680" height="${h}" viewBox="0 0 680 ${h}" font-family="Arial, sans-serif" font-weight="600">
<title>${title}</title>
<defs><marker id="head" markerWidth="6" markerHeight="6" refX="5" refY="3" orient="auto"><path d="M0 0L6 3L0 6Z" fill="${muted}"/></marker></defs>
<rect width="680" height="${h}" fill="#f4f8f5"/>
${elements.join('\n')}
</svg>\n`);
  elements = [];
}

// A possible internal algorithm, not a measurement of learned states.
const lookup = { A:'F', F:'C', C:'H' };
const steps = ['A'];
while (steps.length < 4) steps.push(lookup[steps.at(-1)]);
assert.equal(steps.join(''),'AFCH');
label(24,54,'CoT',ink,24,'start');
label(24,164,'Loop',ink,24,'start');
box(216,112,283,104,'none',14,blue);
steps.forEach((s,i)=>{
  const x = 142 + 145*i;
  for (const y of [54,164]) {
    if(i) arrow(x-96,y,x-52,y);
    const hidden = y===164 && (i===1 || i===2);
    cell(x,y,88,52,s,i===3?peach:hidden?sky:mint,i===3?orange:hidden?blue:teal,26);
  }
});
label(358,244,'F, C  ·  hidden states',blue,20);
save('lookup','Three lookups with or without writing the intermediate nodes',270);

const tokens = [...'abcdef'];
const depth = [1,2,3,1,2,3];
const passes = [1,2,3];
const active = r => tokens.filter((_,i)=>depth[i]>=r);
const count = passes.map(r=>active(r).length);
assert.deepEqual(count,[6,4,2]);
assert.equal(count.reduce((a,b)=>a+b),12);
const col = i=>160+76*i;
const colors = [teal,blue,orange];
const fills = [mint,sky,peach];
tokens.forEach((s,i)=>label(col(i),35,s,ink,24));
passes.forEach((r,j)=>{
  const y=90+69*j;
  label(25,y,'Pass '+r,muted,20,'start');
  tokens.forEach((s,i)=>{
    if(depth[i]>=r) {
      if(j) arrow(col(i),y-45,col(i),y-28);
      cell(col(i),y,62,46,s+'₀₁₂₃'[r],fills[j],colors[j],24);
    } else label(col(i),y,'–','#93a6a2');
  });
  label(620,y,'× '+count[j],colors[j],23);
});
save('routing','Active tokens at each recursion',276);

// Show both queries to make the causal constraint visible even for shared KV.
const visible = (query,r,shared)=>active(shared?1:r).filter(s=>tokens.indexOf(s)<=tokens.indexOf(query));
assert.deepEqual(visible('c',3,true),['a','b','c']);
assert.deepEqual(visible('c',3,false),['c']);
assert.deepEqual(visible('f',3,false),['c','f']);
assert.deepEqual(visible('f',3,true),tokens);
[false,true].forEach((shared,k)=>{
  const top=32+k*183;
  label(26,top,shared?'Shared KV   ·   pass 1':'Separate KV   ·   pass 3',ink,22,'start');
  active(3).forEach((q,j)=>{
    const y=top+53+54*j;
    const keys=visible(q,3,shared);
    label(26,y,'Q('+q+'₃)',muted,22,'start');
    tokens.forEach((s,i)=>{
      if(keys.includes(s))cell(col(i),y,62,44,s+(shared?'₁':'₃'),shared?mint:peach,shared?teal:orange,24);
      else label(col(i),y,'–','#93a6a2');
    });
    label(624,y,'× '+keys.length,muted,20);
  });
});
save('kv-reads','Keys visible to c and f in pass three under causal attention',384);

const capacity = 96;
const loads = count.map(n=>capacity*n/count[0]);
const extra=capacity-loads[2];
assert.deepEqual([...loads,extra],[96,64,32,64]);
const scale=5;
loads.forEach((n,i)=>{
  const y=47+57*i;
  label(26,y,'Pass '+(i+1),ink,21,'start');
  box(145,y-22,480,44,'#e3eae7');
  cell(145+n*scale/2,y,n*scale,44,n,colors[i],'white');
});
label(26,251,'Mixed',ink,21,'start');
cell(225,251,160,50,loads[2]+' · P3',orange,'white');
cell(467,251,316,50,extra+' · P1',teal,'white');
arrow(225,187,225,222);
save('batching','One shared projection with 32 third-pass and 64 first-pass rows',306);

// Reproduce the Q-branch arithmetic in the article.
const mix=(weights,vectors)=>[0,1].map(i=>weights.reduce((v,w,j)=>v+w*vectors[j][i],0));
const x=mix([.5,.2,.3],[[1,1],[1,-1],[-1,1]]);
const m=mix([.25,.75],[[1,-1],[-1,1]]);
const mul=(a,b)=>a.map((v,i)=>v*b[i]);
const keep=mul(x,[1,.8]), gain=mul(m,[.4,.2]);
const result=keep.map((v,i)=>v+gain[i]);
const fmt=v=>'['+v.map(n=>Number(n.toFixed(2))).join(', ')+']';
assert.equal(fmt(result),'[0.2, 0.58]');
[166,514].forEach((cx,i)=>{
  const c=i?blue:teal, fill=i?sky:mint;
  label(cx,31,i?'Pass 1 · message':'Pass 2 · L8',c,22);
  cell(cx,82,288,52,i?'Block 2, Block 3':'Embed, Prelude, L7',fill,c,21);
  arrow(cx,111,cx,138);
  label(cx,164,(i?'m = ':'x = ')+fmt(i?m:x),ink,22);
  label(cx,208,i?'× gain  [0.4, 0.2]':'× keep  [1, 0.8]',muted,20);
  arrow(cx,229,cx,249);
  cell(cx,278,234,48,fmt(i?gain:keep),fill,c);
  arrow(cx,306,i?389:291,349);
});
cell(340,378,288,50,'x′ = '+fmt(result),peach,orange);
label(340,319,'+',ink,31);
arrow(340,406,340,428);
label(340,454,'Q projection',ink,22);
save('message','Inputs and gated contributions to the query projection at layer eight',485);
