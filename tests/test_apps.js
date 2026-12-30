// node tests/test_apps.js : checks the model code inside both pages
const fs=require("fs"),path=require("path"),assert=require("assert");
const code=f=>fs.readFileSync(path.join(__dirname,"..",f),"utf8").match(/<script>([\s\S]*?)<\/script>/)[1];
const bg=new Function(code("05_virtual_basal_ganglia/index.html")+"return steady;")();
const s=(da,dbs,naive=false,ctx=0.8)=>bg({da,ctx,dbs,naive}).thal;
const healthy=s(.5,0),pd=s(.1,0),dbs=s(.1,.8),naive=s(.1,.8,true);
console.log("movement drive",{healthy,pd,dbs,naive});
assert(pd<healthy-0.2,"low dopamine should reduce drive");
assert(dbs>pd+0.15,"DBS should restore drive");
assert(naive<pd,"naive excitation should worsen it");
for(let da=0.1,last=-1;da<=0.91;da+=0.1){const v=s(da,0);assert(v>=last-1e-9,"drive should rise with dopamine");last=v;}

const lab=new Function(code("06_forgetting_curve_lab/index.html")+"return {fitAll,MODELS};")();
let seed=1;const rnd=()=>(seed=seed*16807%2147483647)/2147483647;
const data=[1,5,20,60,360,1440,4320,10080].flatMap(t=>Array.from({length:200},()=>({t,c:rnd()<0.95*Math.pow(1+t/15,-0.22)?1:0})));
const fits=lab.fitAll(data);
console.log(fits.map(f=>[f.name,+f.aicc.toFixed(1)]));
assert.strictEqual(fits[0].name,"Power","should recover the generating model");
fs.writeFileSync("/tmp/sim.csv","cue,target,planned_min,studied_ms,tested_ms,elapsed_min,correct,response\n"+data.map(d=>`a,b,${d.t},1,2,${d.t},${d.c},x`).join("\n"));
fs.writeFileSync("/tmp/jsfit.json",JSON.stringify(fits.map(f=>[f.name,f.aicc])));
