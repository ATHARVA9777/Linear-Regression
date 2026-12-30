import math
import pickle
from pathlib import Path

import pandas as pd
from flask import Flask, jsonify, request

BASE = Path(__file__).parent
app = Flask(__name__)

with open(BASE / "MultipleRegression.pkl", "rb") as f:
    model = pickle.load(f)

FEATURES = list(model.feature_names_in_)

PAGE = r'''<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Used car price estimator</title>
<link href="https://fonts.googleapis.com/css2?family=Unbounded:wght@500;700&family=Figtree:wght@400;600&display=swap" rel="stylesheet">
<style>
*{box-sizing:border-box}
body{margin:0;min-height:100vh;color:#eef2f6;font-family:Figtree,sans-serif;background:linear-gradient(180deg,#17283d,#0f1722 60%)}
main{max-width:1150px;margin:auto;padding:24px;display:grid;grid-template-columns:1.2fr 1fr;gap:24px}
h1{font:700 clamp(1.6rem,4vw,2.7rem)/1.15 Unbounded,sans-serif;margin:0 0 8px}
.stage{height:420px;cursor:grab;touch-action:pan-y;border-radius:20px;overflow:hidden;box-shadow:0 24px 50px #0008;margin:16px 0}
.price{font:700 clamp(2rem,5vw,3.2rem) Unbounded,sans-serif;color:#ffd29a}
.panel{background:#1b2736;border:1px solid #ffffff1a;border-radius:20px;padding:22px;box-shadow:0 24px 50px #0006;display:grid;grid-template-columns:1fr 1fr;gap:14px;align-content:start}
label{display:grid;gap:5px;font-weight:600;font-size:.9rem}
input,select{width:100%;padding:9px;border-radius:10px;border:1px solid #ffffff33;background:#0f1925;color:inherit;font:inherit}
input[type=range]{padding:0;accent-color:#f2a654}
.wide{grid-column:1/-1}
:focus-visible{outline:3px solid #7cc4ff}
@media(max-width:800px){main,.panel{grid-template-columns:1fr}.stage{height:270px}}
fieldset.panel{margin:0 0 18px;min-width:0}
legend{font:500 1rem Unbounded,sans-serif;padding:0 8px}
.field{display:flex;flex-direction:column;gap:6px;min-width:0}
small{color:#a9b8c8}.err,.down{color:#ff9a9a}.up{color:#86e3a6}
.entry{display:flex;align-items:center;gap:8px}
input[aria-invalid=true]{border-color:#ff9a9a}
.chips{display:flex;flex-wrap:wrap;gap:8px}
button{font:inherit;color:inherit;background:#0f1925;border:1px solid #ffffff33;border-radius:10px;padding:8px 12px;cursor:pointer;transition:background .25s,transform .15s,border-color .25s}
button:hover:enabled{border-color:#f2a654}
button:active:enabled{transform:scale(.96)}
button[aria-pressed=true]{background:#f2a654;color:#17212e;border-color:#f2a654}
button:disabled{opacity:.45;cursor:default}
input{transition:border-color .25s}
.result .price{transition:opacity .25s}.result.busy .price{opacity:.45}
@media(min-width:801px){.view{position:sticky;top:16px;align-self:start}}
@media(prefers-reduced-motion:reduce){*{transition:none!important}}
body::before{content:"";position:fixed;top:0;left:0;right:0;height:4px;background:#f2a654;transform-origin:left;transform:scaleX(var(--progress,0));z-index:5}
.panel{background-image:radial-gradient(240px circle at var(--mx,-300px) var(--my,-300px),#f2a65426,transparent)}
.reveal{opacity:0;transform:translateY(32px);transition:opacity .6s,transform .6s}
.reveal.seen{opacity:1;transform:none}
@media(max-width:800px){main{display:block;padding:16px}.stage{position:sticky;top:8px;z-index:3}.view{display:contents}}
@media(prefers-reduced-motion:reduce){.reveal{opacity:1;transform:none}}
form{max-width:1100px;margin:auto;padding:24px}
main{display:grid;grid-template-columns:repeat(3,1fr);gap:18px;max-width:none;padding:0}
main .panel{grid-template-columns:1fr;margin:0}
.actions{display:flex;justify-content:center;gap:12px;margin-top:22px}
button.go{background:#f2a654;color:#17212e;font:700 1.1rem Unbounded,sans-serif;padding:14px 40px}
.reveal-box{margin-top:12px}.reveal-box svg{width:100%;height:auto}
svg text{fill:#eef2f6;font-size:17px;font-weight:600}
svg .tag{fill:#17212e;font:700 28px Unbounded,sans-serif}
svg .name{fill:#a9b8c8;font-size:13px;font-weight:400}
.road{stroke:#ffffff55;stroke-width:4;stroke-dasharray:40 25}
.drive{animation:drive 1.5s cubic-bezier(.2,.7,.2,1) both}
.spin{animation:spin 1.5s cubic-bezier(.2,.7,.2,1) both}
.callout rect{fill:#1b2736;stroke:#ffffff2b}.callout circle{fill:#f2a654}
.callout path{stroke:#f2a654;stroke-width:2;stroke-dasharray:1;animation:draw .5s var(--d) both}
.callout rect,.callout text,.callout circle{animation:fade .5s var(--d) both}
.specs{display:none;grid-template-columns:1fr 1fr;gap:8px}.specs dd{margin:0;font-weight:600}
@keyframes drive{from{transform:translateX(-850px)}}
@keyframes spin{from{transform:rotate(-900deg)}}
@keyframes draw{from{stroke-dashoffset:1;opacity:0}}
@keyframes fade{from{opacity:0}}
@media(max-width:800px){form{padding:16px}main{display:grid;grid-template-columns:1fr;padding:0}.callout{display:none}.specs{display:grid}svg .tag{font-size:30px}}
@media(prefers-reduced-motion:reduce){.drive,.spin,.callout *{animation:none!important}}
.drive{animation:drive 1.9s cubic-bezier(.16,.75,.25,1) both}
.spin{animation:spin 1.9s cubic-bezier(.16,.75,.25,1) both}
.body{transform-origin:502px 405px;animation:brake 2.4s ease-out both}
.road{stroke:#8595a8;stroke-width:4;stroke-dasharray:45 35;fill:none;animation:road 1.9s cubic-bezier(.16,.75,.25,1) both}
.beam{animation:flash 1s 1.9s both}
.price-tag{transform-origin:501px 343px;animation:pop .5s 1.9s cubic-bezier(.2,1.6,.4,1) both}
.callout path{fill:none}
@keyframes drive{from{transform:translateX(-900px)}}
@keyframes spin{from{transform:rotate(-1100deg)}}
@keyframes brake{0%,55%{transform:none}72%{transform:rotate(1.6deg)}86%{transform:rotate(-.7deg)}100%{transform:none}}
@keyframes road{from{stroke-dashoffset:-900}}
@keyframes flash{0%,40%{opacity:0}20%,60%,100%{opacity:1}}
@keyframes pop{from{opacity:0;transform:scale(.3)}}
@media(prefers-reduced-motion:reduce){.drive,.spin,.body,.road,.beam,.price-tag,.callout *{animation:none!important}}
.reveal-box svg text{fill:#1d232b}.reveal-box svg .name{fill:#5d6673}
.reveal-box .callout rect{fill:#fffdf8;stroke:#22262c55}.reveal-box .callout path{stroke:#b4531f;stroke-width:1.6}.reveal-box .callout circle{fill:#b4531f}
.ink{fill:none;stroke:#22262c;stroke-width:1.9;stroke-linecap:round;stroke-linejoin:round;stroke-dasharray:1;animation:draw .8s var(--d) both}
.ink.bold{stroke-width:3.2}.ink.faint{stroke-width:1;opacity:.4}
.shade{animation:fade .8s 1.5s both}
@media(prefers-reduced-motion:reduce){.ink,.shade{animation:none!important}}
.ink{animation:none;transition:stroke-dashoffset .9s ease,visibility .2s}
.shade{animation:none;transition:opacity .8s}
.price-tag{animation-delay:.4s}
.live{position:sticky;top:6px;z-index:4;max-width:560px;margin:0 auto 18px;padding:8px;background:#17212e;border-radius:18px;box-shadow:0 12px 30px #0008;text-align:center}
.live svg{display:block;width:100%;height:auto;max-height:32vh}
.live progress{width:100%;height:6px;accent-color:#f2a654}.live span{display:block;font-size:.85rem}
.field{scroll-margin-top:36vh}
@media(prefers-reduced-motion:reduce){.ink,.shade{transition:none}}
.stage3d{position:relative;height:28vh;min-height:170px;background:#f5f2ea;border-radius:14px;overflow:hidden;cursor:grab;touch-action:none;color:#1d232b;text-align:left}
.stage3d canvas{display:block;width:100%;height:100%}
.stage3d.full{height:560px}
.stage3d svg{position:absolute;inset:0;width:100%;height:100%;pointer-events:none}
.stage3d path{fill:none;stroke:#b4531f;stroke-width:1.5}
.tag3d{position:absolute;top:0;left:0;width:170px;height:56px;padding:6px 10px;background:#fffdf8;border:1px solid #22262c55;border-radius:10px;pointer-events:none;transition:transform .25s,opacity .25s}
.tag3d small{display:block;color:#5d6673}.tag3d b{white-space:nowrap}
.reveal-box{text-align:center}.reveal-box .specs{text-align:left}
@media(max-width:700px){.stage3d.full{height:320px;touch-action:pan-y}.tag3d,.stage3d svg{display:none}.reveal-box .specs{display:grid}}
.stage3d.bg{position:fixed;inset:0;height:auto;z-index:-1;background:transparent;border-radius:0;pointer-events:none;filter:blur(1px);opacity:.85}
form .panel{background-color:#13203080;border-color:#ffffff30}
.meter{position:fixed;right:12px;bottom:12px;z-index:6;background:#17212eee;border:1px solid #ffffff30;border-radius:12px;padding:8px 14px;font-size:.85rem}
.meter progress{display:block;width:100%;accent-color:#f2a654}
form{padding-bottom:90px}.field{scroll-margin-top:0}
.result-page{max-width:1300px;margin:auto;padding:16px;text-align:center;animation:fade .6s}
.bar{display:flex;flex-wrap:wrap;gap:12px;align-items:center;justify-content:space-between}.bar h2{margin:0}
.result-page .stage3d.full{height:74vh;min-height:360px;margin-top:12px;background:radial-gradient(ellipse at 50% 55%,#fffdf8,#e8e2d4)}
.result-page .specs{display:grid;max-width:520px;margin:auto;text-align:left}
@media(max-width:700px){.result-page .stage3d.full{height:60vh;touch-action:pan-y}}
</style>
</head>
<body>
<div id="root"></div>
<script src="https://cdnjs.cloudflare.com/ajax/libs/react/18.3.1/umd/react.production.min.js"></script>
<script src="https://cdnjs.cloudflare.com/ajax/libs/react-dom/18.3.1/umd/react-dom.production.min.js"></script>
<script src="https://cdnjs.cloudflare.com/ajax/libs/three.js/r128/three.min.js"></script>
<script src="https://cdnjs.cloudflare.com/ajax/libs/babel-standalone/7.26.4/babel.min.js"></script>
<script type="text/babel">
const {useState,useEffect,useRef}=React;

// Names and codes from the training data (alphabetical label encoding).
// Brands and models are listed in the order they first appear in the dataset.
const CARS=[["Toyota",9,[["Corolla",15],["Innova",28],["Fortuner",23],["Yaris",57],["Camry",12],["Innova Crysta",29]]],["Honda",3,[["Civic",14],["City",13],["WR-V",52],["BR-V",10]]],["Ford",2,[["Mustang",30],["Endeavour",20],["Figo",22],["Aspire",9],["Ranger",36],["EcoSport",18]]],["Maruti",6,[["Swift",42],["Ertiga",21],["Vitara",51],["S-Cross",37]]],["Hyundai",4,[["Sonata",41],["Creta",16],["Verna",50],["Elantra",19],["Santro",39],["Venue",49]]],["Tata",8,[["Nexon",31],["Harrier",27],["Altroz",7],["Safari",38],["Tigor",46],["Tiago",45]]],["Mahindra",5,[["Scorpio",40],["Thar",44],["XUV300",56]]],["Volkswagen",10,[["Polo",33],["Tiguan",47],["Passat",32],["Ameo",8],["T-Roc",43],["Vento",48]]],["Audi",0,[["A4",4],["Q3",34],["A6",6],["A3",3],["Q7",35],["A5",5]]],["BMW",1,[["X1",53],["5 Series",1],["X3",54],["7 Series",2],["X5",55],["3 Series",0]]],["Mercedes",7,[["C-Class",11],["GLC",25],["E-Class",17],["GLE",26],["GLA",24]]]];
const CHOICES={
  Fuel_Type:[["Diesel", 0], ["Petrol", 1]],
  Transmission:[["Automatic", 0], ["Manual", 1]],
  Owner_Type:[["First", 0], ["Second", 1], ["Third", 2]]
};
const SLIDERS={Year:[2016,2021,1],Kilometers_Driven:[10000,60000,1000],Mileage:[10,25,1],Engine:[999,4951,1],Power:[68,396,1],Seats:[4,7,1]};
const LABELS={Brand:"Brand",Model:"Model",Year:"Year",Kilometers_Driven:"Kilometres driven",Fuel_Type:"Fuel",Transmission:"Transmission",Owner_Type:"Owner",Mileage:"Mileage (kmpl)",Engine:"Engine (cc)",Power:"Power (bhp)",Seats:"Seats"};
const START=Object.fromEntries(["Brand","Model","Year","Kilometers_Driven","Fuel_Type","Transmission","Owner_Type","Mileage","Engine","Power","Seats"].map(k=>[k,""]));

// Pointer position (-1 to 1) and scroll progress (0 to 1), shared with the 3D scene.
const POINT={x:0,y:0,scroll:0};
addEventListener("pointermove",e=>{
  if(e.pointerType!=="mouse") return;
  POINT.x=e.clientX/innerWidth*2-1; POINT.y=e.clientY/innerHeight*2-1;
  const p=e.target.closest(".panel");
  if(p){const r=p.getBoundingClientRect(); p.style.setProperty("--mx",e.clientX-r.left+"px"); p.style.setProperty("--my",e.clientY-r.top+"px");}
});
function onScroll(){
  const max=document.documentElement.scrollHeight-innerHeight;
  POINT.scroll=max>0?Math.min(1,Math.max(0,scrollY/max)):0;
  document.documentElement.style.setProperty("--progress",POINT.scroll);
}
addEventListener("scroll",onScroll,{passive:true});
addEventListener("resize",onScroll);

const GROUPS=[["Vehicle",["Brand","Model","Year","Owner_Type"]],["Usage and fuel",["Kilometers_Driven","Fuel_Type","Transmission","Mileage"]],["Performance and space",["Engine","Power","Seats"]]];
const HELP={Brand:"Car maker",Model:"Models for the chosen brand",Year:"Year of manufacture",Owner_Type:"Which owner the seller is",Kilometers_Driven:"Total odometer reading",Mileage:"Fuel economy",Engine:"Engine displacement",Power:"Maximum engine power",Seats:"Including the driver"};
const UNIT={Kilometers_Driven:"km",Mileage:"kmpl",Engine:"cc",Power:"bhp"};
const NAMES={Brand:"Brand",Model:"Model",Year:"Manufacturing year",Kilometers_Driven:"Distance driven",Fuel_Type:"Fuel type",Transmission:"Transmission",Owner_Type:"Ownership",Mileage:"Mileage",Engine:"Engine size",Power:"Power",Seats:"Seats"};
const rupees=n=>"₹"+Math.round(n).toLocaleString("en-IN");

function useTween(target){
  const [n,setN]=useState(target||0), from=useRef(target||0);
  useEffect(()=>{
    if(target===null) return;
    const a=from.current, t0=performance.now(); let id;
    const step=t=>{const p=Math.max(0,Math.min((t-t0)/600,1)), x=a+(target-a)*(1-Math.pow(1-p,3)); from.current=x; setN(x); if(p<1) id=requestAnimationFrame(step);};
    id=requestAnimationFrame(step);
    return ()=>cancelAnimationFrame(id);
  },[target]);
  return n;
}

function Field({k,value,onChange,error,brand}){
  let control;
  const list=k==="Brand"?CARS:k==="Model"?(brandOf(brand)?brandOf(brand)[2]:[]):null;
  if(list) control=<select id={k} value={value} disabled={!list.length} onChange={e=>onChange(Number(e.target.value))}><option value="" disabled>{list.length?"Select "+NAMES[k].toLowerCase():"Select a brand first"}</option>{list.map(o=><option key={o[1]} value={o[1]}>{o[0]}</option>)}</select>;
  else if(CHOICES[k]) control=<div className="chips" role="group" aria-label={NAMES[k]}>{CHOICES[k].map(([n,c])=><button type="button" key={c} aria-pressed={value===c} onClick={()=>onChange(c)}>{n}</button>)}</div>;
  else {
    const r=SLIDERS[k], num=e=>onChange(e.target.value===""?"":Number(e.target.value));
    control=<React.Fragment>
      <div className="entry"><input id={k} type="number" min={r?r[0]:0} max={r?r[1]:undefined} step={r?r[2]:1} value={value} onChange={num} aria-invalid={!!error}/>{UNIT[k]&&<span>{UNIT[k]}</span>}</div>
      {r&&<input type="range" aria-label={NAMES[k]} min={r[0]} max={r[1]} step={r[2]} value={value===""?r[0]:value} onChange={num}/>}
    </React.Fragment>;
  }
  return <div className="field">
    <label htmlFor={k}>{NAMES[k]}</label>
    {HELP[k]&&<small>{HELP[k]}</small>}
    {control}
    {error&&<small className="err">{error}</small>}
  </div>;
}

function check(k,x){
  if(x==="") return "Enter a value.";
  const r=SLIDERS[k];
  if(r && (x<r[0]||x>r[1])) return `Enter a value from ${r[0]} to ${r[1]}.`;
  return "";
}

const brandOf=code=>CARS.find(b=>b[1]===code);
const show=(k,x)=>k==="Brand"?brandOf(x)[0]:k==="Model"?CARS.flatMap(b=>b[2]).find(m=>m[1]===x)[0]:CHOICES[k]?CHOICES[k].find(c=>c[1]===x)[0]:(k==="Year"?String(x):x.toLocaleString("en-IN")+(UNIT[k]?" "+UNIT[k]:""));
const still=()=>matchMedia("(prefers-reduced-motion: reduce)").matches;

// Where each detail points on the 3D car: x is front to back, y is height, z is left to right.
const ANCHORS={Brand:[2.45,0.75,0],Model:[1.7,1.12,0.5],Year:[-2.35,1.15,0.6],Kilometers_Driven:[-1.5,0.45,1.02],Fuel_Type:[-1.8,1.1,0.9],
Transmission:[0.3,0.55,0.92],Owner_Type:[-2.44,0.8,-0.4],Mileage:[1.52,0.45,1.02],Engine:[1.8,1.1,-0.3],Power:[2.35,0.65,-0.6],Seats:[-0.3,1.5,0.75]};

// An original generic four-door coupe: curved profiles that taper towards the ends and roof, drawn as pencil strokes.
const taper=(x,y)=>(1-0.16*Math.pow(Math.min(1,Math.abs(x)/2.5),4))*(y>1.25?1-(y-1.25)*0.27:1-Math.max(0,0.7-y)*0.12);

function buildCar(group,ink,paper){
  const main=[], soft=[];
  const fill=new THREE.MeshBasicMaterial({color:paper,transparent:true,opacity:0,depthWrite:false,polygonOffset:true,polygonOffsetFactor:2,polygonOffsetUnits:2,side:THREE.DoubleSide});
  const V=(x,y)=>new THREE.Vector2(x,y);
  // start point, then [x,y] for a straight edge or [cx,cy,x,y] for a curve
  const curve=(list)=>{const p=new THREE.Path(); p.moveTo(...list[0]); list.slice(1).forEach(c=>c.length===4?p.quadraticCurveTo(...c):p.lineTo(...c)); return p.getSpacedPoints(90);};
  const put=(to,a,b)=>to.push(a[0],a[1],a[2],b[0],b[1],b[2]);
  const side=(pts,z,to=main,jit=0)=>[1,-1].forEach(k=>pts.slice(1).forEach((q,i)=>{
    const p=pts[i], at=(v,n)=>[v.x+Math.sin(n*0.23)*jit,v.y+Math.cos(n*0.17)*jit,k*z*taper(v.x,v.y)];
    put(to,at(p,i),at(q,i+1));
  }));
  const across=(x,y,z,to=main)=>{const w=z*taper(x,y); for(let i=0;i<10;i++){const a=-1+i/5,b=a+0.2; put(to,[x+0.05*(1-a*a),y,a*w],[x+0.05*(1-b*b),y,b*w]);}};
  const solid=(pts,half)=>{
    const geo=new THREE.ExtrudeGeometry(new THREE.Shape(pts),{depth:2,bevelEnabled:false}), p=geo.attributes.position;
    for(let i=0;i<p.count;i++) p.setZ(i,(p.getZ(i)-1)*half*taper(p.getX(i),p.getY(i)));
    group.add(new THREE.Mesh(geo,fill));
  };
  const body=curve([[-2.3,0.5],[-2.05,0.47],[-2.03,1.05,-1.5,1.05],[-0.97,1.05,-0.95,0.47],[0.97,0.47],[0.99,1.05,1.52,1.05],[2.05,1.05,2.07,0.47],[2.36,0.5],[2.52,0.56,2.48,0.76],[2.46,0.94,2.24,1.0],[1.8,1.13,0.95,1.19],[-1.9,1.25],[-2.36,1.24,-2.42,1.1],[-2.48,0.9,-2.44,0.7],[-2.42,0.54,-2.3,0.5]]);
  const cabin=curve([[-1.9,1.25],[0.95,1.19],[0.45,1.55,0.05,1.68],[-0.35,1.8,-0.8,1.7],[-1.35,1.58,-1.9,1.25]]);
  solid(body,0.95); solid(cabin,0.91);
  side(body,0.95); side(cabin,0.915);
  side(body,0.955,soft,0.022); side(cabin,0.92,soft,0.022);
  [[2.48,0.56],[2.48,0.76],[2.24,1.0],[0.95,1.19],[0.05,1.68],[-0.8,1.7],[-1.9,1.25],[-2.42,1.1],[-2.44,0.7],[-2.3,0.5]].forEach(p=>across(p[0],p[1],p[1]>1.35?0.915:0.95));
  const windows=[[[0.75,1.25],[0.35,1.53,0.0,1.62],[-0.2,1.67,-0.4,1.66],[-0.4,1.27],[0.75,1.25]],[[-0.52,1.27],[-0.52,1.66],[-0.95,1.62,-1.5,1.31],[-0.52,1.27]]];
  windows.forEach(w=>{side(curve(w),0.93); side(curve(w),0.93,soft,0.014);});
  // glass reflections
  [[0.4,1.3,0.15,1.52],[0.24,1.3,0.05,1.47],[-0.75,1.33,-0.95,1.55],[-0.9,1.33,-1.02,1.47]].forEach(l=>side(curve([[l[0],l[1]],[l[2],l[3]]]),0.932,soft));
  [[[0.92,1.18],[0.85,0.6]],[[0.85,0.6],[-0.3,0.6],[-0.36,1.23]],[[-0.3,0.6],[-0.95,0.6],[-1.0,1.05,-1.55,1.24]],[[0.1,1.08],[-0.1,1.08]],[[-0.8,1.09],[-1.0,1.09]],[[0.95,0.62],[-0.93,0.62]]].forEach(l=>side(curve(l),0.96));
  side(curve([[2.3,0.9],[0.6,1.06,-2.38,1.08]]),0.958);
  side(curve([[1.9,0.68],[0.2,0.76,-1.9,0.7]]),0.958,soft);
  side(curve([[0.4,1.68],[-0.35,1.83,-1.3,1.56]]),0.65);
  side(curve([[2.45,0.9],[2.22,0.99],[1.96,1.02],[2.16,0.9,2.47,0.84]]),0.94);
  side(curve([[-2.41,1.14],[-2.08,1.16],[-2.1,1.07],[-2.44,1.02]]),0.945);
  side(curve([[0.97,1.21],[1.01,1.37,0.82,1.36],[0.74,1.32,0.76,1.21],[0.97,1.21]]),1.1);
  [0.6,0.66,0.72].forEach(y=>across(2.48,y,0.45));
  // body shading
  for(let x=-0.85;x<0.85;x+=0.09) side(curve([[x,0.49],[x+0.07,0.59]]),0.962,soft);
  [-1.5,1.52].forEach(x=>[-0.93,0.93].forEach(z=>{
    const k=Math.sign(z), y=0.5, out=z+k*0.14;
    const m=new THREE.Mesh(new THREE.CylinderGeometry(0.44,0.44,0.28,48),fill); m.position.set(x,y,z); m.rotation.x=Math.PI/2; group.add(m);
    const P=(r,a,d=out)=>[x+0.93*r*Math.cos(a),y+0.93*r*Math.sin(a),d];
    const ring=(r,d,to=main,n=56)=>{for(let i=0;i<n;i++) put(to,P(r,i/n*2*Math.PI,d),P(r,(i+1)/n*2*Math.PI,d));};
    [0.47,0.34,0.31,0.09,0.05].forEach(r=>ring(r,out)); ring(0.47,z-k*0.14); ring(0.42,out,soft); ring(0.54,z+k*0.06,soft);
    for(let i=0;i<7;i++){const a=i*2*Math.PI/7; [-1,1].forEach(j=>put(main,P(0.09,a+j*0.3),P(0.31,a+j*0.09)));}
    for(let i=0;i<70;i++){const a=i*Math.PI/35; put(soft,P(0.36,a),P(0.45,a+0.12));}
  }));
  const layer=(arr,opacity)=>{const g=new THREE.BufferGeometry(); g.setAttribute("position",new THREE.Float32BufferAttribute(arr,3)); group.add(new THREE.LineSegments(g,new THREE.LineBasicMaterial({color:ink,transparent:true,opacity}))); return {geo:g,count:arr.length/3};};
  const a=layer(main,1), b=layer(soft,0.4);
  return {fill,draw:p=>[a,b].forEach(l=>l.geo.setDrawRange(0,2*Math.round(p*l.count/2)))};
}

function card(title,value,accent){
  const c=document.createElement("canvas"); c.width=420; c.height=150; const g=c.getContext("2d");
  g.fillStyle=accent?"#f2a654":"#fffdf8"; g.fillRect(0,0,420,150); g.strokeStyle="#b4531f"; g.lineWidth=8; g.strokeRect(4,4,412,142);
  g.textAlign="center"; g.fillStyle="#3f4854"; g.font="34px sans-serif"; g.fillText(title,210,54,390);
  g.fillStyle="#17212e"; g.font="700 58px sans-serif"; g.fillText(value,210,121,390);
  const map=new THREE.CanvasTexture(c);
  const sprite=new THREE.Sprite(new THREE.SpriteMaterial({map,depthTest:false,transparent:true})); sprite.renderOrder=3;
  return sprite;
}

function Car3D({progress,car,price,bg,spin}){
  const box=useRef(), canvas=useRef(), live=useRef({});
  live.current={progress,spin};
  useEffect(()=>{
    let gl; try{gl=new THREE.WebGLRenderer({canvas:canvas.current,antialias:true,alpha:true});}catch(e){return;}
    gl.setPixelRatio(Math.min(devicePixelRatio,2));
    const scene=new THREE.Scene(), cam=new THREE.PerspectiveCamera(30,1,0.1,100), group=new THREE.Scene(); scene.add(group);
    const model=bg?buildCar(group,0xe6eef8,0x142032):buildCar(group,0x22262c,0xf5f2ea);
    if(car){
      // Each detail has its own fixed spot around the car, ordered by where its part is.
      const keys=Object.keys(ANCHORS).sort((a,b)=>Math.atan2(ANCHORS[a][2],ANCHORS[a][0])-Math.atan2(ANCHORS[b][2],ANCHORS[b][0]));
      const line=new THREE.LineBasicMaterial({color:0xb4531f}), dot=new THREE.MeshBasicMaterial({color:0xb4531f,depthTest:false});
      keys.forEach((k,i)=>{
        const t=-Math.PI+(i+0.5)*2*Math.PI/keys.length, from=new THREE.Vector3(...ANCHORS[k]);
        const to=new THREE.Vector3(Math.cos(t)*4,i%2?3:0.2,Math.sin(t)*3.4);
        group.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints([from,to]),line));
        const d=new THREE.Mesh(new THREE.SphereGeometry(0.05,12,12),dot); d.position.copy(from); d.renderOrder=2; group.add(d);
        const c=card(NAMES[k],show(k,car[k])); c.position.copy(to); c.scale.set(1.5,0.54,1); group.add(c);
      });
      const p=card("Estimated price",rupees(price),true); p.position.set(0,3.9,0); p.scale.set(2.3,0.82,1); group.add(p);
    }
    const el=box.current; let drag=null, angle=0.65, tilt=car?0.45:0.28, shown=car?1:0, id, dist=12;
    el.onpointerdown=e=>{drag=[e.clientX,e.clientY]; el.setPointerCapture(e.pointerId);};
    el.onpointermove=e=>{if(drag){angle-=(e.clientX-drag[0])*0.01; tilt=Math.max(0.05,Math.min(1.2,tilt+(e.clientY-drag[1])*0.005)); drag=[e.clientX,e.clientY];}};
    el.onpointerup=el.onpointercancel=()=>drag=null;
    const size=()=>{const w=el.clientWidth,h=el.clientHeight; gl.setSize(w,h,false); cam.aspect=w/h; cam.updateProjectionMatrix(); dist=car?Math.max(14,18/(w/h)):Math.max(bg?8.5:9,(bg?12:16)/(w/h));};
    size(); addEventListener("resize",size);
    let last=performance.now();
    const tick=now=>{
      id=requestAnimationFrame(tick);
      const dt=Math.min((now-last)/1000,0.05); last=now;
      shown+=(live.current.progress-shown)*(still()?1:0.07);
      model.draw(shown);
      const o=Math.max(0,Math.min(1,(shown-0.75)*4.1)); model.fill.opacity=o; model.fill.depthWrite=o>0.97;
      if(bg){ if(!still()) angle=0.38+Math.sin(now/4000)*0.22; }
      else if(!drag && live.current.spin) angle+=dt*0.35;
      const y=car?1.6:1;
      cam.position.set(Math.sin(angle)*Math.cos(tilt)*dist,y+Math.sin(tilt)*dist,Math.cos(angle)*Math.cos(tilt)*dist); cam.lookAt(0,y,0);
      gl.render(scene,cam);
    };
    id=requestAnimationFrame(tick);
    return ()=>{cancelAnimationFrame(id); removeEventListener("resize",size); gl.dispose(); gl.forceContextLoss();};
  },[]);
  return <div ref={box} className={bg?"stage3d bg":car?"stage3d full":"stage3d"} role="img" aria-label={car?"Rotating 3D car with your details, estimated price "+rupees(price):Math.round(progress*100)+"% of the car sketched"}>
    <canvas ref={canvas}/>
  </div>;
}

function Result({car,price}){
  const [spin,setSpin]=useState(!still());
  const n=useTween(price);
  useEffect(()=>{scrollTo(0,0);},[]);
  return <section className="result-page">
    <div className="bar">
      <button type="button" onClick={()=>history.back()}>Back to details</button>
      <h2 className="price" aria-label={rupees(price)}>{rupees(n)}</h2>
      <button type="button" onClick={()=>setSpin(!spin)}>{spin?"Pause rotation":"Start rotation"}</button>
    </div>
    <Car3D progress={1} car={car} price={price} spin={spin}/>
    <p>Drag to see the car and your details from any side.</p>
    <dl className="specs">{Object.keys(ANCHORS).map(k=><React.Fragment key={k}><dt>{NAMES[k]}</dt><dd>{show(k,car[k])}</dd></React.Fragment>)}</dl>
  </section>;
}

function App(){
  const [v,setV]=useState(START);
  const [result,setResult]=useState(null);
  const [tried,setTried]=useState(false);
  const [note,setNote]=useState("");
  const [busy,setBusy]=useState(false);
  const run=useRef(0);
  const errors={}; Object.keys(START).forEach(k=>{const e=check(k,v[k]); if(e) errors[k]=e;});
  const filled=Object.keys(START).length-Object.keys(errors).length, progress=filled/Object.keys(START).length;
  const clear=()=>{run.current++; setResult(null); setNote(""); setBusy(false);};
  useEffect(()=>{
    onScroll();
    if(!window.IntersectionObserver) return;
    const io=new IntersectionObserver(list=>list.forEach(e=>{if(e.isIntersecting){e.target.classList.add("seen");io.unobserve(e.target);}}),{threshold:0.1});
    document.querySelectorAll(".panel").forEach(p=>{p.classList.add("seen");});
    return ()=>io.disconnect();
  },[]);
  const [route,setRoute]=useState("");
  useEffect(()=>{
    history.replaceState(null,"",location.pathname);
    const change=()=>setRoute(location.hash);
    addEventListener("hashchange",change); addEventListener("popstate",change);
    return ()=>{removeEventListener("hashchange",change); removeEventListener("popstate",change);};
  },[]);
  const page=result&&route==="#result";
  async function find(e){
    e.preventDefault(); clear(); setTried(true);
    if(Object.keys(errors).length){setNote(`Complete or correct the ${Object.keys(errors).length} highlighted details, then find the price.`);return;}
    const id=run.current, car={...v}; setBusy(true);
    let price=null, msg="";
    try{
      const r=await fetch("/predict",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(car)});
      const d=await r.json();
      if(!r.ok) msg=d.error; else if(d.price<=0) msg="The model gives zero or less for these details. Try different values."; else price=d.price;
    }catch(err){msg="Could not reach the server. Try again.";}
    if(id!==run.current) return;
    setBusy(false); setNote(msg); if(price!==null){setResult({car,price,id}); location.hash="result";}
  }
  if(page) return <Result key={result.id} car={result.car} price={result.price}/>;
  return <form onSubmit={find} noValidate>
    <h1>Used car price estimator</h1>
    <p>Each detail you enter draws more of the car. When it's complete, select Find price.</p>
    {<React.Fragment>
      <Car3D progress={progress} bg/>
      <div className="meter" aria-live="polite"><progress max="1" value={progress} aria-hidden="true"/>{filled} of {Object.keys(START).length} details entered, {Math.round(progress*100)}% sketched</div>
    </React.Fragment>}
    <main>{GROUPS.map(([title,keys])=><fieldset className="panel" key={title}>
      <legend>{title}</legend>
      {keys.map(k=><Field key={k} k={k} value={v[k]} brand={v.Brand} error={tried||v[k]!==""?errors[k]:""} onChange={x=>{clear();setV(o=>k==="Brand"?{...o,Brand:x,Model:""}:{...o,[k]:x})}}/>)}
    </fieldset>)}</main>
    <div className="actions">
      <button type="submit" className="go" disabled={busy}>{busy?"Finding price":"Find price"}</button>
      <button type="button" onClick={()=>{clear();setTried(false);setV(START)}}>Reset details</button>
    </div>
    <p role="status">{note}</p>
  </form>;
}
ReactDOM.createRoot(document.getElementById("root")).render(<App/>);
</script>
</body>
</html>
'''


@app.get("/")
def home():
    return PAGE


@app.post("/predict")
def predict():
    data = request.get_json(silent=True) or {}
    try:
        row = {name: float(data[name]) for name in FEATURES}
    except (KeyError, TypeError, ValueError):
        return jsonify(error="Fill in every field with a number."), 400
    if not all(math.isfinite(v) for v in row.values()):
        return jsonify(error="Values must be finite numbers."), 400
    price = float(model.predict(pd.DataFrame([row], columns=FEATURES))[0])
    return jsonify(price=price)


if __name__ == "__main__":
    app.run(debug=False)