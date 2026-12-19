"use strict";
const $ = id => document.getElementById(id);
const pct = x => (x*100).toFixed(2)+"%";
const readable = s => s.replaceAll("_"," ").replace(/([a-z])([A-Z])/g,"$1 $2");
let meta, file, output, page=0, single=false, expanded=false, generation=0, busy=false;
function node(tag, text, cls=""){
  const e=document.createElement(tag);e.textContent=text;e.className=cls;return e;
}
for(let i=-8;i<=8;i++){
  const y=i*13;
  const ring=document.createElementNS("http://www.w3.org/2000/svg","ellipse");
  ring.setAttribute("cy",y);ring.setAttribute("rx",Math.sqrt(115**2-y*y));ring.setAttribute("ry",10);
  $("mesh").append(ring);
  if(i>=0){
    const meridian=ring.cloneNode();
    meridian.setAttribute("cy",0);meridian.setAttribute("rx",i*14.4);meridian.setAttribute("ry",115);
    $("mesh").append(meridian);
  }
}
function bars(id,entries,importance=false){
  const area=$(id);area.replaceChildren();
  const max=importance?Math.max(...entries.map(e=>Math.abs(e[1])),0.0001):1;
  for(const [label,value] of entries){
    const item=node("div","","bar"),line=node("div","","row"),track=node("div","","track"),fill=node("i","");
    line.append(node("span",label),node("b",importance?(value*100).toFixed(2)+" pp":pct(value)));
    fill.style.width=Math.abs(value)/max*100+"%";
    if(value<0)fill.style.background="#b85a3b";
    track.append(fill);item.append(line,track);area.append(item);
  }
}
function showImportance(){
  bars("importance",Object.entries(meta.importance).slice(0,expanded?30:6).map(([k,v])=>[readable(k),v]),true);
  $("expand").textContent=expanded?"Show fewer":"Show all features";
}
function populate(){
  $("health").textContent="Model online";
  $("version").textContent="v"+meta.version;
  $("modelName").textContent=readable(meta.winner);
  $("rows").textContent=meta.rows.toLocaleString("en-US")+" holdout records";
  bars("metrics",[["Accuracy",meta.accuracy],["Macro precision",meta.metrics.precision_score],["Macro recall",meta.metrics.recall_score],["Macro F1",meta.metrics.f1_score]]);
  $("cv").textContent=meta.folds+"-fold cross-validation · Mean macro F1";
  bars("models",Object.entries(meta.models).sort((a,b)=>b[1]-a[1]).map(([k,v])=>[readable(k),v]));
  const [[a,b],[c,d]]=meta.matrix;
  ["","Phishing","Legitimate","Phishing",a,b,"Legitimate",c,d].forEach((v,i)=>$("matrix").append(node(typeof v==="number"?"b":"span",v,i===4||i===8?"hit":"")));
  $("correct").textContent=(a+d).toLocaleString("en-US")+" correct · "+(b+c)+" incorrect";
  showImportance();
  for(const field of meta.fields){
    const label=node("label",readable(field)),select=document.createElement("select");
    select.name=field;select.required=true;select.disabled=true;
    select.add(new Option("Select",""));
    for(const value of [-1,0,1])select.add(new Option(String(value),String(value)));
    label.append(select);$("fields").append(label);
  }
  $("run").disabled=false;
}
function route(){
  const performance=location.hash==="#performance";
  $("analyzer").hidden=performance;$("performance").hidden=!performance;
  $("results").hidden=performance||!output;
  $("title").textContent=performance?"Model performance":"Phishing detection";
  $("kicker").textContent=performance?"MODEL EVALUATION":"WEBSITE SECURITY";
  $("subtitle").textContent=performance?"Compare classifiers and inspect holdout results.":"Analyze website features for signs of phishing.";
  document.querySelectorAll("nav a").forEach((a,i)=>a.classList.toggle("active",i===(performance?1:0)));
  window.scrollTo(0,0);
}
function clear(){
  generation++;output=null;$("results").hidden=true;$("error").hidden=true;
}
function showError(message){$("error").textContent=message;$("error").hidden=false;}
function mode(value){
  clear();single=value;$("batchPanel").hidden=single;$("singlePanel").hidden=!single;
  $("batch").setAttribute("aria-pressed",!single);$("single").setAttribute("aria-pressed",single);
  for(const select of $("fields").querySelectorAll("select"))select.disabled=!single;
}
function choose(f){
  clear();file=null;$("filename").textContent="Drop a CSV file here";
  $("hint").textContent="or browse files to upload";
  if(!f||!f.name.toLowerCase().endsWith(".csv"))return showError("Select one CSV file.");
  if(!f.size||f.size>meta.max_bytes)return showError("Choose a non-empty file up to 5 MiB.");
  file=f;$("filename").textContent=f.name;$("hint").textContent="Ready · Click to replace";
}
function render(){
  const total=output.length,risk=output.filter(r=>r.prediction===-1).length;
  $("summary").textContent=risk+" likely phishing · "+(total-risk)+" likely legitimate";
  $("predictions").replaceChildren();
  for(const r of output.slice(page*10,page*10+10)){
    const tr=node("tr",""),bad=r.prediction===-1;
    tr.append(node("td",r.row),node("td",bad?"Likely phishing":"Likely legitimate",bad?"risk":"ok"),node("td",pct(r.score)));
    $("predictions").append(tr);
  }
  $("page").textContent=(page+1)+" / "+Math.ceil(total/10);
  $("prev").disabled=!page;$("next").disabled=(page+1)*10>=total;$("pager").hidden=total<=10;
  $("results").hidden=location.hash==="#performance";
}
async function analyze(event){
  event.preventDefault();
  if(busy||!meta)return;
  clear();
  if(!single&&!file)return showError("Choose a CSV file or try the example.");
  const token=generation;
  busy=true;$("run").disabled=true;$("run").querySelector("span").textContent="Analyzing…";
  try{
    const data=new FormData();
    if(!single)data.set("file",file);
    const record=Object.fromEntries([...$("fields").querySelectorAll("select")].map(s=>[s.name,Number(s.value)]));
    const res=await fetch(single?"/api/predict":"/predict",{method:"POST",...(single?{headers:{"Content-Type":"application/json"},body:JSON.stringify(record)}:{body:data})});
    const json=await res.json();
    if(token!==generation)return;
    if(!res.ok)throw Error(typeof json.detail==="string"?json.detail:"Check your feature values.");
    output=single?[json]:json.results;page=0;render();
    if(!$("results").hidden){$("results").focus({preventScroll:true});$("results").scrollIntoView({block:"nearest"});}
  }catch(e){if(token===generation)showError(e.message);}
  finally{busy=false;$("run").disabled=false;$("run").querySelector("span").textContent="Run analysis";}
}
$("download").onclick=()=>{
  const csv=["row,prediction,label,score",...output.map(r=>[r.row,r.prediction,r.prediction===-1?"likely phishing":"likely legitimate",r.score].join(","))].join("\r\n");
  const a=document.createElement("a");a.href=URL.createObjectURL(new Blob([csv],{type:"text/csv"}));a.download="predictions.csv";a.click();setTimeout(()=>URL.revokeObjectURL(a.href),1000);
};
$("example").onclick=async()=>{
  if(!meta)return;
  clear();const token=generation;
  try{
    const response=await fetch("/sample.csv");if(!response.ok)throw Error();
    const text=await response.text();if(token!==generation)return;
    if(single){
      const values=text.split(/\r?\n/)[1].split(",");
      $("fields").querySelectorAll("select").forEach((s,i)=>s.value=values[i]);
    }else choose(new File([text],"sample.csv",{type:"text/csv"}));
    $("form").requestSubmit();
  }catch{showError("Example unavailable. Try uploading your own CSV.");}
};
$("prev").onclick=()=>{page--;render()};$("next").onclick=()=>{page++;render()};
$("batch").onclick=()=>mode(false);$("single").onclick=()=>mode(true);
$("fields").onchange=clear;
$("drop").onclick=()=>$("fileInput").click();
$("fileInput").onchange=e=>{if(e.target.files.length)choose(e.target.files[0]);e.target.value=""};
$("drop").ondragover=e=>{e.preventDefault();$("drop").classList.add("drag")};
$("drop").ondragleave=()=>$("drop").classList.remove("drag");
$("drop").ondrop=e=>{e.preventDefault();$("drop").classList.remove("drag");choose(e.dataTransfer.files.length===1?e.dataTransfer.files[0]:null)};
$("expand").onclick=()=>{expanded=!expanded;showImportance()};
$("form").onsubmit=analyze;
window.onhashchange=route;route();
$("run").disabled=true;
fetch("/api/model").then(r=>{if(!r.ok)throw Error();return r.json()}).then(data=>{meta=data;populate();mode(single)}).catch(()=>{
  $("health").textContent="Model offline";$("failure").hidden=false;
  $("failure").textContent="Cannot load the model. Check the published files and restart the server.";
});
