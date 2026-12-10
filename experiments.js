const element = id => document.getElementById(id);
const models = new Map();
async function pipelineFor(task, model, report) {
  if (!models.has(task)) {
    const { pipeline, env } = await import('https://cdn.jsdelivr.net/npm/@xenova/transformers@2.17.2/dist/transformers.min.js');
    env.allowLocalModels = false;
    env.backends.onnx.wasm.numThreads = 1;
    models.set(task, pipeline(task, model, { progress_callback(event) {
      if (event.status === 'progress') report('Loading ' + event.file + ' · ' + Math.round(event.progress || 0) + '%');
    }}));
  }
  try { return await models.get(task); }
  catch (error) { models.delete(task); throw error; }
}
function bindRun(button, output, task) {
  element(button).onclick = async () => {
    const report = value => element(output).textContent = value;
    element(button).disabled = true;
    try { report('Preparing experiment…'); await task(report); }
    catch (error) { report('Could not complete this run. ' + error.message); }
    finally { element(button).disabled = false; }
  };
}
bindRun('generate', 'text-out', async report => {
  const prompt = element('prompt').value.trim();
  const temperature = Number(element('temp').value);
  if (!prompt || temperature < .1 || temperature > 2) throw Error('Enter a prompt and a temperature from 0.1 to 2.');
  const generator = await pipelineFor('text-generation','Xenova/distilgpt2',report);
  report('Computing token probabilities…');
  const inputs = generator.tokenizer(prompt);
  const { logits } = await generator.model(inputs);
  const scores = logits.data.slice(-logits.dims.at(-1));
  const top = Array.from(scores.keys()).sort((a,b) => scores[b]-scores[a]).slice(0,5);
  function distribution(temp) {
    const weights = scores.map(value => Math.exp((value - scores[top[0]]) / temp));
    const total = weights.reduce((sum,value) => sum+value,0);
    return top.map(id => (100*weights[id]/total).toFixed(2)+'%');
  }
  const baseline = distribution(1), adjusted = distribution(temperature);
  const rows = top.map((id,i) => JSON.stringify(generator.tokenizer.decode([id]))+'   '+baseline[i]+'   '+adjusted[i]);
  const results = await generator(prompt,{max_new_tokens:24,do_sample:true,temperature,top_k:50});
  report('Next token   T=1   T='+temperature+'\n'+rows.join('\n')+'\n\nSampled text\n'+results[0].generated_text);
});
bindRun('classify','vision-out', async report => {
  const files = ['photo','other'].map(id=>element(id).files[0]).filter(Boolean);
  const labels = [...new Set(element('labels').value.split('\n').map(s=>s.trim()).filter(Boolean))];
  if (!files.length || labels.length<2 || labels.length>8) throw Error('Choose an image and enter 2–8 distinct descriptions.');
  const classify = await pipelineFor('zero-shot-image-classification','Xenova/clip-vit-base-patch32',report);
  element('photos').replaceChildren();
  const answers=[];
  for (const file of files) {
    report('Scoring '+file.name+'…');
    const url=URL.createObjectURL(file);
    try {
      const img=new Image(); img.src=url; img.alt=file.name; await img.decode(); element('photos').append(img);
      const predictions=await classify(url,labels,{hypothesis_template:'{}'});
      answers.push(file.name+'\n'+predictions.map(p=>p.label+'   '+(100*p.score).toFixed(1)+'%').join('\n'));
    } finally { URL.revokeObjectURL(url); }
  }
  report(answers.join('\n\n'));
});
const stop=new Set('a an the is are was were did does what where which who on at of in to and for muhammad'.split(' '));
const terms=text=>(text.toLowerCase().match(/[a-z0-9]+/g)||[]).filter(t=>!stop.has(t));
const docs=['education','experience','projects','publications'].flatMap(section=>window.PROFILE[section].map(row=>{
  const passage=(Array.isArray(row)?row:Object.values(row)).join(' · ');
  return {section,passage,words:terms(passage)};
}));
element('retrieve').onclick=()=>{
  const query=[...new Set(terms(element('question').value))];
  const mean=docs.reduce((n,d)=>n+d.words.length,0)/docs.length;
  const ranked=docs.map(doc=>{
    let score=0;
    for(const word of query){
      const df=docs.filter(d=>d.words.includes(word)).length;
      const tf=doc.words.filter(w=>w===word).length;
      score+=Math.log(1+(docs.length-df+.5)/(df+.5))*tf*2.2/(tf+1.2*(.25+.75*doc.words.length/mean));
    }
    return {...doc,score};
  }).filter(d=>d.score>0).sort((a,b)=>b.score-a.score).slice(0,3);
  element('passages').textContent=ranked.map(d=>d.section+' · '+d.score.toFixed(2)+'\n'+d.passage).join('\n\n')||'No matching passage found.';
};
const walls=new Set([11,19,27,35,43]);
function shortestPath(){
  const queue=[0], parent=new Map([[0,null]]);
  for(let i=0;i<queue.length;i++){
    const cell=queue[i];
    if(cell===63)break;
    for(const [dx,dy] of [[1,0],[0,1],[-1,0],[0,-1]]){
      const x=cell%8+dx,y=Math.floor(cell/8)+dy,next=y*8+x;
      if(x<0||x>7||y<0||y>7||walls.has(next)||parent.has(next))continue;
      parent.set(next,cell);queue.push(next);
    }
  }
  const path=[];
  if(parent.has(63))for(let n=63;n!==null;n=parent.get(n))path.push(n);
  return path;
}
function drawRoute(){
  const path=shortestPath();
  Array.from(element('board').children).forEach((b,i)=>{
    b.className=walls.has(i)?'wall':path.includes(i)?'route':'';
    b.textContent=i===0?'S':i===63?'G':walls.has(i)?'×':path.includes(i)?'·':'';
    b.setAttribute('aria-label','Row '+(Math.floor(i/8)+1)+', column '+(i%8+1)+', '+(walls.has(i)?'blocked':path.includes(i)?'on route':'open'));
  });
  const moves=path.length-1;
  element('distance').textContent=path.length?moves+' moves · '+(moves<=Number(element('budget').value)?'within budget':'over budget'):'Goal unreachable. Remove a wall to reconnect the route.';
}
for(let i=0;i<64;i++){
  const b=document.createElement('button');b.disabled=i===0||i===63;
  b.onclick=()=>{if(walls.has(i))walls.delete(i);else walls.add(i);drawRoute()};element('board').append(b);
}
element('budget').oninput=drawRoute;
element('clear-grid').onclick=()=>{walls.clear();drawRoute()};drawRoute();

async function nextTokenScores(generator, prompt) {
  const inputs = generator.tokenizer(prompt);
  const { logits } = await generator.model(inputs);
  return logits.data.slice(-logits.dims.at(-1));
}

function tokenSummary(scores, token) {
  const maximum = scores.reduce((best, score) => Math.max(best, score), -Infinity);
  const denominator = scores.reduce((sum, score) => sum + Math.exp(score - maximum), 0);
  const probability = Math.exp(scores[token] - maximum) / denominator;
  const rank = 1 + scores.reduce((count, score) => count + Number(score > scores[token]), 0);
  return { percent: 100 * probability, rank };
}

bindRun('compare-context', 'context-result', async report => {
  const first = element('context-a').value.trim();
  const second = element('context-b').value.trim();
  if (!first || !second) throw Error('Enter both prompts before comparing.');
  const generator = await pipelineFor('text-generation', 'Xenova/distilgpt2', report);
  report('Scoring both prompts…');
  const original = await nextTokenScores(generator, first);
  const edited = await nextTokenScores(generator, second);
  const token = original.reduce((best, score, id) => score > original[best] ? id : best, 0);
  const a = tokenSummary(original, token);
  const b = tokenSummary(edited, token);
  const difference = b.percent - a.percent;
  report([
    'Tracked token  ' + JSON.stringify(generator.tokenizer.decode([token])),
    'Prompt A  ' + a.percent.toFixed(2) + '% · rank ' + a.rank,
    'Prompt B  ' + b.percent.toFixed(2) + '% · rank ' + b.rank,
    'Change  ' + (difference > 0 ? '+' : '') + difference.toFixed(2) + ' percentage points'
  ].join('\n'));
});
