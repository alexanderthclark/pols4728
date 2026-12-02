import { drawTreeScene } from './tree-view.mjs';
import { drawForestScene } from './forest-view.mjs';
import { drawForestMechanics } from './forest-mechanics.mjs?v=7f1d0c3';
import { drawCheckerboard } from './checkerboard.mjs';
import { drawCheckerboardResults } from './checkerboard-results.mjs';
import { drawNoiseResults } from './noise-results.mjs';
import { drawRLoss } from './r-loss-view.mjs';

const $ = selector => document.querySelector(selector);
const clamp = (x, a=0, b=1) => Math.max(a, Math.min(b, x));
const beats = [
  {id:'experiment',chapter:'A simulated experiment',title:"",text:"Randomly offer half the voters a visit. Outcome: intention-to-vote score.",kind:'tree',mode:'truth',figure:'The known treatment-effect surface in the simulated experiment'},
  {id:'sample',chapter:'Build one tree',title:"Honesty",text:"",kind:'tree',mode:'sample',figure:'The estimation observations move into a separate unit box while keeping their covariate positions; color indicates sample and crosses or circles indicate treatment assignment'},
  {id:'r-loss',chapter:'Build one tree',title:'A loss for treatment effects.',text:'Use out-of-sample predictions of outcome and treatment probability. Score candidate effects by the residual errors they leave.',kind:'r-loss',figure:'The R-learner loss, illustrated by changing a constant effect within one region and calculating its squared residual errors',splitNote:true},
  {id:'split',chapter:'Build one tree',title:"Choose a split",text:"Choose the cut with the blue sample; estimate effects with the rust sample.",kind:'tree',mode:'split',figure:'The splitting sample chooses a cut; the separate estimation sample receives that fixed cut and supplies treated and control outcome means',splitNote:true},
  {id:'grow',chapter:'Build one tree',title:"Split again",text:"Search within a child region.",kind:'tree',mode:'grow',figure:'Recursive growth of the actual fitted tree uses only the splitting sample'},
  {id:'honesty',chapter:'Build one tree',title:"Route the estimation sample",text:"Fix the partitions before using the reserved outcomes.",kind:'tree',mode:'honesty',figure:'The separate estimation observations are assigned to the fixed leaves'},
  {id:'leaf-effects',chapter:'Use one tree',title:"Estimate leaf effects",text:"",kind:'tree',mode:'leaf-effects',figure:'Treated and control outcome means give an estimated effect in every fitted partition'},
  {id:'forest',chapter:'Combine the forest',title:"Grow different trees",text:"",kind:'mechanics',mode:'randomness',figure:'Row subsampling, per-tree honesty partitions, and per-node candidate covariates make trees differ'},
  {id:'weights',chapter:'Combine the forest',title:"Forest weights",text:"",kind:'mechanics',mode:'weights',figure:'An equation defines each tree’s observation weights and their forest average'},
  {id:'estimate',chapter:'Combine the forest',title:"Estimate the CATE",text:"",kind:'mechanics',mode:'estimate',figure:'The forest-weighted treated mean minus the forest-weighted control mean estimates the conditional treatment effect'},
  {id:'cate',chapter:'Combine the forest',title:"Fitted effects",text:"",kind:'forest',mode:'curve',figure:'Fitted treatment effects compared with the known step function'},
  {id:'adjustment',chapter:'Add covariate adjustment',title:"Covariate adjustment",text:"Randomized treatment: known propensity. Observational data: estimate it.",kind:'forest',mode:'adjustment',figure:'Covariate adjustment replaces outcomes and treatment with residuals before tree growth and forest-weighted estimation'},
  {id:'checkerboard',chapter:'A hidden interaction',title:"An interaction",text:"Voter and canvasser ideology are independent Uniform(0,1).",kind:'checker',mode:'truth',figure:'The sharp checkerboard treatment-effect surface',footnote:true},
  {id:'scan-voter',chapter:'A hidden interaction',title:"Split on voter ideology",text:"",kind:'checker',mode:'scan-x',figure:'Every first voter-ideology split has zero population gain'},
  {id:'scan-canvasser',chapter:'A hidden interaction',title:"Split on canvasser ideology",text:"",kind:'checker',mode:'scan-y',figure:'Every first canvasser-ideology split also has zero population gain'},
  {id:'interaction',chapter:'A hidden interaction',title:"Two splits reveal the interaction",text:"",kind:'checker',mode:'recurse',figure:'An imposed first split enables a depth-two tree to represent the interaction'},
  {id:'checkerboard-fit',chapter:'A fitted checkerboard',title:"Fitting the checkerboard",text:"Same 2,400 observations; every cut chosen by GRF.",kind:'checker-fit',figure:'Actual causal-forest predictions for the checkerboard, compared with the known treatment effects',simulationNote:true},
  {id:'checkerboard-noise',chapter:'A hidden interaction',title:"Adding irrelevant covariates",text:"Same observations and smaller leaves; add independent noise covariates.",kind:'noise-fit',figure:'Checkerboard recovery deteriorates as independent noise covariates are added: actual fitted effects and mean CATE error across twenty paired simulations',noiseNote:true},
  {id:'summary',chapter:'Summary',title:"Summary",text:"",kind:'mechanics',mode:'summary',figure:'Summary of honest tree growth, forest weights, and local treatment-effect estimation'}
];

const plot = $('#plot');
const mechanics = $('#forest-mechanics');
const walk = $('#walk');
const motion = matchMedia('(prefers-reduced-motion: reduce)');
const menu = $('.contents');
let data,checkerFit,noiseFit;

document.addEventListener('click', event => {
  if (!menu.contains(event.target) || event.target.closest('.contents a')) menu.open=false;
  if (event.target.closest('a[href="#split-score"]')) $('#split-score').open=true;
  if (event.target.closest('a[href="#r-loss-notes"]')) $('#r-loss-notes').open=true;
  if (event.target.closest('a[href="#checkerboard-study"]')) $('#checkerboard-study').open=true;
  if (event.target.closest('a[href="#noise-study"]')) $('#noise-study').open=true;
});
document.addEventListener('keydown', event => {
  if (event.key==='Escape' && menu.open) { menu.open=false; menu.querySelector('summary').focus(); }
});

async function init() {
  const responses=await Promise.all([fetch('toy-fit.json'),fetch('checkerboard-fit.json'),fetch('noise-fit.json')]);
  if (responses.some(response=>!response.ok)) throw new Error('Could not load the fitted forests');
  [data,checkerFit,noiseFit]=await Promise.all(responses.map(response=>response.json()));
  $('#checkerboard-repetition').textContent=`We repeat all four settings on ${checkerFit.meta.nReplicates} independently generated datasets. Within each repetition, the leaf-size comparison uses identical observations and forest seeds; the smaller sample is nested in the larger sample. The first dataset was selected for display before fitting.`;
  const resultsBody=$('#checkerboard-metrics tbody');
  for (const config of checkerFit.configs) {
    const row=document.createElement('tr');
    const values=[config.n.toLocaleString('en-US'),config.minNodeSize,config.summary.rmseMean.toFixed(3),`${config.summary.rmseQ10.toFixed(3)}–${config.summary.rmseQ90.toFixed(3)}`];
    for (const value of values) { const cell=document.createElement('td');cell.textContent=value;row.append(cell); }
    resultsBody.append(row);
  }
  const noiseBody=$('#noise-metrics tbody');
  for (const config of noiseFit.configs) {
    const row=document.createElement('tr');
    const values=[config.noiseColumns,config.mtry,config.summary.rmseMean.toFixed(3),`${config.summary.rmseQ10.toFixed(3)}–${config.summary.rmseQ90.toFixed(3)}`,`${(100*config.summary.signalRootFractionMean).toFixed(1)}%`];
    for (const value of values) { const cell=document.createElement('td');cell.textContent=value;row.append(cell); }
    noiseBody.append(row);
  }
  walk.style.setProperty('--steps',beats.length);
  const anchors=beats.map((beat,i)=>{
    const anchor=document.createElement('span');
    anchor.id=beat.id;anchor.className='anchor';anchor.style.top=`calc(${i+.12} * var(--travel))`;
    walk.prepend(anchor);
    const link=document.createElement('a');link.href='#'+beat.id;
    link.title=beat.title||beat.chapter;link.setAttribute('aria-label',link.title);
    $('#beat-links').append(link);return anchor;
  });
  for (const node of document.querySelectorAll('[data-math]')) {
    if (window.katex) window.katex.render(node.dataset.math,node,{throwOnError:true});
    else node.textContent=node.dataset.math;
  }
  $('#fit-audit').textContent='The downloadable fit contains all tree thresholds, estimation memberships, and forest weights used by the lesson. Native predictions are checked against the weighted treated–control differences, as well as the equivalent regression slopes.';
  const stage=$('.stage'),copy=$('.story-text'),figure=$('#stage-figure');
  const leafBeats=beats.filter(beat=>beat.id==='honesty'||beat.id==='leaf-effects');
  let last=-1,frame=0,stamp='',leafLayoutDirty=true,fontsReady=false;
  function measureLeafLayout() {
    // Measure only on font readiness or resize. The two scenes reserve the
    // same copy and caption space, so their shared SVG cannot move vertically.
    const copyWidth=copy.getBoundingClientRect().width;
    const figureWidth=figure.getBoundingClientRect().width;
    const bounds=plot.getBoundingClientRect();
    const measure=document.createElement('div');
    measure.setAttribute('aria-hidden','true');
    measure.style.cssText='position:fixed;left:-10000px;top:0;visibility:hidden;pointer-events:none;';
    const samples=leafBeats.map(beat=>{
      const article=copy.cloneNode(true);
      article.querySelector('h2').hidden=false;
      article.querySelector('h2').textContent=beat.title;
      article.querySelector('.story-copy p').textContent=beat.text;
      article.querySelector('.story-copy p').hidden=!beat.text;
      article.querySelector('.story-copy').hidden=!beat.text;
      for(const note of article.querySelectorAll('.story-copy p:not(:first-child)')) note.hidden=true;
      article.removeAttribute('id');
      for(const node of article.querySelectorAll('[id]')) node.removeAttribute('id');
      article.style.cssText=`width:${copyWidth}px;height:auto;min-height:0;max-height:none;transform:none;opacity:1;`;
      const captionFigure=document.createElement('figure');
      captionFigure.style.width=`${figureWidth}px`;
      const caption=document.createElement('figcaption');
      caption.style.cssText='height:auto;min-height:0;max-height:none;';
      const svg=document.createElementNS('http://www.w3.org/2000/svg','svg');
      caption.textContent=drawTreeScene(svg,Math.round(bounds.width),Math.round(bounds.height),1,beat.mode,data);
      captionFigure.append(caption);measure.append(article,captionFigure);
      return {article,caption};
    });
    stage.append(measure);
    stage.style.setProperty('--leaf-copy-height',Math.ceil(Math.max(...samples.map(s=>s.article.getBoundingClientRect().height)))+'px');
    stage.style.setProperty('--leaf-caption-height',Math.ceil(Math.max(...samples.map(s=>s.caption.getBoundingClientRect().height)))+'px');
    measure.remove();leafLayoutDirty=false;
  }
  function paint() {
    frame=0;
    if(leafLayoutDirty&&fontsReady) measureLeafLayout();
    const header=$('.mast').getBoundingClientRect().height;
    // Keep fractional viewport units: integer offsetTop values drift across beats.
    const travel=anchors[1].getBoundingClientRect().top-anchors[0].getBoundingClientRect().top;
    const progress=clamp((header-walk.getBoundingClientRect().top+2)/travel,0,beats.length-.00001);
    const i=Math.floor(progress),within=progress-i,beat=beats[i];
    const p=motion.matches?1:clamp(within*1.45+.015);
    const bounds=plot.getBoundingClientRect(),width=Math.round(bounds.width),height=Math.round(bounds.height);
    const key=[Math.round(progress*140),width,height,motion.matches].join('/');
    if (key===stamp) return;stamp=key;
    if (i!==last) {
      stage.dataset.leafLayout=leafBeats.includes(beat)?'true':'false';
      stage.dataset.mechanics=beat.kind==='mechanics'?beat.mode:'';
      mechanics.hidden=beat.kind!=='mechanics';
      plot.style.visibility=beat.kind==='mechanics'?'hidden':'visible';
      plot.setAttribute('aria-hidden',String(beat.kind==='mechanics'));
      $('#chapter').textContent=beat.chapter;$('#position').textContent=`${i+1} of ${beats.length}`;
      $('#beat-title').textContent=beat.title;$('#beat-title').hidden=!beat.title;
      $('#explain').textContent=beat.text;$('#explain').hidden=!beat.text;
      $('.story-copy').hidden=!(beat.text||beat.footnote||beat.splitNote||beat.simulationNote||beat.noiseNote);
      $('#fig-title').textContent=beat.figure;
      $('#footnote-ref').hidden=!beat.footnote;
      $('#split-note-ref').hidden=!beat.splitNote;
      const noteLink=$('#split-note-ref a');
      noteLink.href=beat.kind==='r-loss'?'#r-loss-notes':'#split-score';
      noteLink.textContent=beat.kind==='r-loss'?'R-loss':'Split criterion';
      $('#simulation-note-ref').hidden=!(beat.simulationNote||beat.noiseNote);
      const simulationLink=$('#simulation-note-ref a');
      simulationLink.href=beat.noiseNote?'#noise-study':'#checkerboard-study';
      simulationLink.textContent='Simulation details';
      Array.from($('#beat-links').children).forEach((link,j)=>j===i?link.setAttribute('aria-current','step'):link.removeAttribute('aria-current'));
      last=i;
    }
    plot.setAttribute('viewBox',`0 0 ${width} ${height}`);plot.replaceChildren();
    let caption;
    if (beat.kind==='mechanics') caption=drawForestMechanics(mechanics,p,beat.mode);
    else if (beat.kind==='tree') caption=drawTreeScene(plot,width,height,p,beat.mode,data);
    else if (beat.kind==='forest') caption=drawForestScene(plot,width,height,p,beat.mode,data);
    else if (beat.kind==='noise-fit') caption=drawNoiseResults(plot,width,height,p,noiseFit);
    else if (beat.kind==='checker-fit') caption=drawCheckerboardResults(plot,width,height,p,checkerFit);
    else if (beat.kind==='r-loss') caption=drawRLoss(plot,width,height,p);
    else caption=drawCheckerboard(plot,width,height,p,beat.mode);
    $('#chart-note').textContent=caption||'';
    $('#chart-note').hidden=!caption;
    if(caption) plot.setAttribute('aria-describedby','chart-note');
    else plot.removeAttribute('aria-describedby');
    const intro=$('.story-text');
    const enter=clamp(within/.08),leave=clamp((1-within)/.10);
    intro.style.opacity=motion.matches?1:Math.min(i===0?1:.5+.5*enter,i===beats.length-1?1:.5+.5*leave);
    intro.style.transform=motion.matches?'none':`translateY(${((1-enter)*7-(1-leave)*7).toFixed(1)}px)`;
    $('.progress').style.width=`${100*clamp((progress+1)/beats.length)}%`;
  }
  const update=()=>{if(!frame)frame=requestAnimationFrame(paint);};
  addEventListener('scroll',update,{passive:true});
  addEventListener('resize',()=>{leafLayoutDirty=true;stamp='';update();});
  motion.addEventListener('change',()=>{stamp='';update();});
  await document.fonts.ready;
  fontsReady=true;leafLayoutDirty=true;stamp='';
  if(location.hash==='#split-score') $('#split-score').open=true;
  if(location.hash==='#r-loss-notes') $('#r-loss-notes').open=true;
  if(location.hash==='#checkerboard-study') $('#checkerboard-study').open=true;
  if(location.hash==='#noise-study') $('#noise-study').open=true;
  const aliases={target:'weights',combine:'weights'};
  const hash=location.hash.slice(1);
  const target=document.getElementById(aliases[hash]||hash);
  if(target) target.scrollIntoView({behavior:'instant'});
  paint();
}
init().catch(error=>{$('#chart-note').textContent='The figure could not load. The complete simulation is available in the R script below.';console.error(error);});
